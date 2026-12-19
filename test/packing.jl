function serialized(b,m,packed)
    io = IOBuffer()
    count = save_archive(io,b,m;packed)
    bytes = take!(io)
    @test count == length(bytes)
    return bytes
end

@testset "ABJ2 little-endian bit streams" begin
    rng = Random.Xoshiro(48)
    # 001 010 111 100 in LSB-first order.
    io = IOBuffer()
    ABBAj.pack_stream(io,[1,2,7,4],3)
    @test take!(io) == UInt8[0xd1,0x09]
    for bits in 2:32
        lim = Int64(1) << (bits-1)
        vals = [-lim; lim-1; -1; 0; rand(rng,-lim:lim-1,23)]
        ABBAj.pack_stream(io,vals,bits)
        data = take!(io)
        @test length(data) == cld(length(vals)*bits,8)
        @test ABBAj.unpack_signed(IOBuffer(data),length(vals),bits,Int32) == vals
    end
    for widths in ([1,1,1], [255,256,1], [1,1,1,1,1,1,1000000], [1,128,129])
        ABBAj.write_durations(io,widths,true)
        @test ABBAj.read_durations(IOBuffer(take!(io)),length(widths),true) == widths
    end
    @test ABBAj.duration_bits([1,1,1,1,1000000]) == 0
    @test_throws ArgumentError ABBAj.read_durations(IOBuffer(UInt8[33]),1,true)
    @test_throws ArgumentError ABBAj.unpack_signed(IOBuffer(UInt8[0xff]),1,5,Int8)
    @test_throws ArgumentError ABBAj.unpack_signed(IOBuffer(UInt8[1]),3,5,Int8)
end

@testset "bit-packed symbol boundaries, padding and reserved codes" begin
    for k in (1,2,3,4,7,8,9,255,256,257,511,512,513,65536,65537)
        chars = ABBAj.Digitization.alphabet(k,0)
        model = Fitted(JABBA(),Model(ones(k,2),Dict(c=>i for (i,c) in enumerate(chars))),.1)
        batch = EncodedBatch([[chars[1],chars[end],chars[1]]],[0.],(1,4),true)
        bytes = serialized(batch,model,true)
        result,book = load_archive(IOBuffer(bytes))
        @test result.rows == batch.rows
        @test book.parameters.hashmap == model.parameters.hashmap
        @test serialized(result,book,true) == bytes
        if k == 3
            for invalid in (0x03,0x80)
                data = bytes[1:end-4]
                data[end] |= invalid
                append!(data,reinterpret(UInt8,[htol(ABBAj.crc32c(data))]))
                @test_throws ArgumentError load_archive(IOBuffer(data))
            end
        end
    end
end

@testset "ABJ1 and ABJ2 inference equivalence" begin
    rng = Random.Xoshiro(26)
    x = randn(rng,3,4,121)
    for cfg in (JABBA(tol=.01,alpha=.2), QABBA(bits_for_len=2,bits_for_inc=30),
                XABBA(bits_for_len=11,bits_for_inc=7,last_dim=false),
                QABBA(bits_for_len=32,bits_for_inc=32)), exact in (false,true)
        b,m = fit_transform(cfg,x;exact_lengths=exact)
        prep = prepare_encoder(m)
        legacy = serialized(b,m,false)
        packed = serialized(b,prep,true)
        @test legacy[1:4] == codeunits("ABJ1")
        @test packed[1:4] == codeunits("ABJ2")
        for data in (legacy,packed)
            r,q = load_archive(IOBuffer(data))
            @test r.durations == b.durations
            @test r.rows == b.rows
            @test codebook_dict(q) == codebook_dict(m)
            @test inverse_transform(r,q) == inverse_transform(b,m)
            @test serialized(r,q,false) == legacy
            @test serialized(r,q,true) == packed
            @test_throws ArgumentError load_archive(IOBuffer(data);max_samples=20)
            @test_throws ArgumentError load_archive(IOBuffer(data[1:end-2]))
        end
    end
    b,m = fit_transform(JABBA(max_len=1),zeros(2,400);exact_lengths=true)
    @test length(serialized(b,m,true)) < length(serialized(b,m,false))÷3
    @test_throws ArgumentError load_archive(IOBuffer(serialized(b,m,true));max_samples=799)
end

@testset "in-place independent buckets vs reference" begin
    D = ABBAj.Digitization
    rng = Random.Xoshiro(38)
    for n in (17,61,1300), mode in ("norm","2-norm","lexi"), t in (0.,.01,.49)
        z = hcat([1;2;rand(rng,1:4,n-2)],round.(randn(rng,n);digits=1))
        original = copy(z)
        @test D.independent_groups(z,t,mode,4) == D.aggregate(z,t,mode)
        @test z == original
    end
    @test isnothing(D.independent_groups(ones(20,2),.1,"norm",2))
    @test isnothing(D.independent_groups(hcat(1.:1025.,zeros(1025)),.1,"norm",2))
end

@testset "stable norm sorting with shared scratch" begin
    D = ABBAj.Digitization
    rng = Random.Xoshiro(92)
    for values in (zeros(4096), repeat([1.,nextfloat(1.),0.,Inf],1024),
                   abs.(randn(rng,8193)), rand(rng,0.:17.,4096))
        ids = collect(eachindex(values))
        D.sort_norm_bucket!(ids,similar(ids),values)
        @test ids == sortperm(values)
    end
    # Two radix groups and small comparison-sorted groups, all sharing owner.
    widths = [fill(1.,10000); fill(2.,7000); fill(3.,2047); fill(4.,1)]
    shuffle!(rng,widths)
    z = hcat(widths,rand(rng,-2.:.125:2.,length(widths)))
    for jobs in (1,2,4), mode in ("norm","2-norm","lexi")
        @test D.independent_groups(z,.125,mode,jobs) == D.aggregate(z,.125,mode)
    end
end
