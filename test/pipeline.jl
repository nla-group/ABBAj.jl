@testset "workspace ownership, shapes and reconstruction" begin
    rng = Random.Xoshiro(55)
    for alg in (JABBA,QABBA,XABBA), exact in (true,false), jobs in (1,4)
        x = randn(rng,5,129)
        m = fit(alg(tol=.2,alpha=.5),x)
        ws = CodecWorkspace(m)
        @test execution_path(ws)==:none
        for a in (x, x[:,1:11], Float32.(x), x[1,:], reshape(x,5,3,43),
                  [1. 2. NaN; 4. 5. 6.], [missing 1 3; 4 5 0])
            b,s = transform!(ws,a;n_jobs=jobs,exact_lengths=exact)
            ref,t = transform(m,a;n_jobs=jobs,exact_lengths=exact)
            @test b.rows==ref.rows && s==t && b.durations==ref.durations
            @test execution_path(ws)==:cpu
            dest = zeros(size(a))
            expected = inverse_transform(ref,m;restore_shape=true)
            @test inverse_transform!(dest,ws,b;n_jobs=jobs) === dest
            @test dest==expected
            @test reconstruct!(dest,ws,a;n_jobs=jobs,exact_lengths=exact)==expected
        end
        b,_ = transform!(ws,x;exact_lengths=true)
        old = b.rows[1],b.durations[1],b.starts
        c,_ = transform!(ws,2x;exact_lengths=true)
        @test old === (c.rows[1],c.durations[1],c.starts)
        @test_throws DimensionMismatch inverse_transform!(zeros(2,2),ws,c)
        @test_throws ArgumentError reconstruct!(x,ws,x)
        c.rows[1][1] = '\0'
        @test_throws ArgumentError inverse_transform!(similar(x),ws,c)
    end
    x = randn(rng,3,4,21)
    ws = CodecWorkspace(fit(XABBA(last_dim=false),x))
    b,_ = transform!(ws,x)
    @test inverse_transform!(similar(x),ws,b) == inverse_transform(b,ws.encoder;restore_shape=true)
    @test_throws ArgumentError transform!(ws,ones(2,1))
    @test_throws ArgumentError transform!(ws,ones(2,2);n_jobs=0)
    @test_throws ArgumentError reconstruct!(ones(2),ws,[[1.,2.],[2.,3.]])
    @test first(transform!(ws,[[1.,2.],[1.,2.,3.]])).shape == ()
end

@testset "Huffman tables, safety and ABJ3" begin
    rng = Random.Xoshiro(58)
    for data in (UInt8[2],zeros(UInt8,9000),collect(UInt8,0:255),rand(rng,UInt8,15000),
                 [zeros(UInt8,1000);rand(rng,UInt8,137)])
        payload = ABBAj.huffman(data,-1)
        @test ABBAj.unhuffman(IOBuffer(payload),length(data)) == data
        @test ABBAj.huffman(data,-1) == payload
        @test_throws ArgumentError ABBAj.unhuffman(IOBuffer(payload),length(data)-1)
        @test_throws ArgumentError ABBAj.unhuffman(IOBuffer([payload;0x00]),length(data))
    end
    for v in (0x00,0xff), n in 1:15
        data = [fill(v,128+n); 0x03; 0x01]
        bytes = ABBAj.huffman(data,-1)
        @test ABBAj.unhuffman(IOBuffer(bytes),length(data))==data
        @test_throws ArgumentError ABBAj.unhuffman(IOBuffer(bytes[1:end-1]),length(data))
    end
    for data in (UInt8[0,0],UInt8[2,0,1,1,1,1,2],UInt8[2,0,1,1,2,1,0xff],
                 UInt8[2,0,1,1,2,1,0x82],UInt8[2,0,1,1,2,1,0])
        @test_throws ArgumentError ABBAj.unhuffman(IOBuffer(data),100)
    end
    for x in (randn(rng,4,83),zeros(5,401)), alg in (JABBA,QABBA,XABBA)
        b,m = fit_transform(alg(max_len=1),x;exact_lengths=true)
        function store(mode)
            io = IOBuffer()
            n = save_archive(io,b,m;packed=true,entropy=mode)
            @test n == position(io)
            take!(io)
        end
        raw,auto,compressed = store(:none),store(:auto),store(:huffman)
        @test length(auto)==min(length(raw),length(compressed))
        @test compressed[1:4]==codeunits("ABJ3")
        @test_throws ArgumentError store(:unknown)
        for data in (auto,compressed)
            y,model = load_archive(IOBuffer(data))
            @test y.rows==b.rows && y.durations==b.durations
            @test inverse_transform(y,model)==inverse_transform(b,m)
            @test_throws ArgumentError load_archive(IOBuffer(data);max_samples=length(x)-1)
            @test_throws ArgumentError load_archive(IOBuffer(data);max_bytes=length(raw)-1)
            broken = copy(data)
            broken[end] ⊻= 0x01
            @test_throws ArgumentError load_archive(IOBuffer(broken))
        end
    end
end

@testset "ABS1 shared model and incremental delivery" begin
    rng = Random.Xoshiro(52)
    x = randn(rng,11,113)
    for alg in (JABBA,QABBA,XABBA), mode in (:none,:auto,:huffman), exact in (true,false)
        m = fit(alg(tol=.01),x)
        io = IOBuffer()
        bytes = compress_stream(io,CodecWorkspace(m),x;block_size=3,entropy=mode,exact_lengths=exact)
        @test position(io)==bytes
        data = take!(io)
        output = Matrix{Float64}[]
        @test decompress_stream(a->push!(output,a),IOBuffer(data)) == 4
        b,_ = transform(m,x;exact_lengths=exact)
        @test reduce(vcat,output)==inverse_transform(b,m;restore_shape=true)
        @test_throws ArgumentError decompress_stream(identity,IOBuffer(data);max_bytes=7)
        @test_throws ArgumentError decompress_stream(identity,IOBuffer(data);max_samples=50)
        for n in (0,5,length(data)÷2,length(data)-1)
            @test_throws ArgumentError decompress_stream(identity,IOBuffer(data[1:n]))
        end
        data[end-8] ⊻= 0x01
        delivered = Ref(0)
        @test_throws ArgumentError decompress_stream(a->(delivered[]+=1),IOBuffer(data))
        @test delivered[]==3
    end
    m = fit(JABBA(tol=0),x)
    for n in (2,3,4,5,9,10,11)
        io = IOBuffer()
        compress_stream(io,m,collect(1.:n);block_size=3)
        pieces = Vector{Float64}[]
        decompress_stream(y->push!(pieces,y),seekstart(io))
        @test sum(length,pieces)==n
        @test all(v->2<=length(v)<=4,pieces)
    end
    io = IOBuffer()
    compress_stream(io,m,(x[i:i,:] for i in 1:4))
    compress_stream(io,m,Matrix{Float64}[])
    seekstart(io)
    @test decompress_stream(identity,io)==4
    @test decompress_stream(identity,io)==0
    @test eof(io)
    @test_throws ArgumentError compress_stream(IOBuffer(),m,[1.])
    @test_throws ArgumentError compress_stream(IOBuffer(),m,x;block_size=0)
    mktempdir() do dir
        path = joinpath(dir,"test.abs")
        @test compress_stream(path,m,x)==filesize(path)
        @test decompress_stream(identity,path)==1
    end
end

@testset "reused buffers and long Huffman codes" begin
    rng = Random.Xoshiro(64)
    x = randn(rng,8,1024)
    enc = prepare_encoder(fit(JABBA(tol=.05),x))
    ws = CodecWorkspace(enc)
    @test ws.encoder.index === enc.index
    dest = similar(x)
    function repeated!(dest,ws,x)
        b,_ = transform!(ws,x;exact_lengths=true)
        inverse_transform!(dest,ws,b)
    end
    repeated!(dest,ws,x)
    # Leave headroom for compiler versions but reject a full-sized temporary.
    @test (@allocated repeated!(dest,ws,x)) < sizeof(x)
    frequencies = [1,1]
    for _ in 1:16
        push!(frequencies,sum(frequencies[end-1:end]))
    end
    data = reduce(vcat,[fill(UInt8(i),n) for (i,n) in enumerate(frequencies)])
    shuffle!(rng,data)
    coded = ABBAj.huffman(data,-1)
    @test ABBAj.unhuffman(IOBuffer(coded),length(data)) == data
    @test length(coded)<length(data)
    # Removing a whole frame must break the checksum chain.
    io = IOBuffer()
    compress_stream(io,ws,x;block_size=2,entropy=:none)
    bytes = take!(io)
    span(i) = Int(ltoh(only(reinterpret(UInt32,bytes[i:i+3]))))+8
    pos = 5+span(5)
    deleteat!(bytes,pos:pos+span(pos)-1)
    @test_throws ArgumentError decompress_stream(identity,IOBuffer(bytes))
end

@testset "ABS2 continuous segments" begin
    rng = Random.Xoshiro(248)
    x = [randn(rng,123); collect(0.:4096.); randn(rng,158)]
    for alg in (JABBA,QABBA,XABBA), cap in (-1,1,33)
        m = fit(alg(tol=.1,max_len=cap,partition=1),x)
        b,_ = transform(m,x;exact_lengths=true)
        ref = inverse_transform(b,m)
        for step in (7,31,512,10000)
            store(source) = begin
                io = IOBuffer()
                n = compress_stream(io,m,source;block_size=step,continuous=true,entropy=:auto)
                @test position(io)==n
                take!(io)
            end
            bytes = store(x)
            @test bytes[1:4]==codeunits("ABS2")
            @test store(Iterators.partition(x,37)) == bytes
            output = Vector{Float64}[]
            count = decompress_stream(y->push!(output,y),IOBuffer(bytes))
            @test count==length(output) && all(!isempty,output)
            @test reduce(vcat,output) == ref
            @test_throws ArgumentError decompress_stream(identity,IOBuffer(bytes);max_samples=1)
            @test_throws ArgumentError decompress_stream(identity,IOBuffer(bytes);max_bytes=4)
            @test_throws ArgumentError decompress_stream(identity,IOBuffer(bytes[1:end-1]))
            bytes[4] = UInt8('1')
            @test_throws ArgumentError decompress_stream(identity,IOBuffer(bytes))
        end
    end
    m = fit(JABBA(),x)
    io = IOBuffer()
    compress_stream(io,m,(Float64[i] for i in 1:100001);continuous=true,block_size=16)
    @test decompress_stream(y->(@test length(y)==100001),seekstart(io))==1
    for bad in (Float64[],[1.],[1.,NaN],[1.,Inf],ones(2,2),[[1.],["a"]])
        @test_throws ArgumentError compress_stream(IOBuffer(),m,bad;continuous=true)
    end
    @test_throws ArgumentError compress_stream(IOBuffer(),m,x;continuous=true,exact_lengths=false)
    @test_throws ArgumentError compress_stream(IOBuffer(),m,x;continuous=true,n_jobs=0)
    @test_throws ArgumentError compress_stream(IOBuffer(),m,x;continuous=true,max_pending=1)
    @test_throws ArgumentError compress_stream(IOBuffer(),m,x;max_pending=8)
end

@testset "ordered continuous workers and memory limits" begin
    rng = Random.Xoshiro(197)
    x = [randn(rng,1024);collect(1.:300.);randn(rng,135)]
    for alg in (JABBA,QABBA,XABBA), entropy in (:none,:huffman,:auto)
        ws = CodecWorkspace(fit(alg(tol=.01,alpha=.12,max_len=17),x))
        function encode(jobs,step,limit)
            io = IOBuffer()
            n = compress_stream(io,ws,Iterators.partition(x,11);continuous=true,
                                entropy,block_size=step,n_jobs=jobs,max_pending=limit)
            @test position(io)==n
            take!(io)
        end
        for step in (1,37,65536)
            ref = encode(1,step,typemax(Int))
            for jobs in (2,4,-1)
                @test encode(jobs,step,18)==ref
            end
        end
        # Exceptions in the producer must join outstanding workers.
        @test_throws ArgumentError compress_stream(IOBuffer(),ws,[x[1:200];NaN];
            continuous=true,block_size=16,n_jobs=4)
        @test encode(4,29,18)==encode(1,29,18)
    end
    m = fit(JABBA(tol=0.),x)
    for n in (8,16,32)
        @test_throws ArgumentError compress_stream(IOBuffer(),m,1.:n+1;continuous=true,
            max_pending=n,block_size=4,n_jobs=4)
        io = IOBuffer()
        compress_stream(io,m,1.:n;continuous=true,max_pending=n,block_size=4,n_jobs=4)
        @test decompress_stream(identity,seekstart(io))==1
    end
end

@testset "Huffman refill and final bits" begin
    rng = Random.Xoshiro(105)
    for n in ((2:19)...,127,16383,16384,32771), k in (2,5,117,256)
        data = rand(rng,UInt8(0):UInt8(k-1),n)
        bytes = ABBAj.huffman(data,-1)
        @test ABBAj.unhuffman(IOBuffer(bytes),n)==data
        if any(!=(first(data)),data)
            @test_throws ArgumentError ABBAj.unhuffman(IOBuffer(bytes[1:end-1]),n)
        end
    end
end

@testset "parallel greedy links and cross-block repair" begin
    rng = Random.Xoshiro(9201)
    noise = randn(rng,65540)
    signal = [sin(i/8)+0.01cos(i) for i in 1:65539]
    for x in (noise,signal,noise .+ 1e12,[collect(0.:70000.);noise[1:1000]]),
            cap in (1,17,256,1024,-1)
        opts = (;tol=.001,max_len=cap)
        ref = compress(x;opts...)
        @test compress(x;opts...,n_jobs=4)==ref
        cfg = JABBA(;opts...,alpha=.1,partition=1)
        m = fit(cfg,noise[1:400])
        b = first(transform(m,x;exact_lengths=true))
        @test b.durations[1]==ref[:,1]
        ws = CodecWorkspace(m)
        for batch in (first(transform(m,x;n_jobs=4,exact_lengths=true)),
                      first(transform!(ws,x;n_jobs=4,exact_lengths=true)))
            @test batch.rows==b.rows && batch.durations==b.durations
        end
        function stream(strategy,jobs,step)
            buf = IOBuffer()
            compress_stream(buf,ws,Iterators.partition(x,113);continuous=true,
                            block_size=step,n_jobs=jobs,segmentation=strategy)
            take!(buf)
        end
        @test stream(:auto,4,32768)==stream(:serial,1,32768)
        @test stream(:parallel,3,8192)==stream(:serial,3,8192)
    end
    line = collect(1.:70000.)
    @test isnothing(ABBAj.Compress.plan_row(line,.001,length(line),4))
    @test compress(line;n_jobs=4)==compress(line)
    m = fit(JABBA(),signal)
    @test_throws ArgumentError compress_stream(IOBuffer(),m,signal;continuous=true,segmentation=:unknown)
    @test_throws ArgumentError compress_stream(IOBuffer(),m,signal;segmentation=:parallel)
end
