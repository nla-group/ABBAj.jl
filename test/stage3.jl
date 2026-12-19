@testset "prepared snapshots and exact durations" begin
    rng = Random.Xoshiro(576)
    x,y = randn(rng,4,384),randn(rng,3,512)
    for alg in (JABBA,QABBA,XABBA)
        cfg = alg(tol=.01,alpha=.045,bits_for_len=3,bits_for_inc=12)
        b,m = fit_transform(cfg,x;exact_lengths=true)
        @test size(inverse_transform(b,m)) == size(x)
        prep = prepare_encoder(m)
        @test prep.index isa ABBAj.CenterIndex
        plain,s = transform(m,y)
        exact,t = transform(prep,y;exact_lengths=true,n_jobs=2)
        @test plain == exact && s == t && isnothing(plain.durations)
        @test all(==(511),sum.(exact.durations))
        @test size(inverse_transform(exact,prep)) == size(y)
        @test inverse_transform(exact,prep) == inverse_transform(exact,m)
        @test compute_storage(exact,m) > compute_storage(plain,m)
        empty!(m.parameters.hashmap)
        @test transform(prep,y)[1] == plain
        @test !isempty(prep.model.parameters.hashmap)
    end
end

@testset "ABJ1 round trips, integrity and limits" begin
    rng = Random.Xoshiro(2026)
    cases = (randn(rng,3,4,128), [randn(rng,120),randn(rng,257)], collect(1.:1000.))
    for (alg,x) in zip((XABBA,QABBA,JABBA),cases), exact in (false,true)
        cfg = alg(tol=.001,alpha=.001,bits_for_len=5,bits_for_inc=23,
                  partition=2,last_dim=true,trim_method=:pad)
        b,m = fit_transform(cfg,x;exact_lengths=exact)
        io = IOBuffer()
        bytes = save_archive(io,b,m)
        payload = take!(io)
        @test bytes == length(payload)
        r,q = load_archive(IOBuffer(payload))
        @test codebook_dict(q)==codebook_dict(m)
        @test (r.rows,r.starts,r.shape,r.durations)==(b.rows,b.starts,b.shape,b.durations)
        @test inverse_transform(r,q)==inverse_transform(b,m)
        @test transform(q,x)==transform(m,x)
        @test_throws ArgumentError load_archive(IOBuffer(payload);max_bytes=bytes-1)
        @test_throws ArgumentError load_archive(IOBuffer(payload);max_samples=10)
        @test_throws ArgumentError load_archive(IOBuffer(payload[1:end-1]))
        bad = copy(payload)
        bad[end-5] ⊻= 0x01
        @test_throws ArgumentError load_archive(IOBuffer(bad))
        bad = payload[1:end-4]
        bad[5] = 0x09
        append!(bad,reinterpret(UInt8,[htol(ABBAj.crc32c(bad))]))
        @test_throws ArgumentError load_archive(IOBuffer(bad))
    end
    mktempdir() do dir
        path = joinpath(dir,"test.abj")
        x = [zeros(400);ones(100)]
        b,m = fit_transform(JABBA(alphabet_set="中文字符",tol=0,alpha=0),x;exact_lengths=true)
        @test save_archive(path,b,prepare_encoder(m)) == filesize(path)
        r,q = load_archive(path;max_samples=500)
        @test inverse_transform(r,q) == x
        r.durations[1][1] = 0
        @test_throws ArgumentError save_archive(path,r,q)
        @test_throws ArgumentError inverse_transform(r,q)
        @test_throws ArgumentError load_beef(dir)
        write(joinpath(dir,"beef_train.npy"),zeros(UInt8,128+30*470*8))
        @test_throws ArgumentError load_beef(dir)
    end
end

@testset "parallel aggregation and clustering adapters" begin
    rng = Random.Xoshiro(2028)
    z = hcat(rand(rng,1:12,19000),round.(randn(rng,19000);digits=2))
    D = ABBAj.Digitization
    for mode in ("norm","2-norm","lexi"), radius in (0.,.25)
        @test D.independent_groups(z,radius,mode,4) == D.aggregate(z,radius,mode)
    end
    @test isnothing(D.independent_groups(z,1.,"norm",4))
    @test isnothing(D.independent_groups(z,.1,"1-norm",4))
    x = randn(rng,8,4096)
    cfg = JABBA(tol=.001,alpha=.1)
    b,m = fit_transform(cfg,x)
    p,q = fit_transform(cfg,x;n_jobs=4)
    @test b.rows == p.rows && centers(m) == centers(q)
    km = QABBA(init=:kmeans,k=2)
    custom(z,k) = [v > 0 ? 2 : 1 for v in z[:,2]]
    @test size(centers(fit(km,x;clusterer=custom)),1)==2
    @test_throws ArgumentError fit(cfg,x;clusterer=custom)
    @test_throws ArgumentError fit(km,x;clusterer=(z,k)->zeros(Int,size(z,1)))
end

@testset "single series quantized presets" begin
    x = load_sample(600)
    for (preset,alg) in ((fastQABBA,QABBA),(fastXABBA,XABBA))
        b,m = fit_transform(preset(tol=.001),x;n_jobs=2)
        cfg = alg(tol=.001,alpha=.5,partition=1,r=1,random_state=2022,max_iter=2)
        a,n = fit_transform(cfg,x)
        @test length(b) == 1
        @test b == a && centers(m) == centers(n)
        z,q = fit_transform(preset(init=:kmeans,k=3,r=.5,tol=.001),x;exact_lengths=true)
        @test length(inverse_transform(z,q)) == length(x)
        @test size(centers(q),1) <= 3
    end
end
