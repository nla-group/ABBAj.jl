@testset "indexed search agrees with an exhaustive rounded norm" begin
    rng = Random.Xoshiro(184)
    for widths in (ones(96), rand(rng,1:7,96), 1 .+ rand(rng,96))
        c = hcat(widths,randn(rng,96))
        c[1:3,:] .= c[4:4,:]
        index = ABBAj.CenterIndex(c)
        for (a,b) in [(1.,0.), (12.,-1.), (c[1,1],c[1,2]), (1.,1e200)]
            @test ABBAj.nearest_id(a,b,index) == argmin(sqrt.((a .- c[:,1]).^2 .+ (b .- c[:,2]).^2))
        end
        for _ in 1:50
            a, b = 1+10rand(rng), randn(rng)
            @test ABBAj.nearest_id(a,b,index) == ABBAj.nearest_id(a,b,c)
        end
    end
    # Different squared distances can round to the same Euclidean norm.
    δ = sqrt(eps())
    c = [2. δ; 2. 0.; 2. -δ; 3. 0.]
    @test sqrt(1+δ^2) == 1
    @test ABBAj.nearest_id(1.,0.,ABBAj.CenterIndex(c)) == 1
    @test ABBAj.nearest_id(2.,0.,ABBAj.CenterIndex([3. 0.; 1. 0.])) == 1
end

@testset "streamed encoding vs materialized segments" begin
    rng = Random.Xoshiro(2026)
    for n in (4,35), alg in (JABBA,QABBA,XABBA)
        train = randn(rng,n,192)
        test = randn(rng,n,192)
        test[1,5] = NaN
        old = copy(test)
        cfg = alg(tol=.001,alpha=.04,max_len=5)
        m = fit(cfg,train)
        batch, starts = transform(m,test;n_jobs=2)
        c = centers(m)
        @test size(c,1) >= 32
        @test isequal(old,test)
        @test starts == test[:,1]
        @test batch == first(transform(m,collect(eachrow(test))))
        chars = sort!(collect(keys(m.parameters.hashmap));by=k -> m.parameters.hashmap[k])
        expected = map(eachrow(test)) do row
            x = fillna(row,:ffill)
            p = compress(x;tol=cfg.tol,max_len=cfg.max_len)
            if alg == XABBA
                p[:,2] .= x[1 .+ cumsum(Int.(p[:,1]))]
            end
            chars[ABBAj.nearest(p,c)]
        end
        @test batch.rows == expected
        test[1,1] = Inf
        @test_throws ArgumentError transform(m,test)
    end
end

@testset "direct single-series interpolation and compact group ids" begin
    m = Model([1.5 2.2; 3.25 -1.1],Dict('α'=>1,'β'=>2))
    for s in ("αβαββ",collect("αβαββ"),"",('α','β'))
        @test inverse_transform(s,m,2) == inverse_compress(quantize(inverse_digitize(s,m)),2)
    end
    @test_throws ArgumentError inverse_transform("α",Model([1. Inf],Dict('α'=>1)))
    @test_throws ArgumentError inverse_transform("α",Model([.5 1.],Dict('α'=>1)))
    s, book = ABBAj.Digitization.encode([1. 1.; 2. -1.; 3. 3.],[3,1,3],0)
    @test s == collect("aAa")
    @test centers(book) == [2. -1.; 2. 2.]
end


@testset "read-only fast path keeps input validation" begin
    x = [1.,2.,3.]
    @test_throws ArgumentError compress(x;fillm=:unknown)
    @test_throws ArgumentError compress([1.,Inf])
    @test fillna(x) !== x
    @test compress(x;fillm="BFILL") == [2. 2. 0.]
    for cfg in (JABBA(),QABBA(),XABBA())
        @test codebook_dict(fit(cfg,x)) == codebook_dict(last(fit_transform(cfg,x)))
    end
end
