@testset "shared codebooks" begin
    sales = [0 0 0 2 0 0 0 0 0 1 0 0; 0 0 1 0 0 0 0 3 0 0 0 0]
    for T in (Int32, Int64, Float32, Float64)
        b,m = fit_transform(JABBA(tol=.01,alpha=.1),T.(sales))
        @test inverse_transform(b,m) ≈ sales
        z,s = transform(m,T.(sales))
        @test inverse_transform(z,m,s) ≈ sales
    end
    t = range(0,12,length=120)
    training = [sin.(t),cos.(t)]
    held = [sin.(t .+ .1)]
    for alg in (JABBA,QABBA,XABBA)
        cfg = alg(tol=.01,alpha=.1)
        batch, model = fit_transform(cfg,training;n_jobs=1)
        parallel, second = fit_transform(cfg,training;n_jobs=2)
        @test batch == parallel
        @test batch.starts == parallel.starts
        @test centers(model) == centers(second)
        @test inverse_transform(batch,model) == inverse_transform(parallel,second;n_jobs=2)
        old = codebook_dict(model)
        z, starts = transform(model,held;n_jobs=2)
        @test length(z) == 1
        @test starts == [held[1][1]]
        @test codebook_dict(model) == old
        y = only(inverse_transform(z,model,starts))
        @test first(y) == first(starts)
        @test all(isfinite,y)
        @test inverse_transform(String.(z),model,starts) == [y]
        restored = codebook_from_dict(old)
        @test transform(restored,held) == (z,starts)
        @test inverse_transform(batch,restored) == inverse_transform(batch,model)
        @test sum(symbol_counts(batch,model)) == sum(length,batch)
        @test sum(symbol_counts(batch,model;normalize=true);dims=2) ≈ ones(2,1)
        @test_throws ArgumentError inverse_transform(z,model,Float64[])
        @test_throws ArgumentError inverse_transform(z,model,[NaN])
        @test_throws ArgumentError inverse_transform(["?"],model,[0.])
        @test_throws ArgumentError codebook_from_dict(merge(old,Dict("alphabets"=>["?","?"])))
        if alg != JABBA
            @test eltype(model.parameters.lengths.codes) == Int8
            @test eltype(model.parameters.values.codes) == Int16
            old["lengths"]["codes"][1] = 256
            @test_throws ArgumentError codebook_from_dict(old)
        end
        @test compute_storage(batch,model) == sum(length,batch)*8 + 128 +
            (alg == JABBA ? size(centers(model),1)*128 : size(centers(model),1)*24+256)
        constant = [ones(20),fill(3.,20)]
        c,cm = fit_transform(cfg,constant)
        @test inverse_transform(c,cm) == constant
        @test centers(fit(cfg,constant)) == centers(cm)
        gaps = [[missing,1.,NaN,3.,missing]]
        gapbatch, _ = fit_transform(alg(fillna=:bfill),gaps)
        @test gapbatch.starts == [1.]
        @test isequal(gaps,[[missing,1.,NaN,3.,missing]])
    end
    # A held-out starting value affects all increments but not the final
    # absolute endpoint of XABBA.
    for alg in (QABBA,XABBA)
        b,m = fit_transform(alg(),[0.,1.,2.])
        @test last(inverse_transform(b,m,[10.])) == (alg == QABBA ? 12. : 2.)
    end
    m = fit(XABBA(tol=.01,alpha=.1),[[0.,1.,2.,-1.,3.]])
    @test length(only(first(transform(m,[[0.,1.05,2.]])))) == 1
    m = fit(JABBA(tol=0,alpha=0),[[0.,1.,0.]])
    m.parameters.centers .= [2. 2.0^-26; 2. 0.]
    @test first(transform(m,[[0.,0.]]))[1] == ['A']
    m = fit(JABBA(tol=.1),[[0.,1.,2.,3.]])
    @test m.alpha ≈ (30*3*.1^2/(3^4*4))^.25
end

@testset "parallel partitions and tensor layouts" begin
    x = sin.(range(0,12,length=103))
    for count in (1,2,7,103,200)
        p = compress(x;tol=0,partition=count,n_jobs=3)
        @test sum(p[:,1])==102
        @test inverse_compress(p,first(x)) ≈ x atol=1e-12
        s,m = fit_transform(x;tol=0,alpha=0,partition=count,n_jobs=3)
        @test inverse_transform(s,m,first(x)) ≈ x atol=1e-12
    end
    @test sum(compress(x;partition_rate=1e-10,n_jobs=2)[:,1]) == 102
    @test_throws ArgumentError compress(x;partition=3,partition_rate=.5)
    b, m = fit_transform(JABBA(tol=0,alpha=0,max_len=1),x;n_jobs=3)
    @test length.(b)==[34,33,33]
    @test inverse_transform(b,m;n_jobs=2) ≈ x atol=1e-12
    for jobs in (1,3,4,-1)
        z,s = transform(m,x;n_jobs=jobs)
        y = inverse_transform(z,m,s;n_jobs=2)
        @test length(y)==103 && all(isfinite,y)
    end
    for alg in (JABBA,QABBA,XABBA), last_dim in (true,false)
        cfg = alg(tol=0,alpha=0,last_dim=last_dim,bits_for_inc=24)
        x3 = reshape(collect(1.:48.),2,3,8)
        b,m = fit_transform(cfg,x3;n_jobs=2)
        @test length(b)==(last_dim ? 6 : 2)
        @test b.starts == (last_dim ? [1.,3.,5.,2.,4.,6.] : [1.,2.])
        @test inverse_transform(b,m) ≈ x3 atol=1e-4
        held = x3[1:1,:,:]
        z,s = transform(m,held)
        @test size(inverse_transform(z,m,s)) == size(held)
        @test size(inverse_transform(b,m))==size(x3)
        @test length(inverse_transform(b,m;restore_shape=false)) == length(b)
    end
    for init in (:kmeans,:sampled,"f-kmeans")
        cfg = JABBA(init=init,k=3,r=.5,random_state=2)
        b,m = fit_transform(cfg,[x,reverse(x)];n_jobs=2)
        @test 1 <= size(centers(m),1) <= 3
        @test first(fit_transform(cfg,[x,reverse(x)];n_jobs=2)) == b
        @test all(isfinite,centers(m))
    end
    @test size(centers(fit(fastABBA(k=100),fill(4.,20))),1)==1
    @test all(isfinite,centers(fit(JABBA(scl=0),x)))
    @test ABBAj.resized([1,2,3,4],3,:keep_ends) == [1,2,4]
    @test ABBAj.resized([1,2,3,4],3,:pad) == [1,2,3]
    @test ABBAj.resized([1,2],4,:pad) == [1,2,2,2]
end

@testset "quantization and input validation" begin
    for bits in (2,4,8,12,16,24,32)
        x = [-2.,-.3,.7,3.]
        q = quantize_values(x;bits)
        @test maximum(abs.(dequantize(q).-x)) <= q.scale/2+1e-14
        @test extrema(q.codes) == (-(1<<(bits-1)), (1<<(bits-1))-1)
        @test dequantize(quantize_values(fill(4,6);bits))==fill(4.,6)
    end
    for data in ([],[1],[[1]],[[1,Inf]],[[1,2im]],zeros(2,1))
        @test_throws ArgumentError fit(JABBA(),data)
    end
    for args in ((;bits_for_len=1),(;bits_for_inc=33),(;partition=0),(;r=0),
                 (;max_len=0),(;init=:unknown),(;k=0),(;eta=0),(;scl=NaN))
        @test_throws ArgumentError QABBA(;args...)
    end
    @test_throws ArgumentError fit(JABBA(),[[1,2]];n_jobs=0)
    @test_throws ArgumentError fit(JABBA(),[[1,2]];n_jobs=true)
    @test isempty(Test.detect_ambiguities(ABBAj;recursive=true))
end
