# Standalone extension check. On GPU hosts also call check_backend(CUDABackend()).
using ABBAj, KernelAbstractions, Test


function pipeline_tests(backend)
    x = [sin(i/3+j)+.01cos(i*j) for j in 1:7,i in 1:257]
    for alg in (JABBA,QABBA,XABBA), search in (:indexed,:scan)
        m = fit(alg(tol=.0005,alpha=.15,max_len=18),x)
        ws = CodecWorkspace(backend,m;execution=:gpu,search)
        for y in (x,x[:,1:2],x[:,1:113]), exact_lengths in (false,true)
            b,s = transform!(ws,y;exact_lengths)
            ref,_ = transform(m,y;exact_lengths)
            @test b.rows == ref.rows && b.durations == ref.durations && s == ref.starts
            out = similar(y)
            expected = inverse_transform(ref,m;restore_shape=true)
            @test inverse_transform!(out,ws,ref) ≈ expected
            @test reconstruct!(out,ws,y;exact_lengths) ≈ expected
            @test execution_path(ws)==:gpu
        end
    end
    m = fit(JABBA(tol=.1),x)
    auto = CodecWorkspace(backend,m)
    @test first(transform!(auto,x)) == first(transform(m,x))
    @test execution_path(auto)==:cpu
    wide = repeat(x,20,1)
    for _ in 1:2
        b,_ = transform!(auto,wide;exact_lengths=true)
        @test b.rows == first(transform(m,wide)).rows
        expected = inverse_transform(b,m)
        @test inverse_transform!(similar(wide),auto,b) ≈ expected
        @test reconstruct!(similar(wide),auto,wide) ≈ expected
    end
    @test length(auto.routes) == 3
    # Long straight segments exceed the speculative cap, including one
    # breakpoint immediately beyond the candidate window.
    z = repeat(reshape(collect(1.:257.),1,:),3,1)
    z[2,34:end] .+= 2.0
    z[3,65:end] .-= 10.0
    line = fit(JABBA(tol=0.,alpha=.1),z)
    direct = CodecWorkspace(backend,line;execution=:gpu)
    expected,_ = transform(line,z;exact_lengths=true)
    got,_ = transform!(direct,z;exact_lengths=true)
    @test got.durations==expected.durations && got.rows==expected.rows
    @test reconstruct!(similar(z),direct,z) ≈ inverse_transform(expected,line)
    wide[1,1] = NaN
    @test first(transform!(auto,wide)).rows == first(transform(m,wide)).rows
    @test execution_path(auto)==:cpu
    prepared = prepare_encoder(backend,m;search=:indexed)
    kept = CodecWorkspace(prepared;execution=:gpu)
    @test kept.device.index === prepared.index
    @test first(transform!(kept,x)).rows==first(transform(m,x)).rows
    forced = CodecWorkspace(backend,m;execution=:gpu)
    @test_throws ArgumentError transform!(forced,x[1,:])
    @test_throws ArgumentError transform!(forced,fill(NaN,3,4))
    @test_throws ArgumentError CodecWorkspace(backend,m;execution=:other)
end

function check_backend(backend)
    pipeline_tests(backend)
    @test !isnothing(Base.get_extension(ABBAj,:ABBAjKernelExt))
    x = [sin(i/3+j)+.01cos(i*j) for j in 1:4,i in 1:257]
    for alg in (JABBA,QABBA,XABBA)
        m = fit(alg(tol=.0005,alpha=.15),x)
        b,s = transform(backend,m,x;exact_lengths=true)
        ref,t = transform(m,x;exact_lengths=true)
        @test b.rows == ref.rows
        @test b.durations == ref.durations && s == t
        @test inverse_transform(b,m) == inverse_transform(ref,m)
        for mode in (:indexed,:scan,:auto)
            enc = prepare_encoder(backend,m;search=mode)
            resident = enc.index.arrays
            @test transform(enc,x;exact_lengths=true)[1].durations == ref.durations
            @test transform(enc,x;n_jobs=2) == (ref,t)
            @test transform(enc,x[:,1:27]) == transform(m,x[:,1:27])
            @test enc.index.arrays === resident
            @test inverse_transform(b,enc) == inverse_transform(ref,m)
        end
        @test_throws ArgumentError prepare_encoder(backend,m;search=:invalid)
    end
    # Adversarial ties and a first center that is not first in sorted order.
    for centers in ([2. sqrt(eps()); 2. 0.; 2. -sqrt(eps())],
                    [3. 0.;1. 0.;3. 0.], [1. 0.;1. 0.;1. 0.],
                    [1. 0.;2. 1.;3. -1.])
        m = Fitted(JABBA(tol=0.),Model(centers,Dict('a'=>1,'b'=>2,'c'=>3)),0.)
        enc = prepare_encoder(backend,m;search=:indexed)
        y = [[0.,0.],[0.,0.,0.],[0.,2.,4.],[0.,-2.,-4.],[0.,1e200]]
        @test transform(enc,y) == transform(m,y)
        before = transform(enc,y)
        m.parameters.centers .= 100.
        @test transform(enc,y) == before
    end
end
check_backend(CPU())
