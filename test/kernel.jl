# Standalone extension check. On GPU hosts also call check_backend(CUDABackend()).
using ABBAj, KernelAbstractions, Test

function check_backend(backend)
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
