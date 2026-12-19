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
    end
end
check_backend(CPU())
