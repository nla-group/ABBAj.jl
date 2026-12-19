# Evaluate the original residual formula independently of the online update.
function direct_segments(x,tol,limit)
    a = 1
    result = Int[]
    while a < length(x)
        accepted = 1
        for w in 2:min(limit,length(x)-a)
            slope = (x[a+w]-x[a])/w
            err = sum(abs2(x[a]+j*slope-x[a+j]) for j in 1:w-1)
            err <= tol*(w-1)+eps(Float64) || break
            accepted = w
        end
        push!(result,accepted)
        a += accepted
    end
    return result
end

@testset "online error update vs direct residuals" begin
    rng = Random.Xoshiro(2026)
    for x in (randn(rng,257),cumsum(randn(rng,257)),fill(3.4,257),
              sin.(range(0,14,length=257)), collect(0.:256.)),
        tol in (0.,1e-6,.001,.1,1.0), limit in (1,7,300)
        p = compress(x;tol,max_len=limit)
        @test p[:,1] == direct_segments(x,tol,limit)
        @test all(p[:,3] .<= tol .* (p[:,1].-1) .+ eps(Float64))
    end
    long = compress(1:100_000; tol=0)
    @test long == [99999. 99999. 0.]
    @test_throws ArgumentError compress([-floatmax(Float64),floatmax(Float64)])
end
