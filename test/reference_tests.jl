function check_joint(alg,x,held,alpha,expected,reference,heldsymbols,decoded)
    @testset "$alg alpha=$alpha" begin
        b, m = fit_transform(alg(;tol=.01,alpha),x)
        @test String.(b) == expected
        if alg == JABBA
            @test centers(m) ≈ reference atol=1e-12
        else
            @test m.parameters.lengths.codes == reference[:,1]
            @test m.parameters.values.codes == reference[:,2]
        end
        z, starts = transform(m,held)
        @test String.(z) == heldsymbols
        y = inverse_transform(z,m,starts; restore_shape=false)
        @test only(y) ≈ decoded atol=1e-10
    end
end

@testset "Python reference" begin
    include("reference/joint_cases.jl")
end
