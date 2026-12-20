# Run in a separate environment with CUDA.jl and KernelAbstractions.
using CUDA, KernelAbstractions, Test

CUDA.functional() || error("A functional CUDA device is required")
CUDA.allowscalar(false)
include(joinpath(@__DIR__,"..","test","kernel.jl"))

@testset "CUDA $(CUDA.name(CUDA.device()))" begin
    backend = get_backend(CUDA.zeros(Float64,1))
    @test KernelAbstractions.isgpu(backend)
    @test KernelAbstractions.supports_float64(backend)
    check_backend(backend)
    CUDA.synchronize()
end
