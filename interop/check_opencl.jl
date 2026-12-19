# Run in a separate environment with ABBAj, KernelAbstractions and OpenCL.jl.
using OpenCL, KernelAbstractions, Statistics
include(joinpath(@__DIR__,"..","test","kernel.jl"))

function elapsed(f)
    f()
    return median([@elapsed(f()) for _ in 1:15])*1000
end

function bench_lookup(directory)
    load(part) = permutedims(reshape(reinterpret(Float64,read(joinpath(directory,"large."*part))),20000,16))
    train,test = load("train"),load("test")
    m = fit(JABBA(tol=.001,alpha=.1),train)
    cpu = () -> transform(m,test)
    threaded = () -> transform(m,test;n_jobs=Threads.nthreads())
    reference = cpu()
    @assert reference == threaded()
    println("CPU, serial (ms) ",elapsed(cpu))
    println("CPU, threaded (ms) ",elapsed(threaded))
    for platform in OpenCL.cl.platforms(), device in OpenCL.cl.devices(platform)
        OpenCL.cl.device!(device)
        backend = OpenCLBackend()
        KernelAbstractions.supports_float64(backend) || continue
        encode = () -> transform(backend,m,test)
        @assert reference == encode()
        println(device.name," (ms) ",elapsed(encode))
    end
end

function check_devices()
    tested = 0
    @testset "OpenCL device lookup" begin
        for platform in OpenCL.cl.platforms(), device in OpenCL.cl.devices(platform)
            OpenCL.cl.device!(device)
            backend = OpenCLBackend()
            KernelAbstractions.supports_float64(backend) || continue
            @testset "$(device.name)" begin
                check_backend(backend)
            end
            tested += 1
        end
        @test tested > 0
    end
end
OpenCL.versioninfo()
check_devices()
isempty(ARGS) || bench_lookup(only(ARGS))
