# Same Julia process, alternating old/new order. Use a3e3ceb as the base.
using ABBAj, Statistics, LinearAlgebra
BLAS.set_num_threads(1)
module Previous
include(joinpath(abspath(ARGS[1]),"src","ABBAj.jl"))
end
const Old = Previous.ABBAj

function measure_pair(f)
    result = @timed for _ in 1:3
        f()
    end
    return result.time*1000/3,result.bytes/3
end

function paired(io,data,width,jobs)
    load(part) = permutedims(reshape(reinterpret(Float64,read(joinpath(data,"large."*part))),width,:))
    train,x = load("train"),load("test")
    y = similar(x)
    base = Old.prepare_encoder(Old.fit(Old.JABBA(tol=.001,alpha=.1),train))
    ws = CodecWorkspace(fit(JABBA(tol=.001,alpha=.1),train))
    function before()
        b,_ = Old.transform(base,x;n_jobs=jobs,exact_lengths=true)
        return Old.inverse_transform(b,base;n_jobs=jobs)
    end
    after() = reconstruct!(y,ws,x;n_jobs=jobs)
    @assert before()==after()
    measure_pair(before)
    measure_pair(after)
    GC.gc()
    for i in 1:20
        if isodd(i)
            a,b = measure_pair(before),measure_pair(after)
        else
            b,a = measure_pair(after),measure_pair(before)
        end
        println(io,join((size(x)...,jobs,i,a...,b...),','))
    end
end

open(ARGS[3],"w") do io
    println(io,"rows,width,jobs,pair,before_ms,before_bytes,after_ms,after_bytes")
    for width in (20000,128), jobs in (1,Threads.nthreads())
        paired(io,ARGS[2],width,jobs)
    end
end
