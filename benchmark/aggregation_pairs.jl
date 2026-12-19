# Invoke from the new checkout. Load the old package with identical dependencies.
using ABBAj, Statistics, LinearAlgebra
BLAS.set_num_threads(1)
module Prior
include(joinpath(abspath(ARGS[1]), "src", "ABBAj.jl"))
end

function sample(f, calls)
    t = @timed for _ in 1:calls
        f()
    end
    return 1000t.time/calls,t.bytes/calls
end

function compare(io,z,mode,jobs)
    old() = Prior.ABBAj.Digitization.joint_aggregate(z,.1,mode,jobs)
    new() = ABBAj.Digitization.joint_aggregate(z,.1,mode,jobs)
    @assert old() == new() == ABBAj.Digitization.aggregate(z,.1,mode)
    calls = size(z,1) > 100_000 ? 1 : 4
    sample(old,calls)
    sample(new,calls)
    GC.gc()
    for pair in 1:20
        if isodd(pair)
            a,b = sample(old,calls),sample(new,calls)
        else
            b,a = sample(new,calls),sample(old,calls)
        end
        println(io,join((mode,size(z,1),jobs,pair,calls,a...,b...),','))
    end
end

function run(data,path)
    jobs = Threads.nthreads()
    jobs > 1 || error("use at least two threads")
    x = permutedims(reshape(reinterpret(Float64,read(joinpath(data,"large.train"))),20000,16))
    cfg = JABBA(tol=.001,alpha=.1)
    p = first(ABBAj.prepare(cfg,x,1))
    z = ABBAj.Digitization.scaled(p,cfg.scl)
    open(path,"w") do io
        println(io,"mode,segments,threads,pair,calls,before_ms,before_bytes,after_ms,after_bytes")
        for features in (z, repeat(z,4,1)), mode in ("norm","lexi")
            compare(io,features,mode,jobs)
        end
    end
end
run(ARGS[2],ARGS[3])
