# Optional alternating checks, with both versions using the same dependencies.
using ABBAj, Statistics, LinearAlgebra
BLAS.set_num_threads(1)
module Baseline
include(joinpath(abspath(ARGS[1]), "src", "ABBAj.jl"))
end

function elapsed_ms(f, n)
    seconds = @elapsed for _ in 1:n
        f()
    end
    return 1000seconds/n
end

function paired(io, name, before, after, n)
    @assert before() == after()
    elapsed_ms(before, n)
    elapsed_ms(after, n)
    GC.gc()
    for i in 1:20
        if isodd(i)
            a, b = elapsed_ms(before,n), elapsed_ms(after,n)
        else
            b, a = elapsed_ms(after,n), elapsed_ms(before,n)
        end
        println(io, join((name,i,n,a,b,a/b),','))
    end
    flush(io)
end

function single(fit, decode, x)
    s, m = fit(x; tol=.001, alpha=.1)
    return decode(s,m,x[1])
end

function compare(data, io)
    println(io,"case,pair,repeats,before_ms,after_ms,speedup")
    for (name,n) in (("sine4k",256), ("sine32k",32), ("steps",128), ("walk",12), ("noise",10))
        x = copy(reinterpret(Float64,read(joinpath(data,name*".test"))))
        paired(io,name,
            () -> single(Baseline.ABBAj.fit_transform, Baseline.ABBAj.inverse_transform,x),
            () -> single(fit_transform,inverse_transform,x), n)
    end
    load(part) = permutedims(reshape(reinterpret(Float64,read(joinpath(data,"large."*part))),20000,16))
    x, y = load("train"), load("test")
    old = Baseline.ABBAj.fit(Baseline.ABBAj.JABBA(tol=.001,alpha=.1),x)
    new = fit(JABBA(tol=.001,alpha=.1),x)
    paired(io,"large_encode", () -> first(Baseline.ABBAj.transform(old,y)).rows,
           () -> first(transform(new,y)).rows, 1)
end

open(joinpath(ARGS[2],"paired.csv"),"w") do io
    compare(ARGS[2],io)
end
