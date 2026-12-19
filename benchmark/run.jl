# Run from the repository root with julia --project=. -t 4 benchmark/run.jl
using ABBAj, Statistics

function measure(f, name; repeats=7)
    f() # compile and warm the workload
    samples = [@timed(f()) for _ in 1:repeats]
    elapsed = median(s.time for s in samples)
    bytes = median(s.bytes for s in samples)
    println(name, " | ", round(1000elapsed; digits=3), " ms | ", Int(bytes), " bytes")
end

function main()
    println("Julia ", VERSION, " | ", Sys.MACHINE, " | ", Threads.nthreads(), " threads")
    x = [sin(i/20)+0.05cos(i/3) for i in 1:20000]
    train = [circshift(x, 13i) for i in 1:16]
    for n in (10000,100000)
        line = collect(1.0:n)
        measure(() -> compress(line;tol=0.0), "linear " * string(n))
    end
    measure(() -> fit_transform(x;tol=.001,alpha=.25), "fABBA 20000")
    for alg in (JABBA,QABBA,XABBA)
        cfg = alg(tol=.001, alpha=.25)
        batch,model = fit_transform(cfg,train)
        println(alg, " | ", sum(length,batch), " symbols | ", length(model.parameters.hashmap),
                " centers | ", compute_storage(batch,model), " estimated bits")
        for jobs in unique([1, Threads.nthreads()])
            measure(() -> fit_transform(cfg,train;n_jobs=jobs),"fit $alg jobs=$jobs")
            measure(() -> transform(model,train;n_jobs=jobs),"encode $alg jobs=$jobs")
            measure(() -> inverse_transform(batch,model;n_jobs=jobs),"decode $alg jobs=$jobs")
        end
    end
end
main()
