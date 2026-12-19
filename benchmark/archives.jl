# Usage: julia --project=. -t 4 benchmark/archives.jl <cases.py output directory>
using ABBAj, Statistics, LinearAlgebra

function cost(f, n=1)
    f()
    times = map(1:15) do _
        t = @timed for i in 1:n
            f()
        end
        (t.time*1000/n,t.bytes/n)
    end
    return median(first.(times)), median(last.(times))
end

function measure_case(name,cfg,x,y)
    model = fit(cfg,x)
    enc = prepare_encoder(model)
    tiny = y[1:1,1:128]
    @assert transform(model,tiny)==transform(enc,tiny)
    fresh = cost(() -> transform(model,tiny), 50)
    cached = cost(() -> transform(enc,tiny), 50)
    setup = cost(() -> prepare_encoder(model))
    println(name," 128 samples, ms / bytes: build ",setup," regular ",fresh," cached ",cached)
    serial = fit_transform(cfg,x)
    jobs = Threads.nthreads()
    threaded = fit_transform(cfg,x;n_jobs=jobs)
    @assert first(serial).rows == first(threaded).rows
    @assert centers(last(serial)) == centers(last(threaded))
    println(name," fit ms / bytes, serial ",cost(() -> fit_transform(cfg,x)),
            " / threaded ",cost(() -> fit_transform(cfg,x;n_jobs=jobs)))
    if name == "large"
        p,_,_,_,_ = ABBAj.prepare(cfg,x,1)
        z = ABBAj.Digitization.scaled(p,cfg.scl)
        D = ABBAj.Digitization
        direct = () -> D.aggregate(z,cfg.alpha,cfg.sorting)
        parallel = () -> D.joint_aggregate(z,cfg.alpha,cfg.sorting,jobs)
        @assert direct() == parallel()
        println(name," sort and aggregate ms / bytes, serial ",cost(direct),
                " / threaded ",cost(parallel))
    end
    for exact in (false,true)
        b,_ = transform(enc,y;exact_lengths=exact)
        mktempdir() do dir
            path = joinpath(dir,"test.abj")
            count = save_archive(path,b,enc)
            @assert count == filesize(path)
            r,m = load_archive(path)
            decoded = inverse_transform(r,m;restore_shape=false)
            @assert decoded == inverse_transform(b,enc;restore_shape=false)
            changed = sum(length(row)!=size(y,2) for row in decoded)
            @assert !exact || changed==0
            err = sum(abs2(y[i,j]-decoded[i][min(j,end)]) for i in axes(y,1), j in axes(y,2))
            println(name," exact=",exact," bytes=",count," ratio=",sizeof(y)/count,
                    " changed=",changed," clock_rmse=",sqrt(err/length(y)))
        end
    end
end

function run(data)
    println("Julia ",VERSION," / ",Threads.nthreads()," threads")
    BLAS.set_num_threads(1)
    load(name,part,n) = permutedims(reshape(reinterpret(Float64,read(joinpath(data,name*"."*part))),n,:))
    train,test = (load("beef",p,470) for p in ("train","test"))
    for alg in (JABBA,QABBA,XABBA)
        measure_case(string(alg),alg(tol=.0005,alpha=.1),train,test)
    end
    measure_case("large",JABBA(tol=.001,alpha=.1),load("large","train",20000),load("large","test",20000))
end
run(only(ARGS))
