# Run in isolated environments for each revision. See benchmark/README.md.
using ABBAj, Statistics, LinearAlgebra
BLAS.set_num_threads(1)
const D = ABBAj.Digitization

function measure(f; reps=15)
    f()
    t = @elapsed f()
    n = clamp(ceil(Int,.003/max(t,1e-9)),1,128)
    GC.gc(false)
    samples = map(1:reps) do _
        sample = @timed for _ in 1:n
            f()
        end
        (sample.time*1000/n, sample.bytes/n)
    end
    times = first.(samples)
    return (median(times),minimum(times),maximum(times),median(last.(samples)),n)
end

function archive(b,m,packed)
    io = IOBuffer()
    if packed
        save_archive(io,b,m;packed=true)
    else
        save_archive(io,b,m)
    end
    return take!(io)
end

function benchmark(io,root,name,cfg,x,y,previous,devices)
    jobs = Threads.nthreads()
    b,m = fit_transform(cfg,x)
    p,_,_,_,_ = ABBAj.prepare(cfg,x,1)
    z = D.scaled(p,cfg.scl)
    serial() = D.aggregate(z,cfg.alpha,cfg.sorting)
    parallel() = D.joint_aggregate(z,cfg.alpha,cfg.sorting,jobs)
    @assert serial() == parallel()
    threaded = fit_transform(cfg,x;n_jobs=jobs)
    @assert b.rows == threaded[1].rows && centers(m) == centers(threaded[2])
    ref = transform(m,y)
    query = first(ref)
    function emit(f,stage,device="CPU";bytes="",ratio="",rmse="",changed="",resident="")
        times = measure(f)
        row = (name,device,stage,length(y),sum(length,query),size(centers(m),1),
               times...,bytes,ratio,rmse,changed,resident)
        println(io,join(row,','))
        flush(io)
    end
    emit(serial,"aggregate1")
    emit(parallel,"aggregateN")
    emit(() -> fit_transform(cfg,x),"fit1")
    emit(() -> fit_transform(cfg,x;n_jobs=jobs),"fitN")
    emit(() -> transform(m,y),"encode1")
    emit(() -> transform(m,y;n_jobs=jobs),"encodeN")
    emit(() -> inverse_transform(query,m;restore_shape=false),"decode")
    for exact in (false,true)
        batch = exact ? first(transform(m,y;exact_lengths=true)) : query
        decoded = inverse_transform(batch,m;restore_shape=false)
        err = sum(abs2(y[i,j]-decoded[i][min(j,end)]) for i in axes(y,1), j in axes(y,2))
        changed = count(row -> length(row)!=size(y,2),decoded)
        @assert !exact || changed==0
        for packed in (previous ? (false,) : (false,true))
            fmt = packed ? "ABJ2" : "ABJ1"
            suffix = exact ? "_exact" : ""
            export_batch = () -> archive(batch,m,packed)
            data = export_batch()
            path = joinpath(root,name*suffix*"."*fmt)
            write(path,data)
            bytes = filesize(path)
            read_batch = () -> load_archive(IOBuffer(data))
            stored,model = read_batch()
            @assert stored.rows == batch.rows && stored.durations == batch.durations
            @assert codebook_dict(model)==codebook_dict(m)
            @assert inverse_transform(stored,model;restore_shape=false)==decoded
            emit(export_batch,"write_"*fmt*suffix;bytes,ratio=sizeof(y)/bytes,
                 rmse=sqrt(err/length(y)),changed)
            emit(read_batch,"read_"*fmt*suffix)
        end
    end
    for (device_name,backend) in devices
        activate(backend)
        device_bench(emit,backend(),m,y,ref,device_name,previous,jobs)
    end
end

function device_bench(emit,backend,m,y,ref,name,previous,jobs)
    fresh = () -> transform(backend,m,y)
    @assert fresh() == ref
    emit(fresh,"fresh",name)
    previous && return
    for mode in (:scan,:indexed)
        build = () -> prepare_encoder(backend,m;search=mode)
        enc = build()
        repeat = () -> transform(enc,y)
        @assert repeat() == ref
        emit(build,"build_"*string(mode),name;resident=sizeof(first(enc.index.arrays)))
        emit(repeat,"reuse_"*string(mode),name)
        if mode == :indexed
            threaded = () -> transform(enc,y;n_jobs=jobs)
            @assert threaded() == ref
            emit(threaded,"reuse_indexedN",name)
        end
    end
end

function run(data,root,stage,devices)
    previous = stage == "before"
    mkpath(root)
    println("Julia ",VERSION," threads=",Threads.nthreads()," samples=15")
    open(joinpath(root,"metrics.csv"),"w") do io
        println(io,"case,device,phase,points,symbols,centers,median_ms,min_ms,max_ms,alloc_bytes,calls_per_sample,file_bytes,ratio,clock_rmse,changed_rows,resident_bytes")
        for (name,input,alg,n,tol,bits) in (
                ("beef","beef",XABBA,470,.0005,(8,16)),
                ("bits","beef",QABBA,470,.0005,(5,11)),
                ("rough","rough",JABBA,2048,.001,(8,16)),
                ("waves","waves",QABBA,4096,.001,(8,16)),
                ("large","large",JABBA,20000,.001,(8,16)))
            loadfile(part) = permutedims(reshape(reinterpret(Float64,read(joinpath(data,input*"."*part))),n,:))
            cfg = alg(tol=tol,alpha=.1,bits_for_len=bits[1],bits_for_inc=bits[2])
            benchmark(io,root,name,cfg,loadfile("train"),loadfile("test"),previous,devices)
            println(name," complete")
        end
    end
end

if length(ARGS)==4 && ARGS[4]=="opencl"
    using KernelAbstractions, OpenCL
    struct CLDevice{T}
        d::T
    end
    activate(x::CLDevice) = OpenCL.cl.device!(x.d)
    (x::CLDevice)() = OpenCLBackend()
    devices = [(replace(dev.name,','=>' '), CLDevice(dev)) for platform in OpenCL.cl.platforms()
               for dev in OpenCL.cl.devices(platform) if "cl_khr_fp64" in dev.extensions]
    isempty(devices) && error("no Float64 OpenCL devices")
    run(ARGS[1:3]...,devices)
else
    run(ARGS...,())
end
