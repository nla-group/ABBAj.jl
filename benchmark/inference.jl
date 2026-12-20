# Compare prepared encoders with reusable workspaces. See benchmark/README.md.
using ABBAj, Statistics, LinearAlgebra
BLAS.set_num_threads(1)
const BEFORE = ARGS[3]=="before"
const JOBS = Threads.nthreads()

function measure(f)
    f()
    t = @elapsed f()
    n = clamp(ceil(Int,.002/max(t,1e-9)),1,64)
    GC.gc(false)
    samples = map(1:15) do _
        m = @timed for _ in 1:n
            f()
        end
        (1000m.time/n,m.bytes/n)
    end
    times = first.(samples)
    return median(times),minimum(times),maximum(times),median(last.(samples)),n
end

function emit(f,io,meta,device,stage;route="",bytes="",ratio="",rmse="",maxdiff="",first_ms="",storage="")
    stats = measure(f)
    println(io,join((meta...,device,stage,route,stats...,bytes,ratio,rmse,maxdiff,first_ms,storage),','))
    flush(io)
end

function files(io,meta,m,b,x,ref,root)
    for mode in (BEFORE ? (:none,) : (:none,:huffman,:auto))
        function store()
            buf = IOBuffer()
            if BEFORE
                save_archive(buf,b,m;packed=true)
            else
                save_archive(buf,b,m;entropy=mode,packed=true)
            end
            return take!(buf)
        end
        raw = store()
        path = joinpath(root,meta[1]*"_"*string(mode)*".abj")
        write(path,raw)
        bytes = filesize(path)
        readback() = load_archive(IOBuffer(raw))
        r,q = readback()
        @assert r.rows==b.rows && r.durations==b.durations && inverse_transform(r,q)==ref
        emit(store,io,meta,"CPU","write_"*string(mode);route=String(raw[1:4]),bytes,ratio=sizeof(x)/bytes)
        emit(readback,io,meta,"CPU","read_"*string(mode))
    end
    BEFORE && return
    ws = CodecWorkspace(m)
    for mode in (:none,:auto)
        step = max(1,cld(size(x,1),4))
        function stream()
            buf = IOBuffer()
            compress_stream(buf,ws,x;block_size=step,entropy=mode,n_jobs=JOBS)
            return take!(buf)
        end
        raw = stream()
        path = joinpath(root,meta[1]*"_"*string(mode)*".abs")
        write(path,raw)
        bytes = filesize(path)
        parts = Matrix{Float64}[]
        decompress_stream(y->push!(parts,y),path)
        @assert reduce(vcat,parts)==ref
        emit(stream,io,meta,"CPU","stream_write_"*string(mode);bytes,ratio=sizeof(x)/bytes)
        emit(()->decompress_stream(identity,IOBuffer(raw);n_jobs=JOBS),io,meta,"CPU","stream_read_"*string(mode))
    end
end

function reusable(io,meta,device,ws,x,b,ref,jobs,prefix)
    y = similar(x)
    encode() = transform!(ws,x;exact_lengths=true,n_jobs=jobs)
    decode() = inverse_transform!(y,ws,b;n_jobs=jobs)
    cycle() = reconstruct!(y,ws,x;n_jobs=jobs)
    elapsed = @elapsed r,s = encode()
    @assert r.rows == b.rows && r.durations == b.durations && s==b.starts
    storage = ws.device===nothing || execution_path(ws)===:cpu ? 0 :
        sizeof(ws.device.samples)+sizeof(ws.device.codes)+sizeof(ws.device.starts)
    emit(encode,io,meta,device,prefix*"_encode";route=execution_path(ws),first_ms=1000elapsed,storage)
    for (op,f) in (("decode",decode),("roundtrip",cycle))
        elapsed = @elapsed f()
        scratch = ws.device===nothing || execution_path(ws)===:cpu ? 0 :
            sizeof(ws.device.samples)+sizeof(ws.device.codes)+sizeof(ws.device.starts)+sizeof(ws.device.tree)
        diff = maximum(abs.(ref.-y))
        @assert isapprox(ref,y;rtol=1e-11,atol=1e-10)
        emit(f,io,meta,device,prefix*"_"*op;route=execution_path(ws),rmse=sqrt(mean(abs2,x.-y)),
             maxdiff=diff,first_ms=1000elapsed,storage=scratch)
    end
end

function hardware(io,meta,name,backend,m,x,b,ref)
    if BEFORE
        prepared = prepare_encoder(backend,m;search=:indexed)
        hybrid() = transform(prepared,x;exact_lengths=true,n_jobs=JOBS)
        r,s = hybrid()
        @assert r.rows==b.rows && r.durations==b.durations && s==b.starts
        emit(hybrid,io,meta,name,"hybrid_encode")
        emit(()->inverse_transform(first(hybrid()),m;n_jobs=JOBS),io,meta,name,"hybrid_roundtrip")
    else
        for policy in (:gpu,:auto)
            ws = CodecWorkspace(backend,m;execution=policy)
            reusable(io,meta,name,ws,x,b,ref,JOBS,string(policy))
        end
    end
end

function compare(io,name,cfg,train,x,devices,root)
    m = fit(cfg,train)
    enc = prepare_encoder(m)
    b,_ = transform(enc,x;exact_lengths=true)
    ref = inverse_transform(b,m)
    meta = (name,size(x)...,sum(length,b),length(enc.chars))
    for jobs in (1,JOBS)
        if BEFORE
            create() = transform(enc,x;exact_lengths=true,n_jobs=jobs)
            emit(create,io,meta,"CPU","base$(jobs)_encode")
            emit(()->inverse_transform(b,m;n_jobs=jobs),io,meta,"CPU","base$(jobs)_decode")
            emit(()->inverse_transform(first(create()),m;n_jobs=jobs),io,meta,"CPU","base$(jobs)_roundtrip";
                 rmse=sqrt(mean(abs2,x.-ref)))
        else
            reusable(io,meta,"CPU",CodecWorkspace(m),x,b,ref,jobs,"ws$jobs")
        end
    end
    files(io,meta,m,b,x,ref,root)
    for (device,activate) in devices
        hardware(io,meta,device,activate(),m,x,b,ref)
    end
    println(name," done")
end

include("kernels.jl")

function main(data,root,devices)
    mkpath(root)
    println(VERSION," threads ",JOBS)
    open(joinpath(root,"metrics.csv"),"w") do io
        println(io,"case,rows,width,symbols,centers,device,phase,route,median_ms,min_ms,max_ms,alloc_bytes,calls,file_bytes,ratio,rmse,max_abs_diff,first_ms,device_scratch_bytes")
        for (name,source,width,cfg) in (("beef","beef",470,XABBA(tol=.0005,alpha=.1)),
            ("waves","waves",4096,QABBA(tol=.001,alpha=.1)),
            ("large","large",20000,JABBA(tol=.001,alpha=.1)),
            ("wide","large",128,JABBA(tol=.001,alpha=.1)),
            ("repeated","large",128,JABBA(tol=.001,alpha=.1,max_len=1)))
            load(part) = permutedims(reshape(reinterpret(Float64,read(joinpath(data,source*"."*part))),width,:))
            train,x = load("train"),load("test")
            if name=="repeated"
                train = train[1:32,:]
                fill!(x,0.0)
            end
            if ARGS[3] in ("streams","streams-base")
                name=="large" || continue
                jobs = ARGS[3]=="streams" ? unique([1,2,JOBS]) : [1]
                for alg in (JABBA,XABBA)
                    stream_workers(io,string(alg),alg(tol=.001,alpha=.1,max_len=4096,partition=1),
                                   train,x,jobs,root)
                end
            elseif ARGS[3]=="greedy"
                name=="large" && greedy(io,x)
            elseif ARGS[3] in ("adaptive","adaptive-base","native")
                name in ("waves","large","wide") && adaptive(io,name,train,x,devices)
            elseif ARGS[3]=="clustering"
                name=="repeated" && continue
                clustering(io,name,train,x,devices)
                name=="wide" && clustering(io,"endpoints",repeat(train,8,1),x,devices)
            elseif ARGS[3]=="kernels"
                name=="repeated" || kernels(io,name,train,x,devices)
            else
                compare(io,name,cfg,train,x,devices,root)
            end
        end
    end
end

if length(ARGS)==4 && ARGS[4]=="opencl"
    using KernelAbstractions, OpenCL
    function activate(d)
        OpenCL.cl.device!(d)
        return OpenCLBackend()
    end
    devices = [(replace(d.name,','=>' '),()->activate(d)) for p in OpenCL.cl.platforms()
               for d in OpenCL.cl.devices(p) if "cl_khr_fp64" in d.extensions]
    isempty(devices) && error("no Float64 device")
    main(ARGS[1],ARGS[2],devices)
elseif length(ARGS)==4 && ARGS[4]=="cuda"
    using CUDA, KernelAbstractions
    CUDA.functional() || error("A functional CUDA device is required")
    CUDA.allowscalar(false)
    backend = get_backend(CUDA.zeros(Float64,1))
    device = "CUDA "*replace(CUDA.name(CUDA.device()),','=>' ')
    main(ARGS[1],ARGS[2],[(device,()->backend)])
elseif length(ARGS)>3
    error("expected opencl or cuda")
else
    main(ARGS[1],ARGS[2],())
end
