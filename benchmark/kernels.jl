# Measure end-to-end fitting, then evaluate each learned model on held-out
# rows. Device and CPU K-means choose different seeds and can differ in error.
function training(io,name,cfg,train,x,device,backend;route=cfg.init)
    args = isnothing(backend) ? (cfg,train) : (backend,cfg,train)
    train_model() = fit(args...;n_jobs=JOBS)
    train_batch() = fit_transform(args...;n_jobs=JOBS,exact_lengths=true)
    model = train_model()
    if ARGS[3] in ("adaptive","native") && !isnothing(backend) && cfg.init!==:agg
        stats = Ref{NamedTuple}()
        @assert centers(fit(args...;stats))≈centers(model)
        println(join(("iterations",name,device,route,stats[].iterations,stats[].updates,get(stats[],:selected,stats[].updates)),','))
    end
    batch,other = train_batch()
    @assert centers(model) ≈ centers(other)
    @assert size(inverse_transform(batch,other)) == size(train)
    b = first(transform(model,x;exact_lengths=true))
    y = inverse_transform(b,model)
    buf = IOBuffer()
    bytes = save_archive(buf,b,model;entropy=:auto)
    @assert position(buf)==bytes
    meta = (name,size(train)...,sum(length,b),size(centers(model),1))
    for (op,f) in (("fit",train_model),("fit_transform",train_batch))
        emit(f,io,meta,device,op;route,bytes,ratio=sizeof(x)/bytes,rmse=sqrt(mean(abs2,x.-y)))
    end
end

function scans(io,name,x,m,device,backend)
    b = first(transform(m,x;exact_lengths=true))
    ref = inverse_transform(b,m)
    meta = (name,size(x)...,sum(length,b),size(centers(m),1))
    y = similar(x)
    for scan in (:serial,:parallel)
        ws = CodecWorkspace(backend,m;execution=:gpu,scan)
        decode() = inverse_transform!(y,ws,b)
        @assert isapprox(decode(),ref;rtol=1e-10,atol=1e-9)
        d = ws.device
        storage = sizeof(d.samples)+sizeof(d.codes)+sizeof(d.starts)+sizeof(d.tree)
        emit(decode,io,meta,device,"decode";route=scan,storage,
             rmse=sqrt(mean(abs2,x.-y)),maxdiff=maximum(abs.(y.-ref)))
    end
end

function continuous_streams(io,m,x)
    series = vec(permutedims(x))
    ref = inverse_transform(first(transform(m,series;exact_lengths=true)),m)
    ws = CodecWorkspace(m)
    for step in (4096,65536,length(series)), continuous in (false,true)
        function encode()
            buf = IOBuffer()
            compress_stream(buf,ws,series;block_size=step,continuous)
            return take!(buf)
        end
        data = encode()
        pieces = Vector{Float64}[]
        decompress_stream(y->push!(pieces,y),IOBuffer(data))
        y = reduce(vcat,pieces)
        @assert length(y)==length(series)
        if continuous || step==length(series)
            @assert y==ref
        end
        meta = ("vector",1,length(series),"",size(centers(m),1))
        route = string(continuous ? "ABS2_" : "ABS1_",step)
        decode() = decompress_stream(identity,IOBuffer(data))
        for (op,f) in (("stream_write",encode),("stream_read",decode))
            emit(f,io,meta,"CPU",op;route,bytes=length(data),ratio=sizeof(series)/length(data),
                 rmse=sqrt(mean(abs2,series.-y)),maxdiff=maximum(abs.(y.-ref)))
        end
    end
end

function kernels(io,name,train,x,devices)
    cfg = JABBA(tol=.001,init=:kmeans,k=16,max_iter=5,random_state=2022)
    training(io,name,cfg,train,x,"CPU",nothing)
    m = fit(JABBA(tol=.001,alpha=.1,partition=1),train)
    name=="large" && continuous_streams(io,m,x)
    if name=="wide"
        # Longer batches amortize kernel launches. Endpoints avoid cumulative
        # increment drift in the held-out reconstruction.
        bigtrain = repeat(train,8,1)
        bigcfg = XABBA(tol=.001,init=:kmeans,k=64,max_iter=10)
        training(io,"endpoints",bigcfg,bigtrain,x,"CPU",nothing)
    end
    for (device,activate) in devices
        backend = activate()
        training(io,name,cfg,train,x,device,backend)
        name=="wide" && training(io,"endpoints",bigcfg,bigtrain,x,device,backend)
        scans(io,name,x,m,device,backend)
        if name=="large"
            scans(io,"vector",reshape(vec(permutedims(x)),1,:),m,device,backend)
        end
    end
end


function clustering(io,name,train,x,devices)
    alg = name=="endpoints" ? XABBA : JABBA
    k,iters = name=="endpoints" ? (64,10) : (16,5)
    for init in (:agg,:sampled,:kmeans)
        cfg = alg(;tol=.001,alpha=.1,init,k,max_iter=iters,r=.2,
                  random_state=name=="endpoints" ? 42 : 2022)
        training(io,name,cfg,train,x,"CPU",nothing)
        for (device,activate) in devices
            training(io,name,cfg,train,x,device,activate())
        end
        println(name," ",init)
        flush(stdout)
    end
end


function stream_workers(io,name,cfg,train,x,jobs,root)
    m = fit(cfg,train)
    ws = CodecWorkspace(m)
    series = repeat(vec(permutedims(x)),4)
    b = first(transform(m,series;exact_lengths=true))
    ref = inverse_transform(b,m)
    meta = (name,1,length(series),sum(length,b),size(centers(m),1))
    for step in (4096,65536,262144)
        baseline = UInt8[]
        for j in jobs
            function encode()
                buf = IOBuffer()
                source = Iterators.partition(series,16384)
                compress_stream(buf,ws,source;continuous=true,block_size=step,n_jobs=j)
                return take!(buf)
            end
            data = encode()
            if j==1
                baseline = data
                path = joinpath(root,string(name,"_",step,".abs"))
                write(path,data)
                out = Float64[]
                decompress_stream(v->append!(out,v),path)
                @assert out==ref && filesize(path)==length(data)
                emit(()->decompress_stream(identity,IOBuffer(data)),io,meta,"CPU","read";route=step)
            end
            @assert data==baseline
            emit(encode,io,meta,"CPU","write$j";route=step,bytes=length(data),
                 ratio=sizeof(series)/length(data),rmse=sqrt(mean(abs2,series.-ref)),maxdiff=0)
        end
    end
end

function adaptive(io,name,train,x,devices)
    for (route,cfg) in (("pca",JABBA(tol=.001,alpha=.1,sorting="pca")),
                        ("lloyd",JABBA(tol=.001,init=:kmeans,k=16,max_iter=40)),
                        ("sampled",JABBA(tol=.001,init=:sampled,k=16,max_iter=40,r=.2)),
                        ("short",JABBA(tol=.001,init=:kmeans,k=16,max_iter=5)))
        training(io,name,cfg,train,x,"CPU",nothing;route)
        for (device,activate) in devices
            training(io,name,cfg,train,x,device,activate();route)
        end
        println(name," ",route)
        flush(stdout)
    end
    m = fit(JABBA(tol=.001,alpha=.1),train)
    for (device,activate) in devices
        backend = activate()
        for values in (x,zeros(size(x)))
            ref = first(transform(m,values;exact_lengths=true))
            expected = inverse_transform(ref,m)
            meta = (values===x ? name : name*"_flat",size(x)...,sum(length,ref),size(centers(m),1))
            if ARGS[3]=="native"
                println(join(("codes",meta[1],device,size(values)...,maximum(length,ref)),','))
            end
            for policy in (ARGS[3]=="native" ? (:cpu,:gpu,:auto) : (:auto,))
                ws = CodecWorkspace(backend,m;execution=policy)
                reusable(io,meta,device,ws,values,ref,expected,JOBS,string(policy))
            end
        end
    end
end

function greedy(io,x)
    series = repeat(vec(permutedims(x)),4)
    for (name,values) in (("waves",series),("steps",round.(series)),
                          ("line",collect(1.:length(series))))
        reference = compress(values;tol=.001)
        rmse = sqrt(mean(abs2,ABBAj.Reconstruction.inverse_compress(reference,first(values)).-values))
        meta = (name,1,length(values),size(reference,1),"")
        for jobs in unique([1,2,JOBS])
            run() = compress(values;tol=.001,n_jobs=jobs)
            @assert run()==reference
            emit(run,io,meta,"CPU","greedy";route=jobs,rmse,maxdiff=0)
        end
    end
end
