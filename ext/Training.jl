# The training pass uses the same greedy segmentation as device inference.
@kernel function row_counts!(counts,@Const(codes))
    i = @index(Global,Linear)
    @inbounds counts[i] = codes[i,end]
end

@kernel function gather_features!(p,@Const(x),@Const(codes),@Const(offsets),endpoint)
    q = @index(Global,Linear)
    @inbounds begin
        rows = size(x,1)
        i,j = (q-1)%rows+1,(q-1)÷rows+1
        if j <= codes[i,end]
            code = codes[i,j]
            a,w = unpack_id(code),Int(code>>32)
            t = offsets[i]+j
            p[t,1] = Float64(w)
            p[t,2] = endpoint ? x[i,a+w] : x[i,a+w]-x[i,a]
        end
    end
end

function training_features(backend,cfg,x)
    rows,width = size(x)
    rows > 0 && 2 <= width <= typemax(Int32) && all(isfinite,x) ||
        throw(ArgumentError("training requires finite rows of at least two samples"))
    KA.supports_float64(backend) || throw(ArgumentError("device must support Float64"))
    samples = upload(backend,x)
    codes = allocate(backend,Int64,size(x))
    starts = allocate(backend,Float64,(rows,))
    offsets = allocate(backend,Int,(rows,))
    greedy!(backend,samples,codes,starts,cfg)
    row_counts!(backend,128)(offsets,codes;ndrange=rows)
    synchronize(backend)
    counts = Array(offsets)
    all(>(0),counts) || throw(ArgumentError("device segmentation overflow"))
    copyto!(offsets,cumsum(counts).-counts)
    p = allocate(backend,Float64,(sum(counts),2))
    gather_features!(backend,128)(p,samples,codes,offsets,cfg isa ABBAj.JointConfig{:endpoint};
                                  ndrange=length(x)-rows)
    synchronize(backend)
    return p,counts
end

# Combine strided Welford statistics to scale distances without allocating
# a second feature matrix. Constant columns use a unit standard deviation.
@kernel function moments!(stats,@Const(p))
    q = @index(Global,Linear)
    @inbounds begin
        lanes = size(stats,1)
        i,col = (q-1)%lanes+1,(q-1)÷lanes+1
        mean,m2,n = 0.0,0.0,0
        for j in i:lanes:size(p,1)
            n += 1
            delta = p[j,col]-mean
            mean += delta/n
            m2 += delta*(p[j,col]-mean)
        end
        stats[i,1,col] = n
        stats[i,2,col] = mean
        stats[i,3,col] = m2
    end
end

@kernel function scales!(scale,@Const(stats),weight)
    col = @index(Global,Linear)
    @inbounds begin
        n,mean,m2 = 0.0,0.0,0.0
        for i in axes(stats,1)
            k = stats[i,1,col]
            delta = stats[i,2,col]-mean
            m2 += stats[i,3,col]+delta*delta*n*(k/(n+k))
            mean += delta*(k/(n+k))
            n += k
        end
        scale[col] = (col==1 ? weight : 1.0)/(m2==0.0 ? 1.0 : sqrt(m2/n))
    end
end

@kernel function seed_centers!(centers,@Const(p),@Const(ids))
    i = @index(Global,Linear)
    @inbounds begin
        centers[i,1] = p[ids[i],1]
        centers[i,2] = p[ids[i],2]
    end
end

@kernel function assign_clusters!(labels,@Const(p),@Const(centers),@Const(scale))
    i = @index(Global,Linear)
    @inbounds begin
        best,id = Inf,1
        for j in axes(centers,1)
            d = abs2((p[i,1]-centers[j,1])*scale[1])+abs2((p[i,2]-centers[j,2])*scale[2])
            if d < best
                best,id = d,j
            end
        end
        labels[i] = id
    end
end

# Each lane owns its sums. The merge order is independent of scheduling and
# does not require double precision atomics.
@kernel function cluster_sums!(sums,@Const(p),@Const(labels))
    i = @index(Global,Linear)
    @inbounds begin
        for j in axes(sums,3)
            sums[i,1,j] = 0.0
            sums[i,2,j] = 0.0
            sums[i,3,j] = 0.0
        end
        for t in i:size(sums,1):length(labels)
            j = labels[t]
            sums[i,1,j] += p[t,1]
            sums[i,2,j] += p[t,2]
            sums[i,3,j] += 1
        end
    end
end

@kernel function update_centers!(centers,@Const(sums))
    j = @index(Global,Linear)
    @inbounds begin
        a,b,n = 0.0,0.0,0.0
        for i in axes(sums,1)
            a += sums[i,1,j]
            b += sums[i,2,j]
            n += sums[i,3,j]
        end
        if n>0
            centers[j,1] = a/n
            centers[j,2] = b/n
        end
        centers[j,3] = n
    end
end

# Floyd sampling uses O(k) host storage and only transfers the chosen indices.
function seed_indices(cfg,n,k)
    rng = ABBAj.Xoshiro(cfg.random_state)
    ids = Int[]
    used = Set{Int}()
    for i in n-k+1:n
        v = rand(rng,1:i)
        id = v in used ? i : v
        push!(used,id)
        push!(ids,id)
    end
    return ids
end

function lloyd(backend,cfg,p,want_batch)
    n = size(p,1)
    k = min(cfg.k,n)
    lanes = min(n,clamp(cld(n,128),128,1024),max(1,262144÷k))
    groups = min(n,128)
    stats = allocate(backend,Float64,(groups,3,2))
    scale = allocate(backend,Float64,(2,))
    centers = allocate(backend,Float64,(k,3))
    sums = allocate(backend,Float64,(lanes,3,k))
    labels = allocate(backend,Int,(n,))
    seeds = upload(backend,seed_indices(cfg,n,k))
    moments!(backend,128)(stats,p;ndrange=2groups)
    scales!(backend,2)(scale,stats,cfg.scl;ndrange=2)
    seed_centers!(backend,128)(centers,p,seeds;ndrange=k)
    for _ in 1:cfg.max_iter
        assign_clusters!(backend,128)(labels,p,centers,scale;ndrange=n)
        cluster_sums!(backend,128)(sums,p,labels;ndrange=lanes)
        update_centers!(backend,64)(centers,sums;ndrange=k)
    end
    synchronize(backend)
    result = Array(centers)
    all(isfinite,result) && all(isfinite,Array(scale)) || throw(ArgumentError("training overflow"))
    used = result[:,3].>0
    chars = ABBAj.Digitization.alphabet(count(used),cfg.alphabet)
    book = Model(result[used,1:2],Dict(c=>i for (i,c) in enumerate(chars)))
    params = cfg isa ABBAj.JointConfig{:joint} ? book :
        ABBAj.pack_book(book,cfg.bits_for_len,cfg.bits_for_inc)
    symbols = want_batch ? chars[cumsum(used)[Array(labels)]] : nothing
    return symbols,Fitted(cfg,params,nothing)
end

function device_fit(backend,cfg,x,want_batch,jobs,exact)
    p,counts = training_features(backend,cfg,x)
    host = cfg.init == :kmeans ? nothing : Array(p)
    symbols,m = isnothing(host) ? lloyd(backend,cfg,p,want_batch) :
        ABBAj.train(cfg,host,length(x),jobs,nothing)
    want_batch || return m
    pieces = exact && isnothing(host) ? Array(p) : host
    rows = Vector{Vector{Char}}(undef,length(counts))
    b = ABBAj.assemble_batch(rows,symbols,pieces,counts,x[:,1],size(x),cfg.last_dim,exact)
    return b,m
end

function ABBAj.fit(backend::Backend,cfg::ABBAj.JointConfig,x::Matrix{Float64};n_jobs=1)
    return device_fit(backend,cfg,x,false,ABBAj.workers(n_jobs),false)
end

function ABBAj.fit_transform(backend::Backend,cfg::ABBAj.JointConfig,x::Matrix{Float64};
                             n_jobs=1,exact_lengths::Bool=false)
    return device_fit(backend,cfg,x,true,ABBAj.workers(n_jobs),exact_lengths)
end
