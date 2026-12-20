# The training pass uses the same greedy segmentation as device inference.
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
    counts = Vector{Int}(undef,rows)
    synchronize(backend)
    copyto!(counts,1,codes,length(x)-rows+1,rows)
    all(>(0),counts) || throw(ArgumentError("device segmentation overflow"))
    copyto!(offsets,cumsum(counts).-counts)
    p = allocate(backend,Float64,(sum(counts),2))
    gather_features!(backend,128)(p,samples,codes,offsets,cfg isa ABBAj.JointConfig{:endpoint};
                                  ndrange=maximum(counts)*rows)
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
        if length(scale)>2
            scale[col+2] = mean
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

@inline function closest(p,i,centers,scale,offset)
    best,id = Inf,1
    @inbounds for j in axes(centers,1)
        d = abs2((p[i,1]-centers[j,offset+1])*scale[1])+
            abs2((p[i,2]-centers[j,offset+2])*scale[2])
        if d < best
            best,id = d,j
        end
    end
    return id
end

@kernel function assign_clusters!(labels,@Const(p),@Const(centers),@Const(scale),offset)
    i = @index(Global,Linear)
    @inbounds labels[i] = closest(p,i,centers,scale,offset)
end

# Each lane owns its sums. The merge order is independent of scheduling and
# does not require double precision atomics.
@kernel function cluster_sums!(sums,@Const(p),labels,@Const(centers),@Const(scale),::Val{F}) where F
    i = @index(Global,Linear)
    @inbounds begin
        for j in axes(sums,3)
            sums[i,1,j] = 0.0
            sums[i,2,j] = 0.0
            sums[i,3,j] = 0.0
        end
        for t in i:size(sums,1):size(p,1)
            if F
                labels[t] = closest(p,t,centers,scale,0)
            end
            j = labels[t]
            sums[i,1,j] += p[t,1]
            sums[i,2,j] += p[t,2]
            sums[i,3,j] += 1
        end
    end
end

@kernel function update_centers!(centers,@Const(sums),shift,@Const(metric),check,offset)
    j = @index(Global,Linear)
    @inbounds begin
        a,b,n = 0.0,0.0,0.0
        for i in axes(sums,1)
            a += sums[i,1,j]
            b += sums[i,2,j]
            n += sums[i,3,j]
        end
        if check
            shift[j] = n==0 ? 0.0 : abs2((a/n-centers[j,1])*metric[1])+
                                     abs2((b/n-centers[j,2])*metric[2])
        end
        # Keep the assignment centers as well as the updated coordinates.
        # This lets fit_transform replay a winning pass without storing n labels per pass.
        if offset>0
            centers[j,offset+4] = centers[j,1]
            centers[j,offset+5] = centers[j,2]
        end
        if n>0
            centers[j,1] = a/n
            centers[j,2] = b/n
        end
        centers[j,3] = n
        if offset>0
            centers[j,offset+1] = centers[j,1]
            centers[j,offset+2] = centers[j,2]
            centers[j,offset+3] = n
        end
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

# Cycle walking a permutation of the next power of two gives distinct
# sample indices with no n-element permutation or host index transfer.
@inline function sample_index(i,n,mask,a,b,shift)
    t = i-1
    while true
        t = (a*t+b) & mask
        t = xor(t,t>>shift)
        t = (t*0x5bd1e995) & mask
        t = xor(t,t>>shift)
        t < n && return Int(t)+1
    end
end

@kernel function sample_features!(sample,@Const(p),mask,a,b,shift)
    i = @index(Global,Linear)
    j = sample_index(i,size(p,1),mask,a,b,shift)
    @inbounds begin
        sample[i,1] = p[j,1]
        sample[i,2] = p[j,2]
    end
end

function subsample(backend,p,m,rng)
    n = size(p,1)
    m == n && return p
    sample = allocate(backend,Float64,(m,2))
    mask = nextpow(2,n)-1
    a,b = rand(rng,1:2:mask),rand(rng,0:mask)
    shift = max(1,ndigits(mask,base=2)÷2)
    sample_features!(backend,128)(sample,p,mask,a,b,shift;ndrange=m)
    return sample
end

# One workgroup performs D² sampling. Each lane owns a strided subset of
# distances. Select a lane by its total weight, then a point within the lane.
@kernel function plusplus!(centers,dist,@Const(p),@Const(scale),@Const(draws),first)
    lane = @index(Local,Linear)
    weights = @localmem Float64 (128,)
    pick = @localmem Int (1,)
    residual = @localmem Float64 (1,)
    anchor = @localmem Float64 (2,)
    if lane==1
        anchor[1] = p[first,1]
        anchor[2] = p[first,2]
    end
    for j in 1:size(centers,1)
        @synchronize
        x,y = anchor[1],anchor[2]
        if lane==1
            centers[j,1] = x
            centers[j,2] = y
        end
        total = 0.0
        @inbounds for i in lane:128:length(dist)
            d = abs2((p[i,1]-x)*scale[1])+abs2((p[i,2]-y)*scale[2])
            v = j==1 ? d : min(d,dist[i])
            dist[i] = v
            total += v
        end
        weights[lane] = total
        @synchronize
        if lane==1
            mass = 0.0
            for i in 1:128
                mass += weights[i]
            end
            mark = draws[j]*mass
            pick[1] = 0
            for i in 1:128
                if mark < weights[i]
                    pick[1] = i
                    residual[1] = mark
                    break
                end
                mark -= weights[i]
            end
        end
        @synchronize
        if lane==pick[1]
            mark = residual[1]
            for i in lane:128:length(dist)
                if mark < dist[i]
                    anchor[1] = p[i,1]
                    anchor[2] = p[i,2]
                    break
                end
                mark -= dist[i]
            end
        end
    end
end

function initialize!(backend,centers,p,scale,cfg,seeding,rng)
    n,k = size(p,1),size(centers,1)
    if seeding===:random
        seeds = upload(backend,seed_indices(cfg,n,k))
        seed_centers!(backend,128)(centers,p,seeds;ndrange=k)
    else
        m = min(n,max(2048,16k))
        pool = subsample(backend,p,m,rng)
        dist = allocate(backend,Float64,(m,))
        draws = upload(backend,rand(rng,k))
        plusplus!(backend,128)(centers,dist,pool,scale,draws,rand(rng,1:m);ndrange=128)
    end
end


function training_scale(backend,p,weight,pca=false)
    groups = min(size(p,1),128)
    stats = allocate(backend,Float64,(groups,3,2))
    scale = allocate(backend,Float64,(pca ? 6 : 2,))
    moments!(backend,128)(stats,p;ndrange=2groups)
    scales!(backend,2)(scale,stats,weight;ndrange=2)
    return scale
end

function finish_model(cfg,coords,labels,alpha)
    all(isfinite,coords) || throw(ArgumentError("training overflow"))
    chars = ABBAj.Digitization.alphabet(size(coords,1),cfg.alphabet)
    book = Model(coords,Dict(c=>i for (i,c) in enumerate(chars)))
    params = cfg isa ABBAj.JointConfig{:joint} ? book :
        ABBAj.pack_book(book,cfg.bits_for_len,cfg.bits_for_inc)
    return isnothing(labels) ? nothing : chars[labels],Fitted(cfg,params,alpha)
end

# Score increment codebooks against the original samples with exact durations.
# Segment each validation row once. The host already owns the training signal.
function reconstruction_scores(cfg,x,books)
    # Use one concrete lookup type for the whole pass, even when a candidate
    # loses an empty cluster and crosses the indexing threshold.
    indices = size(first(books),1)>=32 ? ABBAj.CenterIndex.(books) : books
    return reconstruction_scores(cfg,x,books,indices)
end

function reconstruction_scores(cfg,x,books,indices)
    n,width = size(x)
    width = min(width,16384)
    rows = min(n,16384÷width)
    limit = cfg.max_len == -1 ? width : min(width,cfg.max_len)
    levels = zeros(length(books))
    scores = zeros(length(books),rows)
    for j in 1:rows
        row = view(x,1+fld((2j-1)*n,2rows),1:width)
        fill!(levels,row[1])
        a = 1
        while a<width
            w,inc,_ = ABBAj.Compress.next_segment(row,a,width,cfg.tol,limit)
            for t in eachindex(books)
                id = ABBAj.nearest_id(Float64(w),inc,indices[t])
                delta = books[t][id,2]
                v = levels[t]
                step = delta/w
                loss = 0.0
                @inbounds for l in 1:w-1
                    loss += abs2(v+step*l-row[a+l])
                end
                levels[t] = v+delta
                scores[t,j] += loss+abs2(levels[t]-row[a+w])
            end
            a += w
        end
    end
    return scores
end

# Prefer the five-update reference when the reduction in squared error is
# smaller than one standard error of the paired per-row differences.
function select_checkpoint(scores,reference)
    rows = size(scores,2)
    best = argmin(vec(sum(scores;dims=2)))
    (rows==1 || best==reference) && return best
    gain = 0.0
    scatter = 0.0
    for j in 1:rows
        diff = scores[reference,j]-scores[best,j]
        delta = diff-gain
        gain += delta/j
        scatter += delta*(diff-gain)
    end
    return gain^2*rows*(rows-1)>=scatter ? best : reference
end

function lloyd(backend,cfg,p,want_batch,seeding,refine,tolerance,stats,validation)
    n = size(p,1)
    k = min(cfg.k,n)
    m = cfg.init===:sampled ? max(k,floor(Int,n*cfg.r)) : n
    rng = ABBAj.Xoshiro(cfg.random_state)
    sample = subsample(backend,p,m,rng)
    scale = training_scale(backend,p,cfg.scl)
    lanes = min(n,clamp(cld(n,128),128,1024),max(1,262144÷k))
    checkpoints = isnothing(validation) ? () : refine==8 ? (2,5) : (2,5,8)
    centers = allocate(backend,Float64,(k,3+5length(checkpoints)))
    sums = allocate(backend,Float64,(lanes,3,k))
    labels = allocate(backend,k<=typemax(Int32) ? Int32 : Int,(n,))
    shift = allocate(backend,Float64,(k,))
    host = Vector{Float64}(undef,k)
    initialize!(backend,centers,sample,scale,cfg,seeding,rng)
    function step(points,metric,check,offset)
        fuse = size(points,1)<=8lanes
        if !fuse
            assign_clusters!(backend,128)(labels,points,centers,metric,0;ndrange=size(points,1))
        end
        cluster_sums!(backend,128)(sums,points,labels,centers,metric,Val(fuse);ndrange=lanes)
        update_centers!(backend,64)(centers,sums,shift,metric,check,offset;ndrange=k)
    end
    # Amortize synchronization over four Lloyd updates. The scaled and
    # physical stages use separate stopping tests in their own coordinates.
    function iterate_centers(points,metric,limit,save)
        for i in 1:limit
            check = !isnothing(tolerance) && i%4==0 && i<limit
            slot = save && i<limit ? findfirst(==(i),checkpoints) : nothing
            step(points,metric,check,isnothing(slot) ? 0 : 3+5*(slot-1))
            if check
                synchronize(backend)
                copyto!(host,shift)
                maximum(host)<=tolerance^2 && return i
            end
        end
        return limit
    end
    iterations = iterate_centers(sample,scale,cfg.max_iter,false)
    m<n && step(p,scale,false,0)
    physical = refine==0 ? scale : upload(backend,[1.0,1.0])
    updates = iterate_centers(p,physical,refine,true)
    synchronize(backend)
    # Only initialized checkpoints cross the device boundary.
    columns = 3+5count(<(updates),checkpoints)
    saved = Matrix{Float64}(undef,k,columns)
    copyto!(saved,1,centers,1,length(saved))
    all(isfinite,Array(scale)) || throw(ArgumentError("training overflow"))
    selected = updates
    offset = 0
    if !isnothing(validation)
        steps = [i for i in checkpoints if i<updates]
        push!(steps,updates)
        books = Vector{Matrix{Float64}}(undef,length(steps))
        for t in eachindex(steps)
            col = t==length(steps) ? 0 : 3+5*(t-1)
            c = saved[saved[:,col+3].>0,col+1:col+2]
            if cfg isa ABBAj.JointConfig{:joint}
                books[t] = c
            else
                _,model = finish_model(cfg,c,nothing,nothing)
                books[t] = ABBAj.unpack(model.parameters).centers
            end
        end
        scores = reconstruction_scores(cfg,validation,books)
        best = select_checkpoint(scores,findfirst(==(min(5,updates)),steps))
        selected = steps[best]
        if selected!=updates
            offset = 3+5*(best-1)
            if want_batch
                assign_clusters!(backend,128)(labels,p,centers,physical,offset+3;ndrange=n)
                synchronize(backend)
            end
        end
    end
    if !isnothing(stats)
        stats[] = (;iterations,updates,selected,sampled=m,segments=n)
    end
    result = view(saved,:,offset+1:offset+3)
    all(isfinite,result) || throw(ArgumentError("training overflow"))
    used = result[:,3].>0
    ids = want_batch ? Array(labels) : nothing
    if want_batch
        rank = cumsum(used)
        map!(i->rank[i],ids,ids)
    end
    return finish_model(cfg,result[used,1:2],ids,nothing)
end

include("Aggregation.jl")

# Segment widths are bounded by the Int32 input-column limit. Avoid copying
# both Float64 features back for a batch that only needs exact durations.
@kernel function copy_widths!(widths,@Const(p))
    i = @index(Global,Linear)
    @inbounds widths[i] = unsafe_trunc(Int32,p[i,1])
end

function host_widths(backend,p)
    n = size(p,1)
    widths = allocate(backend,Int32,(n,))
    copy_widths!(backend,128)(widths,p;ndrange=n)
    synchronize(backend)
    return Array(widths)
end

function device_fit(backend,cfg,x,want_batch,n_jobs,exact,seeding,refine,convergence_tol,stats)
    ABBAj.workers(n_jobs)
    seeding in (:kmeanspp,:random) || throw(ArgumentError("unknown seeding method"))
    validation = nothing
    if refine===:auto
        if cfg isa ABBAj.JointConfig{:endpoint}
            refine = 5
        elseif size(x,2)>=1024
            validation = x
            refine = cfg.init===:sampled ? 16 : 8
        else
            refine = 2
        end
    end
    tolerance = isnothing(convergence_tol) ? nothing :
        ABBAj.Compress.nonnegative(convergence_tol,"convergence_tol")
    isnothing(stats) || stats isa Ref || throw(ArgumentError("stats must be a Ref"))
    !isnothing(stats) && cfg.init===:agg && throw(ArgumentError("stats requires K-means"))
    refine isa Int && refine>=0 || throw(ArgumentError("refine must be a nonnegative Int"))
    p,counts = training_features(backend,cfg,x)
    symbols,m = if cfg.init!==:agg
        lloyd(backend,cfg,p,want_batch,seeding,refine,tolerance,stats,validation)
    else
        device_aggregate(backend,cfg,p,length(x),want_batch)
    end
    want_batch || return m
    pieces = exact ? host_widths(backend,p) : nothing
    rows = Vector{Vector{Char}}(undef,length(counts))
    b = ABBAj.assemble_batch(rows,symbols,pieces,counts,x[:,1],size(x),cfg.last_dim,exact)
    return b,m
end

function ABBAj.fit(backend::Backend,cfg::ABBAj.JointConfig,x::Matrix{Float64};
                   n_jobs=1,seeding=:kmeanspp,refine=:auto,convergence_tol=1e-6,stats=nothing)
    return device_fit(backend,cfg,x,false,n_jobs,false,seeding,refine,convergence_tol,stats)
end

function ABBAj.fit_transform(backend::Backend,cfg::ABBAj.JointConfig,x::Matrix{Float64};
                             n_jobs=1,exact_lengths::Bool=false,seeding=:kmeanspp,refine=:auto,
                             convergence_tol=1e-6,stats=nothing)
    return device_fit(backend,cfg,x,true,n_jobs,exact_lengths,seeding,refine,convergence_tol,stats)
end
