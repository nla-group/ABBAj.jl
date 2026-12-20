# Two input coordinates suffice for PCA. Use centered, scaled products to
# avoid cancellation in the covariance of series with large offsets.
@kernel function covariance_parts!(parts,@Const(p),@Const(scale))
    lane = @index(Global,Linear)
    @inbounds begin
        xx,xy,yy = 0.0,0.0,0.0
        for i in lane:size(parts,1):size(p,1)
            x = (p[i,1]-scale[3])*scale[1]
            y = (p[i,2]-scale[4])*scale[2]
            xx += x*x
            xy += x*y
            yy += y*y
        end
        parts[lane,1],parts[lane,2],parts[lane,3] = xx,xy,yy
    end
end

@kernel function principal_axis!(scale,@Const(parts),@Const(p))
    @inbounds begin
        xx,xy,yy = 0.0,0.0,0.0
        for i in axes(parts,1)
            xx += parts[i,1]
            xy += parts[i,2]
            yy += parts[i,3]
        end
        # Choose the larger diagonal to avoid a subtractive cancellation
        # in the eigenvector. A repeated eigenvalue uses the first axis.
        delta = (xx-yy)*0.5
        a = abs(delta)+sqrt(delta*delta+xy*xy)
        u,v = delta>=0 ? (a,xy) : (xy,a)
        norm = sqrt(u*u+v*v)
        if norm==0
            u,v = 1.0,0.0
        else
            u,v = u/norm,v/norm
        end
        first = (p[1,1]-scale[3])*scale[1]*u+(p[1,2]-scale[4])*scale[2]*v
        scale[5],scale[6] = first>0 ? (-u,-v) : (u,v)
    end
end

@kernel function project_features!(keys,order,owner,@Const(p),@Const(scale))
    i = @index(Global,Linear)
    @inbounds begin
        keys[i] = (p[i,1]-scale[3])*scale[1]*scale[5]+(p[i,2]-scale[4])*scale[2]*scale[6]
        order[i] = i
        owner[i] = 0
    end
end

# Sort the scaled features on the device. Equal scores retain input order.
@kernel function score_features!(keys,order,owner,@Const(p),sx,sy,lex,l1)
    i = @index(Global,Linear)
    @inbounds begin
        x,y = p[i,1]*sx,p[i,2]*sy
        keys[i] = lex ? y : l1 ? abs(x)+abs(y) : sqrt(abs2(x)+abs2(y))
        order[i] = i
        owner[i] = 0
    end
end

@inline function precedes(i,j,keys,p,bywidth,bysign)
    @inbounds begin
        if bywidth && p[i,1]!=p[j,1]
            return p[i,1]<p[j,1]
        end
        if bysign && (p[i,2]<0)!=(p[j,2]<0)
            return p[i,2]<0
        end
        return keys[i]==keys[j] ? i<j : keys[i]<keys[j]
    end
end

# Rank each member of two adjacent sorted runs in the opposite run. Unique
# (score, index) pairs make all write positions disjoint, even at ties.
@kernel function merge_order!(out,@Const(ids),@Const(keys),@Const(p),bywidth,bysign,span)
    i = @index(Global,Linear)
    run = (i-1)÷span
    start = (run ⊻ 1)*span
    lo,hi = start,min(start+span,length(ids))
    @inbounds begin
        id = ids[i]
        while lo < hi
            mid = (lo+hi)>>>1
            if precedes(ids[mid+1],id,keys,p,bywidth,bysign)
                lo = mid+1
            else
                hi = mid
            end
        end
        out[i-(run&1)*span+(lo-start)] = id
    end
end

# Widths farther apart than the radius are independent. Within each
# width, order by sign and increasing magnitude for the norm traversal.
# Only the first seed can cover members on the opposite side of zero.
@inline function same_run(p,i,j,lex)
    @inbounds return p[i,1]==p[j,1] && (lex || (p[i,2]<0)==(p[j,2]<0))
end

@inline function run_start(ids,p,i,lex)
    @inbounds id = ids[i]
    lo,hi = 1,i
    while lo<hi
        mid = (lo+hi)>>>1
        if same_run(p,id,@inbounds(ids[mid]),lex)
            hi = mid
        else
            lo = mid+1
        end
    end
    return lo
end

# First point outside the seed radius, or zero if the whole run is covered.
@inline function uncovered(ids,p,i,root,sy,r2,lex)
    @inbounds begin
        n = length(ids)
        id = ids[i]
        value = p[root,2]*sy
        lo,hi = i+1,n+1
        while lo<hi
            mid = (lo+hi)>>>1
            candidate = ids[mid]
            if same_run(p,id,candidate,lex) && abs2(p[candidate,2]*sy-value)<=r2
                lo = mid+1
            else
                hi = mid
            end
        end
        return lo<=n && same_run(p,id,ids[lo],lex) ? lo : 0
    end
end

@kernel function successors!(links,@Const(ids),@Const(p),sy,r2,lex)
    i = @index(Global,Linear)
    @inbounds links[i] = uncovered(ids,p,i,ids[i],sy,r2,lex)
end

@inline function opposite(ids,p,i)
    @inbounds begin
        root = ids[i]
        if p[root,2]<0
            lo,hi = i+1,length(ids)+1
            while lo<hi
                mid = (lo+hi)>>>1
                if same_run(p,root,ids[mid],false)
                    lo = mid+1
                else
                    hi = mid
                end
            end
            return lo<=length(ids) && p[ids[lo],1]==p[root,1] ? ids[lo] : 0
        end
        return i>1 && p[ids[i-1],1]==p[root,1] ? ids[run_start(ids,p,i-1,false)] : 0
    end
end

# Each run owns a disjoint slice of the seed list. A negative first ID
# represents a prefix covered by the earlier seed on the other side.
@kernel function seed_runs!(starts,links,@Const(ids),@Const(p),@Const(keys),sy,r2,lex)
    i = @index(Global,Linear)
    @inbounds begin
        root = ids[i]
        if i==1 || !same_run(p,root,ids[i-1],lex)
            peer = lex ? 0 : opposite(ids,p,i)
            j,count = i,0
            if peer>0 && precedes(peer,root,keys,p,false,false) &&
                    abs2(p[root,2]*sy-p[peer,2]*sy)<=r2
                starts[i] = -peer
                count = 1
                j = uncovered(ids,p,i,peer,sy,r2,lex)
            end
            while j!=0
                starts[i+count] = j
                count += 1
                j = links[j]
            end
            links[i] = count
        end
    end
end

@kernel function assign_runs!(owner,@Const(starts),@Const(links),@Const(ids),@Const(p),lex)
    i = @index(Global,Linear)
    @inbounds begin
        lo = run_start(ids,p,i,lex)
        hi = lo+links[lo]
        while lo+1<hi
            mid = (lo+hi)>>>1
            if starts[mid]<=i
                lo = mid
            else
                hi = mid
            end
        end
        v = starts[lo]
        owner[ids[i]] = v<0 ? -v : ids[v]
    end
end

# Interacting widths and the reference 1-norm stopping rule need the
# global greedy order. Only the seed that claims a point can change its ID.
@kernel function ordered_groups!(owner,widths,@Const(ids),@Const(keys),@Const(p),sx,sy,r,lex)
    @inbounds for i in eachindex(ids)
        root = ids[i]
        owner[root]==0 || continue
        owner[root] = root
        width,count = p[root,1],1
        x,y = width*sx,p[root,2]*sy
        for j in i+1:length(ids)
            id = ids[j]
            owner[id]==0 || continue
            dx = p[id,1]*sx-x
            if abs2(dx)+abs2(p[id,2]*sy-y)<=r*r
                owner[id] = root
                width += p[id,1]
                count += 1
            elseif (lex ? dx : keys[id]-keys[root])>r
                break
            end
        end
        if sx==0
            widths[root] = width/count
        end
    end
end

# Transfer compact representatives in input order. Row starts for each
# chunk are small enough to scan on the host alongside the segment counts.
@kernel function count_seeds!(counts,@Const(owner))
    q = @index(Global,Linear)
    n = 0
    @inbounds for i in (q-1)*128+1:min(q*128,length(owner))
        n += owner[i]==i
    end
    @inbounds counts[q] = n
end

@kernel function pack_seeds!(out,@Const(owner),@Const(p),@Const(keys),@Const(widths),
                             @Const(offsets),average)
    q = @index(Global,Linear)
    @inbounds begin
        j = offsets[q]
        for i in (q-1)*128+1:min(q*128,length(owner))
            if owner[i]==i
                j += 1
                out[j,1] = average ? widths[i] : p[i,1]
                out[j,2] = p[i,2]
                out[j,3] = keys[i]
                out[j,4] = i
            end
        end
    end
end

function device_aggregate(backend,cfg,p,samples,want_batch)
    n = size(p,1)
    alpha = isnothing(cfg.alpha) ? (30*(samples-n)*cfg.tol^2/(cfg.eta^4*samples))^0.25 : cfg.alpha
    pca = cfg.sorting=="pca"
    scale = training_scale(backend,p,cfg.scl,pca)
    if pca
        lanes = min(n,512)
        parts = allocate(backend,Float64,(lanes,3))
        covariance_parts!(backend,128)(parts,p,scale;ndrange=lanes)
        principal_axis!(backend,1)(scale,parts,p;ndrange=1)
    end
    synchronize(backend)
    constants = Array(scale)
    sx,sy = constants
    all(isfinite,constants) && isfinite(alpha) || throw(ArgumentError("training overflow"))
    lex,l1 = cfg.sorting=="lexi",cfg.sorting=="1-norm"
    # Leave a margin for rounding at the largest supported Int32 width.
    # Within one width a non-horizontal projection is monotone in value.
    separate = !l1 && (!pca || abs(constants[6])>sqrt(eps())) &&
               sx>max(sqrt(floatmin(Float64)),alpha*(1+1e-6))
    monotone = lex || pca
    keys = allocate(backend,Float64,(n,))
    order = allocate(backend,Int,(n,))
    scratch = similar(order)
    owner = similar(order)
    widths = allocate(backend,Float64,(sx==0 ? n : 1,))
    if pca
        project_features!(backend,128)(keys,order,owner,p,scale;ndrange=n)
    else
        score_features!(backend,128)(keys,order,owner,p,sx,sy,lex,l1;ndrange=n)
    end
    span = 1
    while span<n
        merge_order!(backend,128)(scratch,order,keys,p,separate || (lex && sx>0),
                                  separate && !monotone,span;ndrange=n)
        order,scratch = scratch,order
        span *= 2
    end
    if separate
        starts = similar(order)
        successors!(backend,128)(scratch,order,p,sy,alpha^2,monotone;ndrange=n)
        seed_runs!(backend,128)(starts,scratch,order,p,keys,sy,alpha^2,monotone;ndrange=n)
        assign_runs!(backend,128)(owner,starts,scratch,order,p,monotone;ndrange=n)
    else
        ordered_groups!(backend,1)(owner,widths,order,keys,p,sx,sy,alpha,lex;ndrange=1)
    end
    chunks = cld(n,128)
    offsets = allocate(backend,Int,(chunks,))
    count_seeds!(backend,128)(offsets,owner;ndrange=chunks)
    synchronize(backend)
    counts = Array(offsets)
    copyto!(offsets,cumsum(counts).-counts)
    buffer = allocate(backend,Float64,(sum(counts),4))
    pack_seeds!(backend,128)(buffer,owner,p,keys,widths,offsets,sx==0;ndrange=chunks)
    synchronize(backend)
    seeds = Array(buffer)
    # Restore global alphabet order after grouping independent widths.
    perm = sortperm(axes(seeds,1);by=i->(lex ? seeds[i,1]*sx : 0.0,seeds[i,3],i))
    labels = nothing
    if want_batch
        rank = Vector{Int}(undef,n)
        for (id,j) in enumerate(perm)
            rank[Int(seeds[j,4])] = id
        end
        labels = Array(owner)
        map!(i->rank[i],labels,labels)
    end
    return finish_model(cfg,seeds[perm,1:2],labels,alpha)
end
