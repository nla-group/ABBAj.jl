# Distinct lengths often lie farther apart than the radius. In that case
# buckets cannot interact. Sort indices in disjoint spans of one shared vector.
function independent_groups(z,radius,mode,jobs)
    mode in ("norm","2-norm","lexi") || return nothing
    n = size(z,1)
    bylength = Dict{Float64,Int}()
    counts = Int[]
    owner = Vector{Int}(undef,n)
    for i in 1:n
        width = z[i,1]
        id = get(bylength,width,0)
        if id == 0
            length(counts) < 1024 || return nothing
            push!(counts,0)
            id = length(counts)
            bylength[width] = id
        end
        counts[id] += 1
        owner[i] = id
    end
    length(counts) > 1 || return nothing
    widths = sort!(collect(keys(bylength)))
    all(i -> abs2(widths[i]-widths[i-1]) > radius^2,2:length(widths)) || return nothing

    # Fill buckets from the back. Reuse the counts as insertion positions
    # and owner first as a bucket ID, then a seed index and finally a label.
    starts = cumsum(counts)
    order = Vector{Int}(undef,n)
    for i in n:-1:1
        id = owner[i]
        order[starts[id]] = i
        starts[id] -= 1
    end
    islex = mode == "lexi"
    scores = islex ? view(z,:,2) : @views sqrt.(abs2.(z[:,1]) .+ abs2.(z[:,2]))
    tasks = sortperm(counts;rev=true)
    # Until grouping starts, the label buffer can serve as sort scratch.
    # Finish all disjoint sorts before workers write labels in input order.
    radix = !islex && eltype(scores) == Float64 && maximum(counts) >= 2048
    if radix
        foreach_job(length(tasks),jobs) do j
            id = tasks[j]
            counts[id] >= 2048 || return
            span = starts[id]+1:starts[id]+counts[id]
            sort_norm_bucket!(view(order,span),view(owner,span),scores)
        end
    end
    fill!(owner,0)
    retry = fill(false,length(tasks))  # separate bytes, never a shared BitVector
    foreach_job(length(tasks),jobs) do j
        id = tasks[j]
        span = view(order,starts[id]+1:starts[id]+counts[id])
        if !radix || counts[id] < 2048
            sort!(span;alg=QuickSort,by=i -> (scores[i],i))
        end
        retry[j] = group_bucket!(owner,span,z,scores,radius,islex)
    end
    any(retry) && return nothing

    # Stable global seed order without a second n-element rank table.
    seeds = [i for i in 1:n if owner[i]==i]
    if islex
        sort!(seeds;alg=QuickSort,by=i -> (z[i,1],z[i,2],i))
    else
        sort!(seeds;alg=QuickSort,by=i -> (scores[i],i))
    end
    for (rank,i) in enumerate(seeds)
        owner[i] = -rank
    end
    for i in eachindex(owner)
        root = owner[i]
        root > 0 && (owner[i] = -owner[root])
    end
    for (rank,i) in enumerate(seeds)
        owner[i] = rank
    end
    return owner,seeds
end

# Norms are nonnegative Float64s. Unsigned bit order is numerical order,
# including Inf. Stable byte passes preserve input order for equal norms.
function sort_norm_bucket!(ids,scratch,scores)
    bins = zeros(Int,256)
    src,dst = ids,scratch
    @inbounds for shift in 0:8:56
        fill!(bins,0)
        for i in src
            digit = Int((reinterpret(UInt64,scores[i]) >> shift) & 0xff)+1
            bins[digit] += 1
        end
        maximum(bins) == length(ids) && continue
        pos = 1
        for j in eachindex(bins)
            count = bins[j]
            bins[j] = pos
            pos += count
        end
        for i in src
            digit = Int((reinterpret(UInt64,scores[i]) >> shift) & 0xff)+1
            dst[bins[digit]] = i
            bins[digit] += 1
        end
        src,dst = dst,src
    end
    src === ids || copyto!(ids,src)
    return nothing
end

function group_bucket!(owner,ids,z,scores,radius,islex)
    r2 = radius^2
    @inbounds for i in eachindex(ids)
        root = ids[i]
        owner[root] == 0 || continue
        owner[root] = root
        for j in i+1:length(ids)
            k = ids[j]
            owner[k] == 0 || continue
            beyond = scores[k]-scores[root] > radius
            if abs2(z[root,2]-z[k,2]) <= r2
                # A rounded norm may exceed the bound despite a match.
                # Interleaved buckets can change the reference early stop.
                !islex && beyond && return true
                owner[k] = root
            elseif islex || beyond
                break
            end
        end
    end
    return false
end

function joint_aggregate(z,radius,mode,jobs)
    if min(jobs,Threads.nthreads()) > 1 && size(z,1) >= 16384
        groups = independent_groups(z,radius,mode,jobs)
        isnothing(groups) || return groups
    end
    return aggregate(z,radius,mode)
end
