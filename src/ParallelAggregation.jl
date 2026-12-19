# Distinct lengths often lie farther apart than the radius. In that case
# groups cannot cross lengths, so each bucket can sort and aggregate independently.
# Members stay in input order for stable ties. Merge only the local seeds.
function independent_groups(z, radius, mode, jobs)
    n = size(z,1)
    mode in ("norm","2-norm","lexi") || return nothing
    bylength = Dict{Float64,Int}()
    buckets = Vector{Int}[]
    for i in 1:n
        width = z[i,1]
        id = get(bylength,width,0)
        if id == 0
            # Avoid thousands of tiny tasks and excessive metadata.
            length(buckets) < 1024 || return nothing
            push!(buckets,Int[])
            id = length(buckets)
            bylength[width] = id
        end
        push!(buckets[id],i)
    end
    length(buckets) > 1 || return nothing
    widths = sort!(collect(keys(bylength)))
    all(i -> abs2(widths[i]-widths[i-1]) > radius^2, 2:length(widths)) || return nothing
    sort!(buckets;by=length,rev=true)
    islex = mode == "lexi"
    seedkey(i) = islex ? (z[i,1],z[i,2],i) : (sqrt(abs2(z[i,1])+abs2(z[i,2])),0.0,i)
    owner = Vector{Int}(undef,n)
    candidates = Vector{Vector{Int}}(undef,length(buckets))
    retry = fill(false,length(buckets))  # separate bytes, never a shared BitVector
    foreach_job(length(buckets),jobs) do j
        ids = buckets[j]
        local_z = z[ids,:]
        labels,seeds = aggregate(local_z,radius,mode)
        candidates[j] = ids[seeds]
        for h in eachindex(ids)
            i = ids[h]
            root = candidates[j][labels[h]]
            owner[i] = root
            # At a floating-point boundary a local match could occur beyond
            # the global early-stop threshold. Repeat serially if ambiguous.
            if !islex && seedkey(i)[1] - seedkey(root)[1] > radius
                retry[j] = true
            end
        end
    end
    any(retry) && return nothing
    seeds = sort!(reduce(vcat,candidates); by=seedkey)
    ranks = Vector{Int}(undef,n)
    for (rank,i) in enumerate(seeds)
        ranks[i] = rank
    end
    for i in eachindex(owner)
        owner[i] = ranks[owner[i]]
    end
    return owner,seeds
end

function joint_aggregate(z,radius,mode,jobs)
    if min(jobs,Threads.nthreads()) > 1 && size(z,1) >= 16384
        groups = independent_groups(z,radius,mode,jobs)
        isnothing(groups) || return groups
    end
    return aggregate(z,radius,mode)
end
