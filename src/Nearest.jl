# Each group has a common duration and is ordered by the second coordinate.
# Keep original indices for deterministic ties, including ties after sqrt.
struct CenterIndex
    widths::Vector{Float64}
    starts::Vector{Int}
    values::Vector{Float64}
    ids::Vector{Int}
end

function CenterIndex(c::Matrix{Float64})
    ids = sortperm(axes(c,1); by=i -> (c[i,1],c[i,2]))
    widths = Float64[]
    starts = Int[]
    for (j,i) in enumerate(ids)
        if isempty(widths) || c[i,1] != last(widths)
            push!(widths,c[i,1])
            push!(starts,j)
        end
    end
    push!(starts,length(ids)+1)
    return CenterIndex(widths,starts,c[ids,2],ids)
end

function nearest_id(a,b,index::CenterIndex)
    widths = index.widths
    right = searchsortedfirst(widths,a)
    left = right-1
    best, id = Inf, 1
    while left >= 1 || right <= length(widths)
        # Visit groups by increasing horizontal distance. Every remaining
        # Euclidean distance is at least the next horizontal distance.
        if right > length(widths) || (left >= 1 && a-widths[left] <= widths[right]-a)
            group = left
            left -= 1
        else
            group = right
            right += 1
        end
        dx2 = abs2(a-widths[group])
        sqrt(dx2) > best && break
        lo, hi = index.starts[group], index.starts[group+1]-1
        mid = searchsortedfirst(index.values,b,lo,hi,Base.Order.Forward)
        for side in (mid:1:hi, mid-1:-1:lo)
            for j in side
                d = sqrt(dx2 + abs2(b-index.values[j]))
                d > best && break
                if d < best || index.ids[j] < id
                    best, id = d, index.ids[j]
                end
            end
        end
    end
    return id
end

# Avoid sorting for tiny codebooks and small queries. Sampled k-means can
# have fractional centers, so its training assignment also uses this scan.
function nearest_id(a,b,c::AbstractMatrix)
    best, id = Inf, 1
    @inbounds for j in axes(c,1)
        d = sqrt(abs2(a-c[j,1]) + abs2(b-c[j,2]))
        if d < best
            best, id = d, j
        end
    end
    return id
end

nearest(p, c) = [nearest_id(p[i,1],p[i,2],c) for i in axes(p,1)]
