module Digitization
using LinearAlgebra: svd
using Statistics: std, mean
using ParallelKMeans: kmeans
using ..ABBAj: foreach_job
using ..Compress: nonnegative
using ..Reconstruction: checked_pieces

export digitization_k, digitize, Model

"""A self-contained codebook. Center columns are intervals and original-unit increments."""
struct Model
    centers::Matrix{Float64}
    hashmap::Dict{Char,Int}
end

function alphabet(n, option)
    if option isa AbstractString || option isa AbstractVector{Char}
        chars = collect(option)
        length(chars) >= n && allunique(chars) ||
            throw(ArgumentError("need at least $n distinct characters without duplicates"))
        return chars[1:n]
    end
    option in (0, 1, :legacy) || throw(ArgumentError("invalid alphabet_set"))
    if n <= 52 && option != :legacy
        return collect(option == 0 ? "AaBbCcDdEeFfGgHhIiJjKkLlMmNnOoPpQqRrSsTtUuVvWwXxYyZz" :
                                    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz")[1:n]
    end
    first = option == :legacy ? 34 : 33
    # Skip surrogate code points in very large alphabets.
    n <= 0x110000 - 0x800 - first || throw(ArgumentError("alphabet exhausted"))
    return [Char(i < 0xd800 ? i : i+0x800) for i in first:first+n-1]
end

function encode(p, labels, alphabet_set)
    # Group identifiers from aggregation and k-means lie in 1:n.
    # Compact any empty clusters in ascending identifier order.
    index = zeros(Int, maximum(labels))
    for id in labels
        index[id] = 1
    end
    cumsum!(index,index)
    n = last(index)
    chars = alphabet(n, alphabet_set)
    counts = zeros(Int, n)
    centers = zeros(n, 2)
    symbols = Vector{Char}(undef, length(labels))
    for (i, id) in enumerate(labels)
        j = index[id]
        counts[j] += 1
        centers[j,1] += p[i,1]
        centers[j,2] += p[i,2]
        symbols[i] = chars[j]
    end
    centers ./= counts
    return symbols, Model(centers, Dict(c => j for (j,c) in enumerate(chars)))
end

function digitization_k(pieces, k::Int, nthreads::Int)
    p = checked_pieces(pieces)
    k > 0 && nthreads > 0 && !isempty(p) || throw(ArgumentError("need positive k, threads and nonempty pieces"))
    # Repeated observations cannot create additional distinct clusters.
    count = min(k, length(unique(eachrow(p))))
    labels = if count == 1
        ones(Int, size(p,1))
    elseif count == size(p,1)
        collect(1:count)
    else
        kmeans(permutedims(p), count; n_threads=min(nthreads, size(p,1))).assignments
    end
    return encode(p, labels, :legacy)
end

function ordering(z, sorting)
    if sorting == "lexi"
        return sortperm(axes(z,1); by=i -> (z[i,1], z[i,2])), z[:,1]
    elseif sorting in ("norm", "2-norm")
        keys = @views sqrt.(abs2.(z[:,1]) .+ abs2.(z[:,2]))
    elseif sorting == "1-norm"
        keys = @views abs.(z[:,1]) .+ abs.(z[:,2])
    elseif sorting == "pca"
        if all(i -> z[i,1] == z[1,1] && z[i,2] == z[1,2], axes(z,1))
            return ordering(z, "norm")
        end
        centered = z .- mean(z; dims=1)
        f = svd(centered; full=false)
        keys = f.U[:,1] .* f.S[1]
        keys .*= sign(-keys[1])
    else
        throw(ArgumentError("unsupported sorting method"))
    end
    return sortperm(keys), keys
end

"""Group scaled (length, increment) pairs by greedy radius aggregation."""
function digitize(pieces::AbstractMatrix; alpha=0.5, sorting="norm", scl=1, alphabet_set=0)
    p = checked_pieces(pieces)
    isempty(p) && throw(ArgumentError("empty pieces"))
    radius = nonnegative(alpha, "alpha")
    weight = nonnegative(scl, "scl")
    z = scaled(p, weight)
    labels, _ = aggregate(z, radius, String(sorting))
    return encode(p, labels, alphabet_set)
end

function scaled(p, weight)
    scale = std(p; dims=1, corrected=false)
    replace!(scale, 0.0 => 1.0)
    z = (p .* [weight 1.0]) ./ scale
    all(isfinite, z) || throw(ArgumentError("nonfinite scaled features"))
    return z
end

function aggregate(z, radius, mode)
    seeds = Int[]
    order, keys = ordering(z, mode)
    labels = zeros(Int, length(order))
    group = 0
    for (i, seed) in enumerate(order)
        labels[seed] == 0 || continue
        push!(seeds, seed)
        group += 1
        labels[seed] = group
        for j in i+1:length(order)
            candidate = order[j]
            labels[candidate] == 0 || continue
            d = abs2(z[seed,1] - z[candidate,1]) + abs2(z[seed,2] - z[candidate,2])
            if d <= radius^2
                labels[candidate] = group
            elseif keys[candidate] - keys[seed] > radius
                # Follow the reference Python backend, including 1-norm pruning.
                break
            end
        end
    end
    return labels, seeds
end

include("ParallelAggregation.jl")
end
