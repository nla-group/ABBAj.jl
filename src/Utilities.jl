function storage_bits(n, k, starts, length_bits, value_bits, symbol_bits, bits_for_ts, extra)
    for v in (length_bits,value_bits,symbol_bits,bits_for_ts)
        v isa Integer && !(v isa Bool) && v > 0 || throw(ArgumentError("expected positive bit widths"))
    end
    symbol_bits >= ndigits(k-1;base=2) || throw(ArgumentError("insufficient bits for alphabet"))
    return k*(length_bits+value_bits) + n*symbol_bits + starts*bits_for_ts + extra
end

"""
    compute_storage(symbols, model; ...)

Estimate logical payload in bits, excluding framing, alphabet and shape metadata.
Default labels occupy at least one byte. Packed columns each store two Float64 parameters.
Use the byte count returned by `save_archive` for actual ABJ1 or ABJ2 storage.
"""
function compute_storage(symbols,m::Model; bits_for_len=64, bits_for_inc=64,
                         bits_for_ts=64, symbol_bits=max(8,ndigits(length(m.hashmap)-1;base=2)))
    return storage_bits(length(symbols),length(m.hashmap),1,bits_for_len,bits_for_inc,
                        symbol_bits,bits_for_ts,0)
end

function compute_storage(batch::EncodedBatch,m::Fitted; bits_for_ts=64,
                         symbol_bits=max(8,ndigits(length(m.parameters.hashmap)-1;base=2)))
    q = m.parameters
    l, v, extra = q isa PackedBook ? (q.lengths.bits,q.values.bits,256) : (64,64,0)
    if !isnothing(batch.durations)
        extra += 8*sum(w -> cld(ndigits(w;base=2),7),Iterators.flatten(batch.durations))
    end
    return storage_bits(sum(length,batch),length(q.hashmap),length(batch),l,v,
                        symbol_bits,bits_for_ts,extra)
end

"""Count each codebook symbol per row, optionally normalizing rows to frequencies."""
function symbol_counts(b::EncodedBatch,m::Fitted; normalize=false)
    lookup = m.parameters.hashmap
    result = zeros(Int,length(b),length(lookup))
    for (i,row) in enumerate(b), c in row
        result[i,lookup[c]] += 1
    end
    return normalize ? result ./ max.(sum(result;dims=2),1) : result
end

"""Within-cluster sum of squared deviations on unscaled length/increment pairs."""
function wcss(pieces, symbols, model::Model)
    p = Reconstruction.checked_pieces(pieces)
    size(p,1)==length(symbols) || throw(DimensionMismatch("expected one symbol per piece"))
    return sum(abs2,p .- inverse_digitize(symbols,model))
end

"""Extract original signal segments, centered and interpolated to each symbol's duration."""
function get_patches(series,pieces,symbols,model::Model)
    x = fillna(series,:error)
    p = Reconstruction.checked_pieces(pieces)
    size(p,1)==length(symbols) && all(isinteger,view(p,:,1)) && sum(p[:,1])==length(x)-1 ||
        throw(DimensionMismatch("pieces must cover the series with one symbol per segment"))
    result = Dict{Char,Vector{Vector{Float64}}}()
    pos = 1
    for (i,c) in enumerate(symbols)
        idx = model.hashmap[c]
        width = round(Int,model.centers[idx,1])
        n = Int(p[i,1])
        shift = x[pos] + (x[pos+n]-x[pos]-model.centers[idx,2])/2
        patch = Vector{Float64}(undef,width+1)
        for j in 0:width
            a, rem = divrem(j*n,width)
            v = x[pos+a]
            patch[j+1] = v + (rem/width)*(x[pos+min(a+1,n)]-v) - shift
        end
        push!(get!(Vector{Vector{Float64}},result,c),patch)
        pos += n
    end
    return result
end

"""Stitch the mean waveform for each symbol. Duration can change after rounding."""
function patched_reconstruction(series,pieces,symbols,model::Model)
    patches = get_patches(series,pieces,symbols,model)
    templates = Dict(c=>mean(rows) for (c,rows) in patches)
    y = [Float64(first(series))]
    for c in symbols
        patch = templates[c]
        shift = last(y)-first(patch)
        for j in 2:length(patch)
            push!(y,patch[j]+shift)
        end
    end
    return y
end

"""Flatten a numeric image in row-major order and return symbols and decoder metadata."""
function image_compress(data::AbstractArray; adjust=true, kwargs...)
    ndims(data) in (2,3) || throw(ArgumentError("expected a matrix or a 3D image"))
    x = fillna(vec(reverse_axes(data)),:error)
    length(x) >= 2 || throw(ArgumentError("need at least two values"))
    mu = adjust ? mean(x) : 0.0
    scale = adjust ? std(x;corrected=false) : 1.0
    iszero(scale) && (scale = 1.0)
    x .= (x .- mu) ./ scale
    symbols, model = fit_transform(x; kwargs...)
    return symbols,(;model, start=first(x), shape=size(data), mu, scale)
end

pixels(x) = round.(UInt8,clamp.(x,0,255))

"""Restore an image, with optional rounded and saturated UInt8 output."""
function image_decompress(symbols,info; int_type=true)
    y = inverse_transform(symbols,info.model,info.start)
    length(y)==prod(info.shape) || throw(DimensionMismatch("image duration changed"))
    values = reverse_axes(reshape(y .* info.scale .+ info.mu, reverse(info.shape)))
    return int_type ? pixels(values) : values
end

"""Normalize dense data along its first axis and jointly encode the remaining dimensions."""
function general_compress(cfg::JointConfig,data::AbstractArray; adjust=true,n_jobs=1)
    ndims(data) >= 2 && !isempty(data) || throw(ArgumentError("expected a nonempty array of rank ≥ 2"))
    x = Float64.(data)
    all(isfinite,x) || throw(ArgumentError("expected finite values"))
    mu = adjust ? mean(x;dims=1) : 0.0
    scale = adjust ? replace!(std(x;dims=1,corrected=false),0.0=>1.0) : 1.0
    x .= (x .- mu) ./ scale
    rows = permutedims(reshape(reverse_axes(x),:,size(x,1)))
    batch, model = fit_transform(cfg,rows; n_jobs)
    return batch,(;model,mu,scale,shape=size(data))
end

"""Restore the input shape and units of general_compress; optionally round to UInt8."""
function general_decompress(batch,info; int_type=false,n_jobs=1)
    rows = inverse_transform(batch,info.model; n_jobs, restore_shape=true)
    x = reverse_axes(reshape(permutedims(rows),reverse(info.shape)))
    x .= x .* info.scale .+ info.mu
    return int_type ? pixels(x) : x
end
