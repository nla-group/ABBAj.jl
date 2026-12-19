function decode_row(symbols, book, start, endpoint, single=false, durations=nothing)
    isnothing(durations) || length(durations) == length(symbols) && all(>(0),durations) ||
        throw(ArgumentError("need one positive duration per symbol"))
    # Round each cumulative end once. A new accumulator is required per row.
    total = 0.0
    for (i,c) in enumerate(symbols)
        idx = get(book.hashmap,c,0)
        idx > 0 || throw(ArgumentError("unknown symbol $c"))
        if single
            w = book.centers[idx,1]
            isfinite(w) && w >= 1 && isfinite(book.centers[idx,2]) ||
                throw(ArgumentError("pieces must be finite with lengths >= 1"))
        end
        total += isnothing(durations) ? book.centers[idx,1] : durations[i]
    end
    y = Vector{Float64}(undef,Base.Checked.checked_add(1,floor(Int,total+0.5)))
    y[1] = start
    elapsed = 0.0
    pos = 1
    for (i,c) in enumerate(symbols)
        idx = book.hashmap[c]
        elapsed += isnothing(durations) ? book.centers[idx,1] : durations[i]
        stop = floor(Int,elapsed+0.5)+1
        width = stop-pos
        width >= 1 || throw(ArgumentError("invalid center duration"))
        v = book.centers[idx,2]
        dest = endpoint ? v : y[pos]+v
        step = (endpoint ? dest-y[pos] : v) / width
        # Preserve the arithmetic order of inverse_compress on the single-series path.
        if single
            for j in 1:width-1
                y[pos+j] = y[pos] + (j/width)*v
            end
        else
            for j in 1:width-1
                y[pos+j] = y[pos] + step*j
            end
        end
        y[stop] = dest
        pos = stop
    end
    return y
end

function resized(row,width,method)
    n = length(row)
    n == width && return row
    result = Vector{Float64}(undef,width)
    copyto!(result,1,row,1,min(n,width))
    if n < width
        result[n+1:end] .= last(row)
    elseif method == :keep_ends
        result[end] = last(row)
    end
    return result
end

function restore(rows, batch, policy, method)
    shape = batch.shape
    isempty(shape) && return rows
    if length(shape)==1
        joined = reduce(vcat,rows)
        return policy === true ? resized(joined,only(shape),method) : joined
    end
    width = batch.last_dim ? last(shape) : prod(Base.tail(shape))
    if policy === false || (policy === :auto && length(shape)==2 && any(r -> length(r)!=width, rows))
        return rows
    end
    data = Matrix{Float64}(undef,width,length(rows))
    for (i,row) in enumerate(rows)
        data[:,i] .= resized(row,width,method)
    end
    return reverse_axes(reshape(data,reverse(shape)))
end

"""
    inverse_transform(batch, fitted, starts=batch.starts; n_jobs=1, restore_shape=:auto)

Decode rows independently. With :auto, tensors regain their original shape, matrices with changed durations return vectors of rows, and chunks concatenate. Use true to force the original dense shape, or false to avoid padding/trimming.
"""
function inverse_transform(batch::EncodedBatch, m::Fitted, starts::AbstractVector=batch.starts;
                           n_jobs=1, restore_shape=:auto)
    (restore_shape === :auto || restore_shape isa Bool) || throw(ArgumentError("invalid restore_shape"))
    batch.last_dim == m.options.last_dim || throw(ArgumentError("incompatible layout"))
    rows = decode_rows(batch,m,starts,n_jobs)
    return restore(rows,batch,restore_shape,m.options.trim_method)
end

function decode_rows(sequences,m,starts,jobs)
    length(sequences)==length(starts) && all(v -> v isa Real && isfinite(Float64(v)),starts) ||
        throw(ArgumentError("supply one finite starting value per row"))
    book = unpack(m.parameters)
    endpoint = m.options isa JointConfig{:endpoint}
    durations = sequences isa EncodedBatch ? sequences.durations : nothing
    isnothing(durations) || length(durations)==length(sequences) ||
        throw(ArgumentError("wrong number of duration rows"))
    rows = Vector{Vector{Float64}}(undef,length(sequences))
    foreach_job(length(rows),jobs) do i
        widths = isnothing(durations) ? nothing : durations[i]
        rows[i] = decode_row(sequences[i],book,starts[i],endpoint,false,widths)
    end
    return rows
end

inverse_transform(sequences::AbstractVector, m::Fitted, starts::AbstractVector; n_jobs=1) =
    decode_rows(sequences,m,starts,n_jobs)

inverse_transform(batch::EncodedBatch, enc::PreparedEncoder, starts::AbstractVector=batch.starts; kwargs...) =
    inverse_transform(batch,enc.model,starts; kwargs...)
