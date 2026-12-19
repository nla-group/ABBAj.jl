module Reconstruction
export inverse_compress, inverse_digitize, quantize

function checked_pieces(pieces::AbstractMatrix)
    size(pieces,2) >= 2 || throw(ArgumentError("need lengths and increments"))
    p = Matrix{Float64}(view(pieces,:,1:2))
    all(isfinite, p) && all(>=(1), view(p,:,1)) ||
        throw(ArgumentError("pieces must be finite with lengths >= 1"))
    return p
end

"""Round cumulative interval counts at half-grid boundaries, preserving the input."""
function quantize(pieces::AbstractMatrix)
    p = checked_pieces(pieces)
    elapsed = last = 0.0
    for i in axes(p,1)
        elapsed += p[i,1]
        edge = floor(elapsed + 0.5)
        p[i,1] = edge - last
        last = edge
    end
    return p
end

"""Look up independent [length, increment] rows in a codebook."""
function inverse_digitize(symbols, model)
    ids = Int[]
    sizehint!(ids,length(symbols))
    for c in symbols
        id = get(model.hashmap, c, 0)
        id > 0 || throw(ArgumentError("unknown symbol $c"))
        push!(ids, id)
    end
    return model.centers[ids,:]
end

"""Interpolate integral-length pieces from the original starting value."""
function inverse_compress(pieces::AbstractMatrix, start::Real=0.0)
    p = checked_pieces(pieces)
    isfinite(Float64(start)) || throw(ArgumentError("start must be finite"))
    all(isinteger, view(p,:,1)) || throw(ArgumentError("quantize fractional lengths first"))
    n = 1
    for w in view(p,:,1)
        n = Base.Checked.checked_add(n, Int(w))
    end
    y = Vector{Float64}(undef, n)
    y[1] = start
    pos = 1
    for i in axes(p,1)
        w = Int(p[i,1])
        inc = p[i,2]
        for j in 1:w-1
            y[pos+j] = y[pos] + (j/w)*inc
        end
        y[pos+w] = y[pos] + inc
        pos += w
    end
    return y
end

end
