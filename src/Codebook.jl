"""Return an independent decoder dictionary (fABBA v1 or ABBAj joint v2)."""
function codebook_dict(model::Model)
    p = Reconstruction.checked_pieces(model.centers)
    n = size(p,1)
    n > 0 && sort(collect(values(model.hashmap))) == collect(1:n) ||
        throw(ArgumentError("expected one character per center"))
    alphabet = Vector{String}(undef, n)
    for (symbol, row) in model.hashmap
        alphabet[row] = string(symbol)
    end
    return Dict{String,Any}("schema_version" => 1, "alphabets" => alphabet,
                            "centers" => collect.(eachrow(p)), "splist" => Any[])
end

"""Restore a v1 decoder or a v2 joint encoder and decoder."""
function codebook_from_dict(data::AbstractDict)
    version = get(data,"schema_version",nothing)
    version isa Integer && !(version isa Bool) && version in (1,2) ||
        throw(ArgumentError("unsupported schema"))
    version == 2 && return joint_from_dict(data)
    chars = get(data, "alphabets", nothing)
    rows = get(data, "centers", nothing)
    rows isa AbstractVector && chars isa AbstractVector && !isempty(rows) &&
        length(rows) == length(chars) && allunique(chars) ||
        throw(ArgumentError("need one distinct character per center"))
    p = Matrix{Float64}(undef, length(rows), 2)
    lookup = Dict{Char,Int}()
    for (i,(row,c)) in enumerate(zip(rows,chars))
        c isa AbstractString && length(c)==1 || throw(ArgumentError("invalid character"))
        row isa AbstractVector && length(row)==2 && all(v -> v isa Real, row) ||
            throw(ArgumentError("invalid center"))
        p[i,1], p[i,2] = row
        lookup[only(c)] = i
    end
    return Model(Reconstruction.checked_pieces(p), lookup)
end
