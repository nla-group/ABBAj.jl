module ABBAjJSONExt

using ABBAj, JSON

function ABBAj.save_codebook(dest::Union{IO,AbstractString}, m::Union{Model,Fitted})
    data = JSON.json(codebook_dict(m))
    write(dest, data)
    return nothing
end

function ABBAj.load_codebook(src::Union{IO,AbstractString})
    data = JSON.parse(read(src,String))
    data isa AbstractDict || throw(ArgumentError("expected a JSON object"))
    return codebook_from_dict(data)
end

end
