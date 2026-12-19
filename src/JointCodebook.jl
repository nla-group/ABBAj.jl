# Schema 2 is specific to ABBAj. Retain integer grids, representation mode
# and all preprocessing options required to transform held-out observations.
function column_dict(q)
    return Dict{String,Any}("codes"=>Int.(q.codes), "scale"=>q.scale,
                            "offset"=>q.offset, "bits"=>q.bits)
end

function codebook_dict(m::Fitted)
    cfg, q = m.options, m.parameters
    kind = cfg isa JointConfig{:joint} ? "JABBA" :
           cfg isa JointConfig{:quantized} ? "QABBA" : "XABBA"
    alphabet = Vector{String}(undef,length(q.hashmap))
    for (c,i) in q.hashmap
        alphabet[i] = string(c)
    end
    data = Dict{String,Any}("schema_version"=>2, "kind"=>kind, "alphabets"=>alphabet,
        "tol"=>cfg.tol, "max_len"=>cfg.max_len, "fillna"=>String(cfg.fillm),
        "partition"=>cfg.partition, "partition_rate"=>cfg.partition_rate,
        "last_dim"=>cfg.last_dim, "trim_method"=>String(cfg.trim_method),
        "alpha"=>m.alpha)
    if q isa PackedBook
        data["lengths"] = column_dict(q.lengths)
        data["values"] = column_dict(q.values)
    else
        data["centers"] = collect.(eachrow(q.centers))
    end
    return data
end

function restore_column(data,n)
    data isa AbstractDict || throw(ArgumentError("expected a quantized column"))
    bits = checkbits(get(data,"bits",nothing))
    codes = get(data,"codes",nothing)
    bound = Int64(1) << (bits-1)
    codes isa AbstractVector && length(codes)==n &&
        all(c -> c isa Integer && -bound <= c < bound,codes) ||
        throw(ArgumentError("invalid quantized codes"))
    scale = Compress.nonnegative(get(data,"scale",nothing),"scale")
    offset = get(data,"offset",nothing)
    offset isa Real && isfinite(Float64(offset)) || throw(ArgumentError("invalid offset"))
    T = bits <= 8 ? Int8 : bits <= 16 ? Int16 : Int32
    return QuantizedColumn(T.(codes),scale,Float64(offset),bits)
end

function joint_from_dict(data)
    kind = get(data,"kind",nothing)
    kind in ("JABBA","QABBA","XABBA") || throw(ArgumentError("unknown representation"))
    chars = get(data,"alphabets",nothing)
    chars isa AbstractVector && !isempty(chars) && allunique(chars) &&
        all(c -> c isa AbstractString && length(c)==1,chars) ||
        throw(ArgumentError("expected unique single characters"))
    n = length(chars)
    if kind == "JABBA"
        book = codebook_from_dict(Dict("schema_version"=>1,"alphabets"=>chars,
                                      "centers"=>get(data,"centers",nothing)))
        lbits, vbits = 8, 16
    else
        lengths = restore_column(get(data,"lengths",nothing),n)
        values = restore_column(get(data,"values",nothing),n)
        all(x -> isfinite(x) && x >= 1-1e-10,dequantize(lengths)) &&
            all(isfinite,dequantize(values)) || throw(ArgumentError("invalid packed centers"))
        book = PackedBook(lengths,values,Dict(only(c)=>i for (i,c) in enumerate(chars)))
        lbits, vbits = lengths.bits, values.bits
    end
    alg = kind == "JABBA" ? JABBA : kind == "QABBA" ? QABBA : XABBA
    cfg = alg(;tol=get(data,"tol",nothing), alpha=get(data,"alpha",nothing),
              fillna=get(data,"fillna","ffill"), max_len=get(data,"max_len",-1),
              partition=get(data,"partition",nothing), partition_rate=get(data,"partition_rate",nothing),
              last_dim=get(data,"last_dim",true), trim_method=get(data,"trim_method","keep_ends"),
              bits_for_len=lbits, bits_for_inc=vbits)
    return Fitted(cfg,book,cfg.alpha)
end
