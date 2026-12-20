"""
    CodecWorkspace(model_or_prepared_encoder)
    CodecWorkspace(backend, model; execution=:auto, search=:auto, scan=:auto)

Use a read-only encoder snapshot and reusable inference buffers. Use one workspace per concurrent caller. With KernelAbstractions, choose `:cpu`, `:gpu`, or `:auto` to time both paths once per eligible workload and cache the winner. For exact durations, `scan=:parallel` computes segment offsets in groups and `scan=:serial` preserves the original summation order.
"""
mutable struct CodecWorkspace{E,B,D}
    encoder::E
    book::B
    device::D
    policy::Symbol
    last::Symbol
    routes::Dict{Tuple{Symbol,Int,Int,Int,Bool},Symbol}
    rows::Vector{Vector{Char}}
    widths::Vector{Vector{Int}}
    starts::Vector{Float64}
end

function workspace(enc,device,policy)
    policy in (:cpu,:gpu,:auto) || throw(ArgumentError("expected :cpu, :gpu or :auto"))
    return CodecWorkspace(enc,unpack(enc.model.parameters),device,policy,:none,
        Dict{Tuple{Symbol,Int,Int,Int,Bool},Symbol}(),Vector{Char}[],Vector{Int}[],Float64[])
end
CodecWorkspace(m::Fitted) = workspace(prepare_encoder(m),nothing,:cpu)
CodecWorkspace(enc::PreparedEncoder) = workspace(enc,nothing,:cpu)

"""Return the most recently selected workspace path, or :none before first use."""
execution_path(ws::CodecWorkspace) = ws.last

function reset_rows!(rows,n)
    old = length(rows)
    resize!(rows,n)
    for i in 1:min(old,n)
        empty!(rows[i])
    end
    for i in old+1:n
        rows[i] = eltype(rows)()
    end
end

function new_batch!(ws,shape,n,exact)
    reset_rows!(ws.rows,n)
    exact && reset_rows!(ws.widths,n)
    resize!(ws.starts,n)
    return EncodedBatch(ws.rows,ws.starts,shape,ws.encoder.model.options.last_dim,
                        exact ? ws.widths : nothing)
end

function cpu_encode!(ws,x,jobs,exact)
    cfg = ws.encoder.model.options
    if x isa Matrix
        size(x,1) > 0 && size(x,2) >= 2 || throw(ArgumentError("invalid matrix shape"))
        return encode_into!(ws,eachrow(x),size(x),jobs,exact,cfg)
    end
    series,shape = split_input(x,cfg,jobs)
    return encode_into!(ws,series,shape,jobs,exact,cfg)
end

function encode_into!(ws,series,shape,jobs,exact,cfg::JointConfig{M}) where M
    batch = new_batch!(ws,shape,length(series),exact)
    limit = cfg.max_len == -1 ? typemax(Int) : cfg.max_len
    foreach_job(length(series),jobs) do i
        raw = series[i]
        if length(shape)==1 || (raw isa AbstractVector{Float64} && firstindex(raw)==1 && all(isfinite,raw))
            encode_row!(ws,raw,i,cfg,limit,exact)
        else
            encode_row!(ws,fillna(raw,cfg.fillm),i,cfg,limit,exact)
        end
    end
    return batch
end

function encode_row!(ws,row,i,cfg::JointConfig{M},limit,exact) where M
    ws.starts[i] = first(row)
    chars = ws.rows[i]
    widths = exact ? ws.widths[i] : nothing
    alphabet,index = ws.encoder.chars,ws.encoder.index
    a = 1
    while a < length(row)
        width,inc,err = Compress.next_segment(row,a,length(row),cfg.tol,limit)
        isfinite(inc) && isfinite(err) || throw(ArgumentError("segment overflow"))
        a += width
        id = nearest_id(Float64(width),M == :endpoint ? row[a] : inc,index)
        push!(chars,alphabet[id])
        isnothing(widths) || push!(widths,width)
    end
end

# Shared interpolation with clipping. Carry the true endpoint even past the
# destination, so that :keep_ends still uses the final sample.
@inline function draw_segment!(y,pos,width,start,value,endpoint)
    dest = endpoint ? value : start+value
    step = (endpoint ? dest-start : value)/width
    @inbounds for j in 1:min(width-1,length(y)-pos)
        y[pos+j] = start + step*j
    end
    if width <= length(y)-pos
        @inbounds y[pos+width] = dest
    end
    return dest
end

@inline function finish_row!(y,pos,dest,keep)
    @inbounds for i in pos+1:length(y)
        y[i] = dest
    end
    if keep && pos > length(y)
        @inbounds y[end] = dest
    end
    return nothing
end

function validate_output(y,b,cfg)
    Base.require_one_based_indexing(y)
    size(y)==b.shape && !isempty(y) || throw(DimensionMismatch("destination must match batch.shape"))
    b.last_dim==cfg.last_dim || throw(ArgumentError("incompatible layout"))
    0 < length(b)==length(b.starts) && all(isfinite,b.starts) || throw(ArgumentError("invalid starts"))
    isnothing(b.durations) || length(b.durations)==length(b) || throw(ArgumentError("invalid durations"))
    Base.mightalias(y,b.starts) && throw(ArgumentError("destination aliases starts"))
    if ndims(y)>1
        width = b.last_dim ? last(b.shape) : prod(Base.tail(b.shape))
        length(y)÷width==length(b) || throw(DimensionMismatch("wrong number of rows"))
    end
end

function cpu_decode!(y,ws,b,jobs)
    cfg = ws.encoder.model.options
    if ndims(y)==1 && length(b)!=1
        # A partitioned vector is trimmed after concatenation.
        return copyto!(y,inverse_transform(b,ws.encoder;n_jobs=jobs,restore_shape=true))
    end
    width = length(y)÷length(b)
    out = ndims(y)==2 ? eachrow(y) : eachcol(reshape(
        PermutedDimsArray(y,reverse(ntuple(identity,ndims(y)))),width,:))
    decode_into!(out,ws.book,b,cfg,jobs)
    return y
end

function decode_into!(out,book,b,cfg,jobs)
    endpoint = cfg isa JointConfig{:endpoint}
    foreach_job(length(b),jobs) do i
        row = out[i]
        widths = isnothing(b.durations) ? nothing : b.durations[i]
        isnothing(widths) || length(widths)==length(b[i]) || throw(ArgumentError("invalid durations"))
        value = row[1] = b.starts[i]
        elapsed = 0.0
        pos = 1
        for (j,c) in enumerate(b[i])
            id = get(book.hashmap,c,0)
            id > 0 || throw(ArgumentError("unknown symbol"))
            elapsed += isnothing(widths) ? book.centers[id,1] : widths[j]
            stop = Base.Checked.checked_add(floor(Int,elapsed+0.5),1)
            stop > pos || throw(ArgumentError("invalid duration"))
            value = draw_segment!(row,pos,stop-pos,value,book.centers[id,2],endpoint)
            pos = stop
        end
        finish_row!(row,pos,value,cfg.trim_method==:keep_ends)
    end
end

function device_encode! end
function device_decode! end
function device_roundtrip! end

function trial(f)
    f() # compile and allocate outside the timed region
    return min(@elapsed(f()),@elapsed(f()),@elapsed(f()))
end

same_output(a::EncodedBatch,b::EncodedBatch) =
    a.rows == b.rows && a.starts == b.starts && a.durations == b.durations
same_output(a,b) = isapprox(a,b;atol=1e-10,rtol=1e-11)

function dispatch!(cpu::C,gpu::G,ws,x,op,jobs,exact) where {C,G}
    choice = ws.policy
    if choice !== :cpu
        eligible = x isa Matrix{Float64} && size(x,1)>0 && 2 <= size(x,2) <= typemax(Int32)
        if choice === :gpu
            eligible || throw(ArgumentError("device inference requires a dense Float64 matrix"))
        elseif !eligible || size(x,1) < 128 || length(x) < 32768 ||
               (op !== :decode && !all(isfinite,x))
            choice = :cpu
        else
            key = (op,size(x,1),size(x,2),jobs,exact)
            choice = get(ws.routes,key,:auto)
            if choice === :auto
                t1 = trial(cpu)
                reference = deepcopy(cpu())
                t2 = trial(gpu)
                choice = t2 < 0.95t1 && same_output(reference,gpu()) ? :gpu : :cpu
                ws.routes[key] = choice
            end
        end
    end
    ws.last = choice
    return choice === :gpu ? gpu() : cpu()
end

"""
    transform!(workspace, x; n_jobs=1, exact_lengths=false)

Return (batch, starts) using reusable storage. The next encode or round trip on this workspace invalidates both results. Use deepcopy to retain a batch.
"""
function transform!(ws::CodecWorkspace,x::AbstractArray;n_jobs=1,exact_lengths::Bool=false)
    jobs = workers(n_jobs)
    cpu() = cpu_encode!(ws,x,jobs,exact_lengths)
    gpu() = device_encode!(ws.device,ws,x,exact_lengths)
    b = dispatch!(cpu,gpu,ws,x,:encode,jobs,exact_lengths)
    return b,b.starts
end

"""
    inverse_transform!(dest, workspace, batch; n_jobs=1)

Write dense Float64 samples into dest and return it. The destination must match batch.shape. Uses the same trimming policy as restore_shape=true.
"""
function inverse_transform!(dest::AbstractArray{Float64},ws::CodecWorkspace,b::EncodedBatch;n_jobs=1)
    jobs = workers(n_jobs)
    validate_output(dest,b,ws.encoder.model.options)
    cpu() = cpu_decode!(dest,ws,b,jobs)
    gpu() = device_decode!(ws.device,dest,ws,b)
    return dispatch!(cpu,gpu,ws,dest,:decode,jobs,!isnothing(b.durations))
end

"""
    reconstruct!(dest, workspace, x; n_jobs=1, exact_lengths=true)

Encode and reconstruct a dense signal without returning its symbols. On a device the intermediate segment IDs and durations stay on the device.
"""
function reconstruct!(dest::AbstractArray{Float64},ws::CodecWorkspace,x::AbstractArray;
                      n_jobs=1,exact_lengths::Bool=true)
    size(dest)==size(x) || throw(DimensionMismatch("expected equal shapes"))
    Base.require_one_based_indexing(dest,x)
    ndims(x)==1 && !isempty(x) && first(x) isa AbstractVector &&
        throw(ArgumentError("reconstruct! needs dense input"))
    Base.mightalias(dest,x) && throw(ArgumentError("input and output must not alias"))
    jobs = workers(n_jobs)
    cpu() = cpu_decode!(dest,ws,cpu_encode!(ws,x,jobs,exact_lengths),jobs)
    gpu() = device_roundtrip!(ws.device,dest,ws,x,exact_lengths)
    input = dest isa Matrix ? x : nothing
    return dispatch!(cpu,gpu,ws,input,:roundtrip,jobs,exact_lengths)
end
