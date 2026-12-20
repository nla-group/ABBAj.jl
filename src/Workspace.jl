"""
    CodecWorkspace(model_or_prepared_encoder)
    CodecWorkspace(backend, model; execution=:auto, search=:auto, scan=:auto, max_device_bytes=typemax(Int))

Use a read-only encoder snapshot and reusable inference buffers. Use one workspace per concurrent caller. With KernelAbstractions, choose `:cpu`, `:gpu`, or `:auto` to cache a path per workload after timing eligible batches. For exact durations, `scan=:parallel` computes segment offsets in groups and `scan=:serial` preserves the original summation order.
"""
mutable struct CodecWorkspace{E,B,D}
    encoder::E
    book::B
    device::D
    policy::Symbol
    last::Symbol
    routes::Dict{Tuple{Symbol,Int,Int,Int,Bool,UInt8},Symbol}
    rows::Vector{Vector{Char}}
    widths::Vector{Vector{Int}}
    starts::Vector{Float64}
    plan::Vector{UInt16}
end

function workspace(enc,device,policy)
    policy in (:cpu,:gpu,:auto) || throw(ArgumentError("expected :cpu, :gpu or :auto"))
    return CodecWorkspace(enc,unpack(enc.model.parameters),device,policy,:none,
        Dict{Tuple{Symbol,Int,Int,Int,Bool,UInt8},Symbol}(),Vector{Char}[],Vector{Int}[],Float64[],UInt16[])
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
            encode_row!(ws,raw,i,cfg,limit,exact,length(series)==1 ? jobs : 1)
        else
            encode_row!(ws,fillna(raw,cfg.fillm),i,cfg,limit,exact,length(series)==1 ? jobs : 1)
        end
    end
    return batch
end

function encode_row!(ws,row,i,cfg::JointConfig{M},limit,exact,jobs) where M
    ws.starts[i] = first(row)
    chars = ws.rows[i]
    widths = exact ? ws.widths[i] : nothing
    alphabet,index = ws.encoder.chars,ws.encoder.index
    plan = Compress.plan_row(row,cfg.tol,limit,jobs,ws.plan)
    a = 1
    while a < length(row)
        width,inc = Compress.row_segment(plan,row,a,cfg.tol,limit)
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

function trial(f,limit=Inf)
    f() # compile and allocate outside the timed region
    a = @elapsed f()
    b = @elapsed f()
    # Two losses already decide a three-sample median.
    min(a,b)>=limit && return min(a,b)
    c = @elapsed f()
    return max(min(a,b),min(max(a,b),c))
end

same_output(a::EncodedBatch,b::EncodedBatch) =
    a.rows == b.rows && a.starts == b.starts && a.durations == b.durations
same_output(a,b) = all(i->isapprox(a[i],b[i];atol=1e-10,rtol=1e-11),eachindex(a,b))

function fits_device end

# At equal shape, sparse and dense batches have different interpolation
# and lookup costs. Use up to 64 midpoint tests without scanning a second row.
function workload(x,cfg,batch)
    if !isnothing(batch)
        fraction = sum(length,batch)/length(x)
    elseif cfg.max_len==1 || size(x,2)<3
        fraction = 1.0
    else
        rows,width = size(x)
        hits = 0
        for k in 0:63
            i = 1+(k*17)%rows
            j = 1+fld(k*(width-2),64)
            @inbounds hits += abs2((x[i,j]+x[i,j+2])*0.5-x[i,j+1])>cfg.tol+eps()
        end
        fraction = hits/64
    end
    return UInt8(fraction<=1/64 ? 0 : fraction<=1/4 ? 1 : 2)
end

function dispatch!(cpu::C,gpu::G,ws,x,op,jobs,exact,batch=nothing) where {C,G}
    choice = ws.policy
    if choice !== :cpu
        eligible = x isa Matrix{Float64} && size(x,1)>0 && 2 <= size(x,2) <= typemax(Int32)
        if choice === :gpu
            eligible || throw(ArgumentError("device inference requires a dense Float64 matrix"))
            fits_device(ws.device,x,op,exact) || throw(ArgumentError("device workspace budget exceeded"))
        elseif !eligible || length(x)<32768 || !fits_device(ws.device,x,op,exact) ||
               (size(x,1)<128 && !(op===:decode && exact && size(x,2)>=4096) &&
                !(size(x,1)>=8 && length(x)>=131072))
            choice = :cpu
        else
            bucket = workload(x,ws.encoder.model.options,batch)
            key = (op,size(x,1),size(x,2),min(jobs,Threads.nthreads()),exact,bucket)
            choice = get(ws.routes,key,:auto)
            if choice!==:cpu && op!==:decode && !all(isfinite,x)
                choice = :cpu
            elseif choice===:auto
                # Very sparse batches have little lookup work to amortize
                # transfers. Long, nearly straight rows also defeat lookahead.
                choice = :cpu
                if bucket!=0
                    limit = 0.95trial(cpu)
                    if trial(gpu,limit)<limit
                        reference = deepcopy(cpu())
                        result = gpu()
                        same_output(reference,result) && (choice = :gpu)
                    end
                end
                length(ws.routes)>=64 && delete!(ws.routes,first(keys(ws.routes)))
                ws.routes[key] = choice
                if choice===:gpu
                    ws.last = choice
                    return result
                end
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
    return dispatch!(cpu,gpu,ws,dest,:decode,jobs,!isnothing(b.durations),b)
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
