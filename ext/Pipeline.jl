mutable struct Pipeline{I,A,U,V}
    index::I
    centers::A
    samples::A
    codes::U
    starts::V
    host::Matrix{Int64}
    counts::Vector{Int64}
    tree::A
    scan::Symbol
    budget::Int
end

function ABBAj.CodecWorkspace(backend::Backend,m::Fitted;execution=:auto,search=:auto,scan=:auto,
                                max_device_bytes::Int=typemax(Int))
    max_device_bytes>=0 || throw(ArgumentError("invalid device workspace budget"))
    scan in (:auto,:serial,:parallel) || throw(ArgumentError("invalid scan policy"))
    execution in (:cpu,:auto,:gpu) || throw(ArgumentError("invalid execution policy"))
    execution === :cpu && return CodecWorkspace(m)
    if !KA.supports_float64(backend) && execution === :auto
        return CodecWorkspace(m)
    end
    host = prepare_encoder(m)
    centers = ABBAj.unpack(host.model.parameters).centers
    index = device_index(backend,centers,search)
    return pipeline_workspace(host,index,centers,execution,scan,max_device_bytes)
end

function ABBAj.CodecWorkspace(enc::PreparedEncoder{F,I};execution=:auto,scan=:auto,
                               max_device_bytes::Int=typemax(Int)) where {F,I<:DeviceIndex}
    max_device_bytes>=0 || throw(ArgumentError("invalid device workspace budget"))
    scan in (:auto,:serial,:parallel) || throw(ArgumentError("invalid scan policy"))
    host = prepare_encoder(enc.model)
    execution === :cpu && return CodecWorkspace(host)
    idx = enc.index
    device_ordinal(idx.backend)==idx.ordinal || throw(ArgumentError("wrong active device"))
    return pipeline_workspace(host,idx,ABBAj.unpack(host.model.parameters).centers,execution,scan,max_device_bytes)
end

function pipeline_workspace(host,index,centers,execution,scan,budget)
    backend = index.backend
    c = length(index.arrays)==1 ? first(index.arrays) : upload(backend,centers)
    pipe = Pipeline(index,c,allocate(backend,Float64,(1,1)),allocate(backend,Int64,(1,1)),
                    allocate(backend,Float64,(1,)),zeros(Int64,0,0),Int64[],allocate(backend,Float64,(1,1)),scan,budget)
    synchronize(backend)
    return ABBAj.workspace(host,pipe,execution)
end

function ABBAj.fits_device(d::Pipeline,x,op,exact)
    rows,width = size(x)
    scan = op!==:encode && exact && (d.scan===:parallel || (d.scan===:auto && width>=1024))
    extra = scan ? scan_columns(width) : 0
    return (2width+1+extra)<=d.budget÷8÷rows
end

function ensure!(d,shape)
    backend = d.index.backend
    device_ordinal(backend)==d.index.ordinal || throw(ArgumentError("wrong active device"))
    if size(d.codes)!=shape
        d.samples = allocate(backend,Float64,shape)
        d.codes = allocate(backend,Int64,shape)
        d.starts = allocate(backend,Float64,(first(shape),))
        d.host = zeros(Int64,0,0)
        length(d.tree)>1 && (d.tree = allocate(backend,Float64,(1,1)))
    end
    return backend
end

@inline function lookup(a,b,c,::Val{false},n,k)
    best,id = Inf,1
    @inbounds for j in axes(c,1)
        dist = sqrt(abs2(a-c[j,1])+abs2(b-c[j,2]))
        if dist < best
            best,id = dist,j
        end
    end
    return id
end
@inline lookup(a,b,data,::Val{true},n,k) = indexed_id(a,b,data,n,k)
@inline pack_id(id,w) = (Int64(w)<<32) | Int64(id)
@inline unpack_id(code) = Int(code & 0xffffffff)

# Speculate from each possible start. A bounded lookahead prevents quadratic
# work on straight lines. Only selected inconclusive candidates need a rescan.
@kernel function candidates!(codes,@Const(x),tol,limit)
    q = @index(Global,Linear)
    @inbounds begin
        rows,last = size(x)
        i = (q-1)%rows+1
        a = (q-1)÷rows+1
        cap = min(32,limit)
        w,inc,err,accepted = ABBAj.Compress.segment_candidate(view(x,i,:),a,last,tol,cap)
        codes[i,a] = !isfinite(inc) || !isfinite(err) ? -1 :
                     accepted==cap && cap<limit && a+cap<last ? 0 : w
    end
end

# Compact each greedy chain in place. The write cursor can never advance
# beyond the current start, since every segment covers at least one interval.
@kernel function compact!(codes,starts,@Const(x),tol,limit)
    i = @index(Global,Linear)
    @inbounds begin
        last = size(x,2)
        starts[i] = x[i,1]
        a,count = 1,0
        while a < last
            w = Int(codes[i,a])
            if w == 0
                w,inc,err = ABBAj.Compress.next_segment(view(x,i,:),a,last,tol,limit)
                if !isfinite(inc) || !isfinite(err)
                    w = -1
                end
            end
            if w < 1
                count = -1
                break
            end
            count += 1
            codes[i,count] = pack_id(a,w)
            a += w
        end
        codes[i,last] = count
    end
end

@kernel function label_segments!(codes,@Const(x),@Const(data),indexed,n,k,endpoint)
    q = @index(Global,Linear)
    @inbounds begin
        rows,last = size(x)
        i = (q-1)%rows+1
        j = (q-1)÷rows+1
        if j <= codes[i,last]
            code = codes[i,j]
            a,w = unpack_id(code),Int(code>>32)
            value = endpoint ? x[i,a+w] : x[i,a+w]-x[i,a]
            id = lookup(Float64(w),value,data,indexed,n,k)
            codes[i,j] = pack_id(id,w)
        end
    end
end

@kernel function playback_kernel!(y,@Const(starts),@Const(codes),@Const(c),exact,endpoint,keep)
    i = @index(Global,Linear)
    @inbounds begin
        row = view(y,i,:)
        pos = 1
        elapsed = 0.0
        count = Int(codes[i,size(codes,2)])
        value = starts[i]
        row[1] = value
        for j in 1:count
            code = codes[i,j]
            id = unpack_id(code)
            elapsed += exact ? Float64(code>>32) : c[id,1]
            stop = unsafe_trunc(Int,elapsed+0.5)+1
            value = ABBAj.draw_segment!(row,pos,stop-pos,value,c[id,2],endpoint)
            pos = stop
        end
        ABBAj.finish_row!(row,pos,value,keep)
        if count < 0
            row[1] = NaN
        end
    end
end

@kernel function greedy_rows!(codes,starts,@Const(x),tol,limit)
    i = @index(Global,Linear)
    @inbounds begin
        row = view(x,i,:)
        starts[i] = row[1]
        a,count = 1,0
        while a<length(row)
            w,inc,err = ABBAj.Compress.next_segment(row,a,length(row),tol,limit)
            if !isfinite(inc) || !isfinite(err)
                count = -1
                break
            end
            count += 1
            codes[i,count] = pack_id(a,w)
            a += w
        end
        codes[i,end] = count
    end
end

function greedy!(backend,samples,codes,starts,cfg)
    limit = cfg.max_len == -1 ? size(samples,2) : min(cfg.max_len,size(samples,2))
    if size(samples,1)>=1024 && size(samples,2)<=256
        greedy_rows!(backend,128)(codes,starts,samples,cfg.tol,limit;ndrange=size(samples,1))
        return
    end
    slots = length(samples)-size(samples,1)
    candidates!(backend,128)(codes,samples,cfg.tol,limit;ndrange=slots)
    compact!(backend,64)(codes,starts,samples,cfg.tol,limit;ndrange=size(samples,1))
end

function segment!(d,x,cfg,validated)
    validated || all(isfinite,x) || throw(ArgumentError("device input must be finite"))
    backend = ensure!(d,size(x))
    copyto!(d.samples,x)
    greedy!(backend,d.samples,d.codes,d.starts,cfg)
    arrays = d.index.arrays
    indexed = length(arrays) == 3
    n,k = indexed ? (arrays[2],arrays[3]) : (0,0)
    slots = length(x)-size(x,1)
    label_segments!(backend,128)(d.codes,d.samples,arrays[1],Val(indexed),n,k,
        cfg isa ABBAj.JointConfig{:endpoint};ndrange=slots)
    return backend
end

# Transfer the populated column prefix and the count column separately.
# A shorter batch of the same shape can reuse a larger staging matrix.
function staging!(d,rows,peak)
    if size(d.host,1)!=rows || size(d.host,2)<peak
        d.host = Matrix{Int64}(undef,rows,peak)
    end
    return rows*peak
end

function ABBAj.device_encode!(d::Pipeline,ws,x,exact)
    backend = segment!(d,x,ws.encoder.model.options,ws.policy===:auto)
    synchronize(backend)
    rows,width = size(x)
    resize!(d.counts,rows)
    copyto!(d.counts,1,d.codes,length(x)-rows+1,rows)
    lo,peak = extrema(d.counts)
    1 <= lo <= peak < width || throw(ArgumentError("device segmentation failed"))
    used = staging!(d,rows,peak)
    copyto!(d.host,1,d.codes,1,used)
    b = ABBAj.new_batch!(ws,size(x),rows,exact)
    for i in eachindex(b)
        count = Int(d.counts[i])
        b.starts[i] = x[i,1]
        resize!(b.rows[i],count)
        exact && resize!(ws.widths[i],count)
        for j in 1:count
            code = d.host[i,j]
            b.rows[i][j] = ws.encoder.chars[unpack_id(code)]
            exact && (ws.widths[i][j] = Int(code>>32))
        end
    end
    return b
end

include("PrefixScan.jl")

function playback!(d,dest,cfg,exact,full=true)
    backend = d.index.backend
    endpoint = cfg isa ABBAj.JointConfig{:endpoint}
    if exact && full && (d.scan===:parallel || (d.scan===:auto && size(dest,2)>=1024))
        parallel_playback!(d,endpoint)
    else
        playback_kernel!(backend,64)(d.samples,d.starts,d.codes,d.centers,exact,
            endpoint,cfg.trim_method==:keep_ends;ndrange=size(dest,1))
    end
    synchronize(backend)
    copyto!(dest,d.samples)
    all(isfinite,view(dest,:,1)) || throw(ArgumentError("device segmentation failed"))
    return dest
end

function ABBAj.device_decode!(d::Pipeline,dest,ws,b)
    ensure!(d,size(dest))
    rows,width = size(dest)
    peak = maximum(length,b)
    peak < width || throw(ArgumentError("too many symbols for device row"))
    used = staging!(d,rows,peak)
    resize!(d.counts,rows)
    exact = !isnothing(b.durations)
    full = true
    for i in eachindex(b)
        count = length(b[i])
        exact && length(b.durations[i]) != count && throw(ArgumentError("invalid durations"))
        total = 0.0
        for j in 1:count
            id = get(ws.book.hashmap,b[i][j],0)
            id > 0 || throw(ArgumentError("unknown symbol"))
            w = exact ? b.durations[i][j] : 1
            1 <= w <= typemax(Int32) || throw(ArgumentError("invalid duration"))
            total += exact ? w : ws.book.centers[id,1]
            d.host[i,j] = pack_id(id,w)
        end
        total < typemax(Int)-2 || throw(ArgumentError("duration overflow"))
        full &= total == size(dest,2)-1
        d.counts[i] = count
    end
    used>0 && copyto!(d.codes,1,d.host,1,used)
    copyto!(d.codes,length(dest)-rows+1,d.counts,1,rows)
    copyto!(d.starts,b.starts)
    return playback!(d,dest,ws.encoder.model.options,exact,full)
end

function ABBAj.device_roundtrip!(d::Pipeline,dest,ws,x,exact)
    cfg = ws.encoder.model.options
    segment!(d,x,cfg,ws.policy===:auto)
    return playback!(d,dest,cfg,exact)
end
