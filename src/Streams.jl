# ABS1 uses a shared ABJ2 header and length-delimited frames. CRCs chain
# the header and all frames so that removing or reordering a block is detected.
function frame_payload(raw,entropy)
    payload = entropy_payload(raw,entropy,0)
    return isnothing(payload) ? (raw,false) : (payload,true)
end

write_frame(io,raw,entropy,previous) = write_payload(io,frame_payload(raw,entropy),previous)

function write_payload(io,(data,compressed),previous)
    require_archive(0 < length(data) <= typemax(Int32))
    tag = UInt32(length(data)) | (compressed ? 0x80000000 : UInt32(0))
    crc = crc32c(data,previous ⊻ tag)
    putle(io,tag)
    write(io,data) == length(data) || error("short stream write")
    putle(io,crc)
    return crc,8+length(data)
end

function stream_blocks(x::AbstractVector{<:Union{Real,Missing}},sizehint)
    step = something(sizehint,65536)
    step >= 2 && length(x)>=2 || throw(ArgumentError("vectors require at least two samples per block"))
    Base.require_one_based_indexing(x)
    # Merge a final singleton into the last full block.
    return (view(x,i:(length(x)-i <= step ? length(x) : i+step-1)) for i in 1:step:length(x)-1)
end
function stream_blocks(x::AbstractMatrix,sizehint)
    step = something(sizehint,64)
    Base.require_one_based_indexing(x)
    return (x[i:min(size(x,1),i+step-1),:] for i in 1:step:size(x,1))
end
function stream_blocks(chunks,sizehint)
    isnothing(sizehint) || throw(ArgumentError("block_size applies to a vector or matrix"))
    return chunks
end

function batch_bytes(tmp,b,lookup)
    require_archive(1 <= length(b.shape) <= 32)
    write(tmp,UInt8(length(b.shape)))
    for d in b.shape
        putle(tmp,UInt64(d))
    end
    putle(tmp,UInt32(length(b)))
    write_rows(tmp,b,lookup,idtype(length(lookup)),true)
    return take!(tmp)
end

continuous_samples(x::AbstractVector{<:Real}) = x
continuous_samples(x::AbstractMatrix) = throw(ArgumentError("continuous mode requires one series"))
function continuous_samples(blocks)
    return Iterators.flatten((block isa AbstractVector{<:Real} ? block :
        throw(ArgumentError("expected vectors of real samples")) for block in blocks))
end

# ABS2 carries the reconstructed endpoint into the following frame. The
# reader emits that sample only once. Recycle a slot after its ordered write.
struct StreamFrame
    widths::Vector{Int}
    values::Vector{Float64}
    chars::Vector{Char}
end
StreamFrame() = StreamFrame(Int[],Float64[],Char[])

function match_frame!(frame,ws)
    resize!(frame.chars,length(frame.widths))
    for i in eachindex(frame.widths)
        id = nearest_id(Float64(frame.widths[i]),frame.values[i],ws.encoder.index)
        frame.chars[i] = ws.encoder.chars[id]
        frame.values[i] = ws.book.centers[id,2]
    end
    return nothing
end

function pack_frame(frame,ws,origin,mode)
    b = EncodedBatch([frame.chars],[origin],(sum(frame.widths)+1,),
                     ws.encoder.model.options.last_dim,[frame.widths])
    raw = batch_bytes(IOBuffer(),b,ws.book.hashmap)
    return frame_payload(raw,mode)
end

# The producer owns the input iterator, greedy chain and checksum. Workers
# never touch the IO or iterator. Bound both queues independently.
mutable struct FrameQueue{I,W}
    io::I
    ws::W
    mode::Symbol
    depth::Int
    origin::Float64
    crc::UInt32
    total::Int
    matching::Vector{Tuple{StreamFrame,Task}}
    packing::Vector{Tuple{StreamFrame,Task}}
end

function advance!(q,frame)
    start = q.origin
    if q.ws.encoder.model.options isa JointConfig{:endpoint}
        q.origin = last(frame.values)
    else
        # Preserve the serial order of addition across every frame boundary.
        value = start
        for inc in frame.values
            value += inc
        end
        isfinite(value) || throw(ArgumentError("reconstruction overflow"))
        q.origin = value
    end
    return start
end

function commit_frame!(q,frame,payload)
    q.crc,bytes = write_payload(q.io,payload,q.crc)
    q.total = Base.Checked.checked_add(q.total,bytes)
    empty!(frame.widths)
    empty!(frame.values)
    return frame
end

function commit_next!(q)
    frame,task = popfirst!(q.packing)
    return commit_frame!(q,frame,fetch(task)::Tuple{Vector{UInt8},Bool})
end

function pack_next!(q)
    frame,task = popfirst!(q.matching)
    fetch(task)
    start = advance!(q,frame)
    work = Threads.@spawn pack_frame(frame,q.ws,start,q.mode)
    push!(q.packing,(frame,work))
end

function submit!(q,frame)
    if q.depth==1
        match_frame!(frame,q.ws)
        return commit_frame!(q,frame,pack_frame(frame,q.ws,advance!(q,frame),q.mode))
    end
    task = Threads.@spawn match_frame!(frame,q.ws)
    push!(q.matching,(frame,task))
    length(q.matching)>=q.depth && pack_next!(q)
    return length(q.packing)>=q.depth ? commit_next!(q) : StreamFrame()
end

function write_continuous(io,ws,samples,target,mode,crc,total,jobs,max_pending,segmentation)
    state = iterate(samples)
    isnothing(state) && throw(ArgumentError("empty series"))
    origin = Float64(first(state))
    q = FrameQueue(io,ws,mode,min(jobs,Threads.nthreads()),origin,crc,total,
                   Tuple{StreamFrame,Task}[],Tuple{StreamFrame,Task}[])
    try
        segment_stream!(q,samples,state,target,max_pending,segmentation)
        while !isempty(q.matching)
            pack_next!(q)
            length(q.packing)>=q.depth && commit_next!(q)
        end
        while !isempty(q.packing)
            commit_next!(q)
        end
        return q.crc,q.total
    finally
        # A failed input iterator or short write must not leave workers using ws.
        for queue in (q.matching,q.packing), (_,task) in queue
            wait(task)
        end
    end
end

function segment_stream!(q,samples,state,target,max_pending,segmentation)
    cfg = q.ws.encoder.model.options
    endpoint = cfg isa JointConfig{:endpoint}
    limit = cfg.max_len == -1 ? typemax(Int) : cfg.max_len
    pending = Float64[]
    plan = UInt16[]
    frame = StreamFrame()
    intervals = 0
    base = min(target+1,max_pending,65537)
    nextcheck = base
    sizehint!(pending,samples isa AbstractVector ? min(length(samples),base) : base)
    while true
        v,token = state
        sample = Float64(v)
        isfinite(sample) || throw(ArgumentError("continuous input must be finite"))
        push!(pending,sample)
        state = iterate(samples,token)
        final = isnothing(state)
        !final && length(pending)<nextcheck && continue
        n = length(pending)
        # A growing unresolved tail has already defeated the speculative cap.
        parallel = q.depth>1 && limit>1 && 2<=n<=65537 &&
            (segmentation===:parallel || (segmentation===:auto && n>Compress.PARALLEL_MIN &&
                                          !Compress.long_runs(pending,cfg.tol,limit)))
        if parallel
            Compress.plan_segments!(plan,pending,cfg.tol,limit,q.depth,final)
        end
        a = 1
        while a<n
            width = parallel ? Int(plan[a]) : 0
            if width==0
                width,inc,err,accepted = Compress.segment_candidate(pending,a,n,cfg.tol,limit)
                if !final && accepted<limit && a+accepted==n
                    break
                end
                isfinite(inc) && isfinite(err) || throw(ArgumentError("segment overflow"))
            else
                inc = pending[a+width]-pending[a]
            end
            a += width
            push!(frame.values,endpoint ? pending[a] : inc)
            push!(frame.widths,width)
            intervals += width
            if intervals >= target || (final && a==length(pending))
                frame = submit!(q,frame)
                intervals = 0
            end
        end
        if final
            length(pending)>=2 || throw(ArgumentError("need at least two samples"))
            return nothing
        end
        left = length(pending)-a+1
        left<max_pending || throw(ArgumentError("unfinished segment exceeds max_pending"))
        a>1 && copyto!(pending,1,pending,a,left)
        resize!(pending,left)
        nextcheck = min(max_pending,max(base,min(2left,limit==typemax(Int) ? limit : limit+1)))
    end
end

"""
    compress_stream(io, model_or_workspace, source; block_size=nothing,
                    entropy=:auto, exact_lengths=true, n_jobs=1, continuous=false, max_pending=typemax(Int),
                    segmentation=:auto)

Write an ABS1 stream and return its byte count. Pass a vector (blocks of 65536 samples), a matrix (64 rows), or an iterator yielding complete dense blocks. A final single sample joins the previous block. Segmentation restarts at each block by default. Set continuous=true for an ABS2 stream of finite samples with exact durations and uninterrupted segmentation across blocks. In continuous mode, n_jobs controls parallel segmentation, lookup and packing. Use segmentation=:serial to keep the greedy scan serial while parallelizing frame processing. max_pending limits the number of raw samples held for segment decisions. If more are required, encoding fails without splitting the segment.
"""
function compress_stream(io::IO,model,source;block_size::Union{Nothing,Int}=nothing,
                         entropy=:auto,exact_lengths::Bool=true,n_jobs=1,continuous::Bool=false,
                         max_pending::Int=typemax(Int),segmentation=:auto)
    segmentation in (:auto,:serial,:parallel) && (continuous || segmentation===:auto) ||
        throw(ArgumentError("choose :auto, :serial or :parallel for continuous segmentation"))
    isnothing(block_size) || 0 < block_size <= typemax(Int32) || throw(ArgumentError("invalid block_size"))
    max_pending>=2 && (continuous || max_pending==typemax(Int)) ||
        throw(ArgumentError("max_pending requires continuous mode and at least two samples"))
    ws = model isa CodecWorkspace ? model : CodecWorkspace(model)
    if continuous
        jobs = workers(n_jobs)
        exact_lengths && ws.policy !== :gpu ||
            throw(ArgumentError("continuous mode needs exact lengths and a CPU workspace"))
        ws.last = :cpu
    end
    blocks = continuous ? continuous_samples(source) : stream_blocks(source,block_size)
    m = ws.encoder.model
    tmp = IOBuffer()
    write_header(tmp,m,(),0,exact_lengths,true)
    write(io,continuous ? "ABS2" : "ABS1")
    crc,nbytes = write_frame(io,take!(tmp),entropy,UInt32(continuous))
    total = nbytes+4
    lookup = ws.book.hashmap
    if continuous
        crc,total = write_continuous(io,ws,blocks,something(block_size,65536),entropy,crc,total,jobs,max_pending,segmentation)
    else
        for block in blocks
            block isa AbstractArray || throw(ArgumentError("expected an array per block"))
            batch,_ = transform!(ws,block;n_jobs,exact_lengths)
            crc,nbytes = write_frame(io,batch_bytes(tmp,batch,lookup),entropy,crc)
            total = Base.Checked.checked_add(total,nbytes)
        end
    end
    putle(io,UInt32(0))
    putle(io,crc)
    return total+8
end
compress_stream(path::AbstractString,model,source;kw...) =
    open(io->compress_stream(io,model,source;kw...),path,"w")

function read_frame(io,previous,limit)
    tag = getle(io,UInt32)
    if iszero(tag)
        require_archive(getle(io,UInt32)==previous)
        return nothing,previous
    end
    len = Int(tag & 0x7fffffff)
    require_archive(0 < len <= limit)
    data = read(io,len)
    require_archive(length(data)==len)
    crc = crc32c(data,previous ⊻ tag)
    require_archive(getle(io,UInt32)==crc)
    raw = tag & 0x80000000 == 0 ? data : unhuffman(IOBuffer(data),limit)
    return IOBuffer(raw),crc
end

function read_block(io,m,chars,book,exact,limit)
    rank = Int(read(io,UInt8))
    require_archive(1<=rank<=32)
    shape = ntuple(_->Int(getle(io,UInt64)),rank)
    n = Int(getle(io,UInt32))
    rows,starts,durations = read_rows(io,n,chars,exact,book,limit,idtype(length(chars)),true)
    require_archive(eof(io))
    b = EncodedBatch(rows,starts,shape,m.options.last_dim,durations)
    checked_layout(b,limit)
    return b
end

function stream_header(io,limit)
    magic = read(io,4)
    continuous = magic == codeunits("ABS2")
    require_archive(continuous || magic==codeunits("ABS1"))
    header,crc = read_frame(io,UInt32(continuous),limit)
    require_archive(!isnothing(header))
    m,book,chars,shape,n,exact,packed = read_header(header)
    require_archive(eof(header) && packed && n==0 && isempty(shape))
    require_archive(!continuous || exact)
    return m,book,chars,exact,crc,continuous
end

function check_stream(f)
    try
        return f()
    catch e
        e isa Union{EOFError,InexactError,OverflowError} || rethrow()
        throw(ArgumentError("truncated or invalid stream"))
    end
end

"""
    decompress_stream(consume, io; max_bytes=256*1024^2, max_samples=50_000_000, n_jobs=1)

Read one ABS1 or ABS2 stream. Shared boundaries in ABS2 are emitted once. Deliver an independent dense array to consume after each verified block and return the block count. Limits apply per frame, including entropy expansion. Already delivered blocks survive a later error.
"""
function decompress_stream(consume,io::IO;max_bytes::Int=256*1024^2,
                           max_samples::Int=50_000_000,n_jobs=1)
    require_archive(max_bytes>0 && max_samples>0)
    jobs = workers(n_jobs)
    m,book,chars,exact,crc,continuous = check_stream(()->stream_header(io,max_bytes))
    ws = CodecWorkspace(m)
    count = 0
    boundary = 0.0
    while true
        frame,crc = check_stream(()->read_frame(io,crc,max_bytes))
        if isnothing(frame)
            require_archive(!continuous || count>0)
            return count
        end
        b = check_stream(()->read_block(frame,m,chars,book,exact,max_samples))
        output = Array{Float64}(undef,b.shape)
        inverse_transform!(output,ws,b;n_jobs=jobs)
        if continuous
            require_archive(ndims(output)==1 && length(b)==1 && (count==0 || first(output)==boundary))
            boundary = last(output)
            count>0 && popfirst!(output)
        end
        consume(output)
        count += 1
    end
end
decompress_stream(consume,path::AbstractString;kw...) =
    open(io->decompress_stream(consume,io;kw...),path)
