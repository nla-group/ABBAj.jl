# ABS1 uses a shared ABJ2 header and length-delimited frames. CRCs chain
# the header and all frames so that removing or reordering a block is detected.
function write_frame(io,raw,entropy,previous)
    payload = entropy_payload(raw,entropy,0)
    data = isnothing(payload) ? raw : payload
    require_archive(0 < length(data) <= typemax(Int32))
    tag = UInt32(length(data)) | (isnothing(payload) ? UInt32(0) : 0x80000000)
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

function write_batch_frame(io,tmp,b,lookup,mode,crc)
    require_archive(1 <= length(b.shape) <= 32)
    write(tmp,UInt8(length(b.shape)))
    for d in b.shape
        putle(tmp,UInt64(d))
    end
    putle(tmp,UInt32(length(b)))
    write_rows(tmp,b,lookup,idtype(length(lookup)),true)
    return write_frame(io,take!(tmp),mode,crc)
end

continuous_samples(x::AbstractVector{<:Real}) = x
continuous_samples(x::AbstractMatrix) = throw(ArgumentError("continuous mode requires one series"))
function continuous_samples(blocks)
    return Iterators.flatten((block isa AbstractVector{<:Real} ? block :
        throw(ArgumentError("expected vectors of real samples")) for block in blocks))
end

# ABS2 carries the reconstructed endpoint into the following frame. Its
# first sample is shared, so readers emit that boundary only once.
function write_continuous(io,tmp,ws,samples,target,mode,crc,total)
    cfg = ws.encoder.model.options
    endpoint = cfg isa JointConfig{:endpoint}
    limit = cfg.max_len == -1 ? typemax(Int) : cfg.max_len
    pending = Float64[]
    chars,widths = Char[],Int[]
    sizehint!(pending,min(target+1,65537))
    intervals = 0
    nextcheck = target+1
    state = iterate(samples)
    isnothing(state) && throw(ArgumentError("empty series"))
    origin = value = Float64(first(state))
    while true
        if !isnothing(state)
            v,token = state
            sample = Float64(v)
            isfinite(sample) || throw(ArgumentError("continuous input must be finite"))
            push!(pending,sample)
            state = iterate(samples,token)
            !isnothing(state) && length(pending)<nextcheck && continue
        end
        final = isnothing(state)
        a = 1
        while a < length(pending)
            width,inc,err,accepted = Compress.segment_candidate(pending,a,length(pending),cfg.tol,limit)
            # Only a failed candidate, the configured cap, or EOF closes a
            # segment. A residual correction at a buffer edge is provisional.
            if !final && accepted < limit && a+accepted==length(pending)
                break
            end
            isfinite(inc) && isfinite(err) || throw(ArgumentError("segment overflow"))
            a += width
            id = nearest_id(Float64(width),endpoint ? pending[a] : inc,ws.encoder.index)
            push!(chars,ws.encoder.chars[id])
            push!(widths,width)
            intervals += width
            v = ws.book.centers[id,2]
            value = endpoint ? v : value+v
            isfinite(value) || throw(ArgumentError("reconstruction overflow"))
            if intervals >= target || (final && a==length(pending))
                batch = EncodedBatch([chars],[origin],(intervals+1,),cfg.last_dim,[widths])
                crc,bytes = write_batch_frame(io,tmp,batch,ws.book.hashmap,mode,crc)
                total = Base.Checked.checked_add(total,bytes)
                empty!(chars)
                empty!(widths)
                origin,intervals = value,0
            end
        end
        if final
            length(pending)>=2 || throw(ArgumentError("need at least two samples"))
            return crc,total
        end
        left = length(pending)-a+1
        a>1 && copyto!(pending,1,pending,a,left)
        resize!(pending,left)
        # Geometric growth bounds rescanning cost for long linear stretches.
        nextcheck = max(target+1,min(2left,limit==typemax(Int) ? limit : limit+1))
    end
end

"""
    compress_stream(io, model_or_workspace, source; block_size=nothing,
                    entropy=:auto, exact_lengths=true, n_jobs=1, continuous=false)

Write an ABS1 stream and return its byte count. Pass a vector (blocks of 65536 samples), a matrix (64 rows), or an iterator yielding complete dense blocks. A final single sample joins the previous block. Segmentation restarts at each block by default. Set continuous=true for an ABS2 stream of finite samples with exact durations and uninterrupted segmentation across blocks. Provide a fitted model, prepared encoder or reusable workspace.
"""
function compress_stream(io::IO,model,source;block_size::Union{Nothing,Int}=nothing,
                         entropy=:auto,exact_lengths::Bool=true,n_jobs=1,continuous::Bool=false)
    isnothing(block_size) || 0 < block_size <= typemax(Int32) || throw(ArgumentError("invalid block_size"))
    ws = model isa CodecWorkspace ? model : CodecWorkspace(model)
    if continuous
        exact_lengths && workers(n_jobs)==1 && ws.policy !== :gpu ||
            throw(ArgumentError("continuous mode needs exact lengths and one CPU worker"))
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
        crc,total = write_continuous(io,tmp,ws,blocks,something(block_size,65536),entropy,crc,total)
    else
        for block in blocks
            block isa AbstractArray || throw(ArgumentError("expected an array per block"))
            batch,_ = transform!(ws,block;n_jobs,exact_lengths)
            crc,nbytes = write_batch_frame(io,tmp,batch,lookup,entropy,crc)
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
