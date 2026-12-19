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

"""
    compress_stream(io, model_or_workspace, source; block_size=nothing,
                    entropy=:auto, exact_lengths=true, n_jobs=1)

Write an ABS1 stream and return its byte count. Pass a vector (blocks of 65536 samples), a matrix (64 rows), or an iterator yielding complete dense blocks. A final single sample joins the previous block. Segmentation restarts at each block. Provide a fitted model, prepared encoder or reusable workspace.
"""
function compress_stream(io::IO,model,source;block_size::Union{Nothing,Int}=nothing,
                         entropy=:auto,exact_lengths::Bool=true,n_jobs=1)
    isnothing(block_size) || 0 < block_size <= typemax(Int32) || throw(ArgumentError("invalid block_size"))
    ws = model isa CodecWorkspace ? model : CodecWorkspace(model)
    blocks = stream_blocks(source,block_size)
    m = ws.encoder.model
    tmp = IOBuffer()
    write_header(tmp,m,(),0,exact_lengths,true)
    write(io,"ABS1")
    crc,nbytes = write_frame(io,take!(tmp),entropy,UInt32(0))
    total = nbytes+4
    lookup = ws.book.hashmap
    for block in blocks
        block isa AbstractArray || throw(ArgumentError("expected an array per block"))
        batch,_ = transform!(ws,block;n_jobs,exact_lengths)
        require_archive(1 <= length(batch.shape) <= 32)
        write(tmp,UInt8(length(batch.shape)))
        for d in batch.shape
            putle(tmp,UInt64(d))
        end
        putle(tmp,UInt32(length(batch)))
        write_rows(tmp,batch,lookup,idtype(length(lookup)),true)
        crc,nbytes = write_frame(io,take!(tmp),entropy,crc)
        total = Base.Checked.checked_add(total,nbytes)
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
    require_archive(read(io,4)==codeunits("ABS1"))
    header,crc = read_frame(io,UInt32(0),limit)
    require_archive(!isnothing(header))
    m,book,chars,shape,n,exact,packed = read_header(header)
    require_archive(eof(header) && packed && n==0 && isempty(shape))
    return m,book,chars,exact,crc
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

Read one ABS1 stream. Deliver an independent dense array to consume after each verified block and return the block count. Limits apply per frame, including entropy expansion. Already delivered blocks survive a later error.
"""
function decompress_stream(consume,io::IO;max_bytes::Int=256*1024^2,
                           max_samples::Int=50_000_000,n_jobs=1)
    require_archive(max_bytes>0 && max_samples>0)
    jobs = workers(n_jobs)
    m,book,chars,exact,crc = check_stream(()->stream_header(io,max_bytes))
    ws = CodecWorkspace(m)
    count = 0
    while true
        frame,crc = check_stream(()->read_frame(io,crc,max_bytes))
        isnothing(frame) && return count
        b = check_stream(()->read_block(frame,m,chars,book,exact,max_samples))
        output = Array{Float64}(undef,b.shape)
        inverse_transform!(output,ws,b;n_jobs=jobs)
        consume(output)
        count += 1
    end
end
decompress_stream(consume,path::AbstractString;kw...) =
    open(io->decompress_stream(consume,io;kw...),path)
