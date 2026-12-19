# ABJ1 is an explicitly little-endian data format, independent of Julia Serialization.
using CRC32c: crc32c

const FILL_CODES = (:error,:zero,:mean,:median,:ffill,:bfill)
putle(io,x) = write(io,htol(x))
getle(io,T) = ltoh(read(io,T))
require_archive(ok) = ok || throw(ArgumentError("invalid or inconsistent ABJ1 archive"))
idtype(k) = k <= 256 ? UInt8 : k <= 65536 ? UInt16 : UInt32

function write_column(io,q)
    write(io,UInt8(q.bits))
    putle(io,q.scale)
    putle(io,q.offset)
    for code in q.codes
        putle(io,code)
    end
end

function read_column(io,k)
    bits = checkbits(Int(read(io,UInt8)))
    scale,offset = getle(io,Float64),getle(io,Float64)
    T = bits <= 8 ? Int8 : bits <= 16 ? Int16 : Int32
    require_archive(isfinite(scale) && scale >= 0 && isfinite(offset) && k*sizeof(T) <= bytesavailable(io))
    codes = [getle(io,T) for _ in 1:k]
    bound = Int64(1) << (bits-1)
    require_archive(all(x -> -bound <= x < bound,codes))
    return QuantizedColumn(codes,scale,offset,bits)
end

function checked_layout(b,limit)
    n = length(b)
    require_archive(n > 0 && length(b.starts)==n && all(isfinite,b.starts))
    require_archive(length(b.shape) <= 32)
    count = 1
    for d in b.shape
        require_archive(0 < d <= limit ÷ count)
        count *= d
    end
    if length(b.shape) >= 2
        width = b.last_dim ? last(b.shape) : count ÷ first(b.shape)
        require_archive(width >= 2 && count ÷ width == n)
    end
    if !isnothing(b.durations)
        require_archive(length(b.durations)==n)
        samples = 0
        for i in 1:n
            row = b.durations[i]
            require_archive(length(row)==length(b[i]) && all(>(0),row))
            points = foldl(Base.Checked.checked_add,row;init=1)
            samples = Base.Checked.checked_add(samples,points)
            length(b.shape) >= 2 && require_archive(points == count ÷ n)
        end
        require_archive(isempty(b.shape) || samples == count)
    end
end

function archive_bytes(b,m)
    checked_layout(b,typemax(Int))
    cfg,q = m.options,m.parameters
    require_archive(b.last_dim == cfg.last_dim && all(!isempty,b.rows))
    io = IOBuffer()
    kind = cfg isa JointConfig{:joint} ? 1 : cfg isa JointConfig{:quantized} ? 2 : 3
    flags = Int(b.last_dim) + 2*Int(cfg.trim_method==:pad) + 4*Int(!isnothing(b.durations))
    write(io,"ABJ1",UInt8(kind),UInt8(flags),UInt8(length(b.shape)),UInt8(findfirst(==(cfg.fillm),FILL_CODES)))
    for d in b.shape
        putle(io,UInt64(d))
    end
    putle(io,cfg.tol)
    putle(io,something(m.alpha,-1.0))
    putle(io,Int64(cfg.max_len))
    putle(io,Int64(something(cfg.partition,0)))
    putle(io,Float64(something(cfg.partition_rate,0.0)))
    chars = ordered_chars(q)
    k = length(chars)
    putle(io,UInt32(k))
    putle(io,UInt32(length(b)))
    for c in chars
        putle(io,UInt32(c))
    end
    if q isa PackedBook
        write_column(io,q.lengths)
        write_column(io,q.values)
    else
        for v in q.centers
            putle(io,v)
        end
    end
    write_rows(io,b,q.hashmap,idtype(k))
    data = take!(io)
    return append!(data,reinterpret(UInt8,[htol(crc32c(data))]))
end

function write_rows(io,b,lookup,::Type{T}) where T
    for i in eachindex(b)
        putle(io,b.starts[i])
        putle(io,UInt32(length(b[i])))
        for c in b[i]
            id = get(lookup,c,0)
            require_archive(id > 0)
            putle(io,T(id-1))
        end
        if !isnothing(b.durations)
            for w in b.durations[i]
                while w >= 128
                    write(io,UInt8((w & 127) | 128))
                    w >>= 7
                end
                write(io,UInt8(w))
            end
        end
    end
end

"""Write a self-contained ABJ1 joint batch to an IO or file. Return the actual byte count."""
function save_archive(dest,b::EncodedBatch,m::Fitted)
    bytes = archive_bytes(b,m)
    return write(dest,bytes)
end
save_archive(dest,b::EncodedBatch,enc::PreparedEncoder) = save_archive(dest,b,enc.model)

function read_width(io)
    value = 0
    for shift in 0:7:(8sizeof(Int)-8)
        x = read(io,UInt8)
        value |= Int(x & 0x7f) << shift
        if x < 128
            require_archive(value > 0 && (shift==0 || x != 0))
            return value
        end
    end
    throw(ArgumentError("invalid segment duration"))
end

function read_rows(io,n,chars,exact,book,limit,::Type{T}) where T
    require_archive(0 < n <= bytesavailable(io) ÷ 13 && n <= limit ÷ 2)
    rows = Vector{Vector{Char}}(undef,n)
    starts = Vector{Float64}(undef,n)
    durations = exact ? Vector{Vector{Int}}(undef,n) : nothing
    remaining = limit
    for i in 1:n
        starts[i] = getle(io,Float64)
        count = Int(getle(io,UInt32))
        require_archive(0 < count <= bytesavailable(io) ÷ sizeof(T) && count < remaining)
        row = Vector{Char}(undef,count)
        total = 0.0
        for j in 1:count
            id = Int(getle(io,T))+1
            require_archive(1 <= id <= length(chars))
            row[j] = chars[id]
            total += book.centers[id,1]
        end
        rows[i] = row
        if exact
            durations[i] = [read_width(io) for _ in 1:count]
            for w in durations[i]
                require_archive(w < remaining)
                remaining -= w
            end
        else
            require_archive(total+0.5 < remaining)
            remaining -= floor(Int,total+0.5)
        end
        remaining -= 1
    end
    return rows,starts,durations
end

function parse_archive(io,limit)
    require_archive(read(io,4)==codeunits("ABJ1"))
    kind,flags,rank,fillcode = (Int(read(io,UInt8)) for _ in 1:4)
    require_archive(kind in 1:3 && flags <= 7 && rank <= 32 && fillcode in eachindex(FILL_CODES))
    shape = Tuple(Int(getle(io,UInt64)) for _ in 1:rank)
    tol,alpha = getle(io,Float64),getle(io,Float64)
    max_len,partition,rate = getle(io,Int64),getle(io,Int64),getle(io,Float64)
    k,n = Int(getle(io,UInt32)),Int(getle(io,UInt32))
    require_archive(0 < k <= min(0x110000,bytesavailable(io)÷4))
    chars = [Char(getle(io,UInt32)) for _ in 1:k]
    require_archive(all(isvalid,chars) && allunique(chars))
    lookup = Dict(c=>i for (i,c) in enumerate(chars))
    if kind == 1
        require_archive(16k <= bytesavailable(io))
        q = Model([getle(io,Float64) for _ in 1:k, _ in 1:2],lookup)
        lb,vb = 8,16
    else
        q = PackedBook(read_column(io,k),read_column(io,k),lookup)
        lb,vb = q.lengths.bits,q.values.bits
        require_archive(all(>=(1-1e-10),dequantize(q.lengths)))
    end
    book = unpack(q)
    require_archive(all(isfinite,book.centers) && all(>=(1),view(book.centers,:,1)))
    alg = (JABBA,QABBA,XABBA)[kind]
    a = alpha == -1 ? nothing : alpha
    cfg = alg(;tol,alpha=a,max_len,fillna=FILL_CODES[fillcode],last_dim=isodd(flags),
              trim_method=flags & 2 == 0 ? :keep_ends : :pad,
              partition=partition==0 ? nothing : partition,
              partition_rate=rate==0 ? nothing : rate,bits_for_len=lb,bits_for_inc=vb)
    rows,starts,durations = read_rows(io,n,chars,flags & 4 != 0,book,limit,idtype(k))
    require_archive(eof(io))
    batch = EncodedBatch(rows,starts,shape,cfg.last_dim,durations)
    checked_layout(batch,limit)
    return batch,Fitted(cfg,q,a)
end

"""Read (batch, fitted) from an ABJ1 archive. Validate checksum and size limits before decoding."""
function load_archive(io::IO; max_bytes::Int=256*1024^2, max_samples::Int=50_000_000)
    require_archive(0 < max_bytes < typemax(Int) && max_samples > 0)
    bytes = read(io,max_bytes+1)
    require_archive(8 <= length(bytes) <= max_bytes)
    expected = ltoh(only(reinterpret(UInt32,bytes[end-3:end])))
    resize!(bytes,length(bytes)-4)
    require_archive(crc32c(bytes)==expected)
    try
        return parse_archive(IOBuffer(bytes),max_samples)
    catch e
        e isa Union{EOFError,InexactError,OverflowError} || rethrow()
        throw(ArgumentError("invalid ABJ1 field or truncated data"))
    end
end
load_archive(path::AbstractString; kwargs...) = open(io -> load_archive(io;kwargs...),path)
