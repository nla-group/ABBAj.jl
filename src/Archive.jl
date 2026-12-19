# Explicit little-endian formats independent of Julia Serialization.
include("BitPacking.jl")
include("Huffman.jl")
using CRC32c: crc32c

const FILL_CODES = (:error,:zero,:mean,:median,:ffill,:bfill)
putle(io,x) = write(io,htol(x))
getle(io,T) = ltoh(read(io,T))
require_archive(ok) = ok || throw(ArgumentError("invalid or inconsistent ABJ archive"))
idtype(k) = k <= 256 ? UInt8 : k <= 65536 ? UInt16 : UInt32

function write_column(io,q,packed)
    write(io,UInt8(q.bits))
    putle(io,q.scale)
    putle(io,q.offset)
    if packed
        bound = Int64(1) << (q.bits-1)
        require_archive(all(c -> -bound <= c < bound,q.codes))
        return pack_stream(io,q.codes,q.bits)
    end
    for code in q.codes
        putle(io,code)
    end
end

function read_column(io,k,packed)
    bits = checkbits(Int(read(io,UInt8)))
    scale,offset = getle(io,Float64),getle(io,Float64)
    T = bits <= 8 ? Int8 : bits <= 16 ? Int16 : Int32
    need = packed ? packed_size(k,bits) : k*sizeof(T)
    require_archive(isfinite(scale) && scale >= 0 && isfinite(offset) && need <= bytesavailable(io))
    codes = packed ? unpack_signed(io,k,bits,T) : [getle(io,T) for _ in 1:k]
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

function write_header(io,m,shape,n,exact,packed)
    cfg,q = m.options,m.parameters
    kind = cfg isa JointConfig{:joint} ? 1 : cfg isa JointConfig{:quantized} ? 2 : 3
    flags = Int(cfg.last_dim) + 2*Int(cfg.trim_method==:pad) + 4*Int(exact)
    write(io,packed ? "ABJ2" : "ABJ1",UInt8(kind),UInt8(flags),UInt8(length(shape)),UInt8(findfirst(==(cfg.fillm),FILL_CODES)))
    for d in shape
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
    putle(io,UInt32(n))
    for c in chars
        putle(io,UInt32(c))
    end
    if q isa PackedBook
        write_column(io,q.lengths,packed)
        write_column(io,q.values,packed)
    else
        for v in q.centers
            putle(io,v)
        end
    end
end

function archive_bytes(b,m,packed)
    checked_layout(b,typemax(Int))
    require_archive(b.last_dim == m.options.last_dim && all(!isempty,b.rows))
    io = IOBuffer()
    write_header(io,m,b.shape,length(b),!isnothing(b.durations),packed)
    lookup = m.parameters.hashmap
    write_rows(io,b,lookup,idtype(length(lookup)),packed)
    data = take!(io)
    return append!(data,reinterpret(UInt8,[htol(crc32c(data))]))
end

function symbol_id(lookup,c)
    id = get(lookup,c,0)
    require_archive(1 <= id <= length(lookup))
    return id-1
end

function write_rows(io,b,lookup,::Type{T},packed) where T
    bits = label_bits(length(lookup))
    for i in eachindex(b)
        putle(io,b.starts[i])
        putle(io,UInt32(length(b[i])))
        if packed
            pack_stream(io,(symbol_id(lookup,c) for c in b[i]),bits)
        else
            for c in b[i]
                putle(io,T(symbol_id(lookup,c)))
            end
        end
        isnothing(b.durations) || write_durations(io,b.durations[i],packed)
    end
end

"""Write a joint batch to an IO or file and return its byte count. Use packed=true for ABJ2 or entropy=:huffman for ABJ3. With entropy=:auto choose the smaller of ABJ2 and ABJ3. The default writes compatible ABJ1."""
function save_archive(dest,b::EncodedBatch,m::Fitted;packed::Bool=false,entropy=:none)
    bytes = archive_bytes(b,m,packed || entropy !== :none)
    payload = entropy_payload(bytes,entropy,8)
    if !isnothing(payload)
        bytes = vcat(codeunits("ABJ3"),payload)
        append!(bytes,reinterpret(UInt8,[htol(crc32c(bytes))]))
    end
    return write(dest,bytes)
end
save_archive(dest,b::EncodedBatch,enc::PreparedEncoder;kwargs...) =
    save_archive(dest,b,enc.model;kwargs...)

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

# Accumulate duration while decoding IDs. A second pass over the symbols
# would require a dictionary lookup per sample in an approximate archive.
function read_labels!(io,row,bits,chars,centers)
    total = Ref(0.0)
    unpack_stream!(io,row,bits) do raw
        require_archive(raw < length(chars))
        id = Int(raw)+1
        total[] += centers[id,1]
        chars[id]
    end
    return total[]
end

function read_rows(io,n,chars,exact,book,limit,::Type{T},packed) where T
    bits = label_bits(length(chars))
    require_archive(0 < n <= bytesavailable(io) ÷ 13 && n <= limit ÷ 2)
    rows = Vector{Vector{Char}}(undef,n)
    starts = Vector{Float64}(undef,n)
    durations = exact ? Vector{Vector{Int}}(undef,n) : nothing
    remaining = limit
    for i in 1:n
        starts[i] = getle(io,Float64)
        count = Int(getle(io,UInt32))
        require_archive(0 < count < remaining)
        need = packed ? packed_size(count,bits) : Base.Checked.checked_mul(count,sizeof(T))
        require_archive(need <= bytesavailable(io))
        row = Vector{Char}(undef,count)
        total = 0.0
        if packed
            total = read_labels!(io,row,bits,chars,book.centers)
        else
            for j in 1:count
                id = Int(getle(io,T))+1
                require_archive(1 <= id <= length(chars))
                row[j] = chars[id]
                total += book.centers[id,1]
            end
        end
        rows[i] = row
        if exact
            durations[i] = read_durations(io,count,packed)
            for w in durations[i]
                require_archive(0 < w < remaining)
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

function read_header(io)
    magic = read(io,4)
    packed = magic == codeunits("ABJ2")
    require_archive(packed || magic == codeunits("ABJ1"))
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
        q = PackedBook(read_column(io,k,packed),read_column(io,k,packed),lookup)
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
    return Fitted(cfg,q,a),book,chars,shape,n,flags & 4 != 0,packed
end

function parse_archive(io,limit)
    m,book,chars,shape,n,exact,packed = read_header(io)
    rows,starts,durations = read_rows(io,n,chars,exact,book,limit,idtype(length(chars)),packed)
    require_archive(eof(io))
    batch = EncodedBatch(rows,starts,shape,m.options.last_dim,durations)
    checked_layout(batch,limit)
    return batch,m
end

startswith_bytes(data,s) = length(data)>=ncodeunits(s) && view(data,1:ncodeunits(s))==codeunits(s)

function verify_crc!(bytes)
    expected = ltoh(only(reinterpret(UInt32,bytes[end-3:end])))
    resize!(bytes,length(bytes)-4)
    require_archive(crc32c(bytes)==expected)
end

"""Read (batch, fitted) from an ABJ1, ABJ2 or ABJ3 archive. Validate checksum and size limits before decoding."""
function load_archive(io::IO; max_bytes::Int=256*1024^2, max_samples::Int=50_000_000)
    require_archive(0 < max_bytes < typemax(Int) && max_samples > 0)
    bytes = read(io,max_bytes+1)
    require_archive(8 <= length(bytes) <= max_bytes)
    verify_crc!(bytes)
    try
        if startswith_bytes(bytes,"ABJ3")
            bytes = unhuffman(seek(IOBuffer(bytes),4),max_bytes)
            require_archive(length(bytes)>=8 && startswith_bytes(bytes,"ABJ2"))
            verify_crc!(bytes)
        end
        return parse_archive(IOBuffer(bytes),max_samples)
    catch e
        e isa Union{EOFError,InexactError,OverflowError} || rethrow()
        throw(ArgumentError("invalid archive field or truncated data"))
    end
end
load_archive(path::AbstractString; kwargs...) = open(io -> load_archive(io;kwargs...),path)
