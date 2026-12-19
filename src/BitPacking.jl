# Each ABJ2 stream starts on a byte boundary. Digits are least-significant
# bit first, with zero padding at the end. At most 7 + 32 bits are live.
packed_size(n,bits) = cld(Base.Checked.checked_mul(n,bits),8)
label_bits(k) = max(1,ndigits(k-1;base=2))

function pack_stream(io,values,bits)
    require_archive(1 <= bits <= 32)
    mask = (UInt64(1) << bits)-1
    buf = UInt64(0)
    used = 0
    for v in values
        buf |= ((v % UInt64) & mask) << used
        used += bits
        while used >= 8
            write(io,buf % UInt8)
            buf >>= 8
            used -= 8
        end
    end
    used > 0 && write(io,UInt8(buf))
    return nothing
end

function unpack_stream!(decode,io,dest,bits)
    require_archive(1 <= bits <= 32 && packed_size(length(dest),bits) <= bytesavailable(io))
    mask = (UInt64(1) << bits)-1
    buf = UInt64(0)
    used = 0
    for i in eachindex(dest)
        while used < bits
            buf |= UInt64(read(io,UInt8)) << used
            used += 8
        end
        dest[i] = decode(buf & mask)
        buf >>= bits
        used -= bits
    end
    require_archive(iszero(buf))
    return dest
end

function unpack_signed(io,k,bits,::Type{T}) where T
    sign = UInt64(1) << (bits-1)
    return unpack_stream!(io,Vector{T}(undef,k),bits) do raw
        Int64(raw ⊻ sign)-Int64(sign)
    end
end

# Fixed widths usually win for short, regular segments. A zero tag selects
# unsigned LEB128 for outliers and widths outside the 32-bit packing range.
function duration_bits(widths)
    bits = ndigits(maximum(widths);base=2)
    bits <= 8 && return bits
    bits > 32 && return 0
    varbytes = sum(w -> cld(ndigits(w;base=2),7),widths)
    return packed_size(length(widths),bits) <= varbytes ? bits : 0
end

function write_durations(io,widths,packed)
    if packed
        bits = duration_bits(widths)
        write(io,UInt8(bits))
        bits > 0 && return pack_stream(io,widths,bits)
    end
    for w in widths
        while w >= 128
            write(io,UInt8((w & 127) | 128))
            w >>= 7
        end
        write(io,UInt8(w))
    end
    return nothing
end

function read_durations(io,count,packed)
    bits = packed ? Int(read(io,UInt8)) : 0
    if bits == 0
        require_archive(count <= bytesavailable(io))
        return [read_width(io) for _ in 1:count]
    end
    require_archive(bits <= 32 && packed_size(count,bits) <= bytesavailable(io))
    return unpack_stream!(Int,io,Vector{Int}(undef,count),bits)
end
