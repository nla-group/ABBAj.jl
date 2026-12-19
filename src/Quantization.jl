"""Signed integer codes and the affine map value = scale * code + offset."""
struct QuantizedColumn{T<:Signed}
    codes::Vector{T}
    scale::Float64
    offset::Float64
    bits::Int
end

struct PackedBook{L<:Signed,V<:Signed}
    lengths::QuantizedColumn{L}
    values::QuantizedColumn{V}
    hashmap::Dict{Char,Int}
end

function checkbits(bits)
    bits isa Integer && !(bits isa Bool) && 2 <= bits <= 32 ||
        throw(ArgumentError("bit width must be an integer in 2:32"))
    return Int(bits)
end

"""Quantize a finite vector using a signed affine grid of 2 to 32 bits."""
function quantize_values(x::AbstractVector; bits=8)
    b = checkbits(bits)
    !isempty(x) && all(v -> v isa Real && isfinite(Float64(v)), x) || throw(ArgumentError("expected finite values"))
    T = b <= 8 ? Int8 : b <= 16 ? Int16 : Int32
    return pack_values(T, x, b)
end

function pack_values(::Type{T}, x, b) where T
    lo, hi = Float64.(extrema(x))
    qlo = -(Int64(1) << (b-1))
    qhi = -qlo-1
    # Constant coordinates, especially unit lengths, need no division.
    lo == hi && return QuantizedColumn(zeros(T,length(x)), 0.0, lo, b)
    scale = (hi-lo)/(qhi-qlo)
    isfinite(scale) && scale > 0 || throw(ArgumentError("unrepresentable quantization range"))
    offset = lo - qlo*scale
    codes = T[clamp(round((v-offset)/scale),qlo,qhi) for v in x]
    return QuantizedColumn(codes,scale,offset,b)
end

"""Decode a quantized coordinate vector into independent Float64 values."""
dequantize(q::QuantizedColumn) = q.scale .* q.codes .+ q.offset

function pack_book(book, lbits, vbits)
    return PackedBook(quantize_values(view(book.centers,:,1); bits=lbits),
                      quantize_values(view(book.centers,:,2); bits=vbits), book.hashmap)
end

unpack(book::Model) = book
function unpack(q::PackedBook)
    p = Matrix{Float64}(undef, length(q.lengths.codes), 2)
    for (i,code) in enumerate(q.lengths.codes)
        p[i,1] = max(1.0, q.lengths.scale*code + q.lengths.offset)
        p[i,2] = q.values.scale*q.values.codes[i] + q.values.offset
    end
    return Model(p, q.hashmap)
end
