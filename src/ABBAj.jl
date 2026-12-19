module ABBAj
include("Parallel.jl")
include("Compress.jl")
include("Reconstruction.jl")
include("Digitization.jl")
using .Compress, .Digitization, .Reconstruction
using Statistics: mean, std

include("Codebook.jl")
include("Quantization.jl")
include("Nearest.jl")
include("Joint.jl")
include("BatchDecode.jl")
include("Utilities.jl")
include("JointCodebook.jl")
include("Archive.jl")
include("Datasets.jl")
include("Workspace.jl")
include("Streams.jl")
export compress_stream, decompress_stream

export CodecWorkspace, transform!, inverse_transform!, reconstruct!, execution_path

export compute_storage, symbol_counts, wcss, get_patches, patched_reconstruction
export image_compress, image_decompress, general_compress, general_decompress
export PreparedEncoder, prepare_encoder, save_archive, load_archive, load_beef
export fastQABBA, fastXABBA
export JABBA, QABBA, XABBA, fastABBA, Fitted, EncodedBatch, fit, transform, centers
export QuantizedColumn, quantize_values, dequantize
export codebook_dict, codebook_from_dict, save_codebook, load_codebook

"""Write a codebook to an IO stream or JSON file. Requires using JSON."""
function save_codebook end

"""Load a codebook from an IO stream or JSON file. Requires using JSON."""
function load_codebook end
export fit_transform, inverse_transform, standard_data, load_sample
export compress, digitize, inverse_digitize, quantize, inverse_compress, fillna, Model

"""
    fit_transform(x, k, tol=0.5, nthreads=Threads.nthreads(), max_len=typemax(Int))
    fit_transform(x; tol=0.1, alpha=0.5, sorting="2-norm", scl=1, max_len=-1,
                  fillm=:bfill, alphabet_set=0)

Return (symbols, model). Positional k uses up to k clusters on a standardized signal. The keyword-only fABBA path uses raw samples and groups scaled pieces. Both models store increments in original units. Save the first sample separately.
"""
function fit_transform(series::AbstractVector, k::Int, tol=0.5,
                       nthreads::Int=Threads.nthreads(), max_len=typemax(Int))
    x, _, scale = standard_data(series)
    pieces = compress(x, tol, max_len)
    symbols, model = digitization_k(pieces, k, nthreads)
    model.centers[:,2] .*= scale
    return symbols, model
end

function fit_transform(series::AbstractVector; tol=0.1, alpha=0.5, sorting="2-norm",
                       scl=1, max_len=-1, fillm=:bfill, alphabet_set=0,
                       partition=nothing, partition_rate=nothing, n_jobs=1)
    pieces = compress(series; tol, max_len, fillm, partition, partition_rate, n_jobs)
    return digitize(pieces; alpha, sorting, scl, alphabet_set)
end

"""Decode a string or character vector from the first sample in original units."""
function inverse_transform(symbols, model::Model, start::Real=0.0)
    if symbols isa Union{AbstractString,AbstractVector{Char}}
        isfinite(Float64(start)) || throw(ArgumentError("start must be finite"))
        return decode_row(symbols,model,start,false,true)
    end
    return inverse_compress(quantize(inverse_digitize(symbols, model)), start)
end

"""Return standardized samples, sample mean and effective scale (one for constant signals)."""
function standard_data(series::AbstractVector)
    length(series) >= 2 || throw(ArgumentError("need at least two samples"))
    x = fillna(series, :error)
    mu = mean(x)
    scale = std(x; mean=mu)
    isfinite(mu) && isfinite(scale) || throw(ArgumentError("nonfinite mean or scale"))
    iszero(scale) && (scale = 1.0)
    return (x .- mu) ./ scale, mu, scale
end

"""Generate a sinusoidal sample for the examples."""
load_sample(len::Int=1000, freq::Real=20.0) = [sin(i * (1/freq)) for i in 0:len-1]
end
