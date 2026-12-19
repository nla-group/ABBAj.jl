using Random: Xoshiro, randperm
using ParallelKMeans: kmeans

struct JointConfig{Mode,A}
    tol::Float64
    alpha::Union{Nothing,Float64}
    sorting::String
    scl::Float64
    max_len::Int
    init::Symbol
    k::Int
    r::Float64
    max_iter::Int
    random_state::Int
    eta::Float64
    fillm::Symbol
    alphabet::A
    partition::Union{Nothing,Int}
    partition_rate::Union{Nothing,Float64}
    last_dim::Bool
    trim_method::Symbol
    bits_for_len::Int
    bits_for_inc::Int
end

function config(::Val{M}; tol=0.2, alpha=nothing, sorting="norm", scl=1,
                max_len=-1, init=:agg, k=2, r=0.5, max_iter=10, random_state=2022,
                eta=3, auto_digitize=false, fillna=:ffill, alphabet_set=0,
                partition=nothing, partition_rate=nothing, last_dim=true,
                trim_method=:keep_ends, bits_for_len=8, bits_for_inc=16) where M
    for (v, name) in ((k,"k"), (max_iter,"max_iter"), (random_state,"random_state"))
        v isa Integer && !(v isa Bool) && v >= (name == "random_state" ? 0 : 1) ||
            throw(ArgumentError("invalid $name"))
    end
    max_len isa Integer && !(max_len isa Bool) && (max_len == -1 || max_len > 0) ||
        throw(ArgumentError("max_len must be -1 or positive"))
    partitions(1,partition,partition_rate,1)
    algorithm = Symbol(replace(String(init), "f-kmeans"=>"sampled"))
    algorithm in (:agg,:kmeans,:sampled) || throw(ArgumentError("unknown init"))
    String(sorting) in ("norm","pca","lexi","1-norm","2-norm") ||
        throw(ArgumentError("unknown sorting"))
    Symbol(trim_method) in (:keep_ends,:pad) || throw(ArgumentError("unknown trim method"))
    Compress.nonnegative(r,"r") > 0 && r <= 1 || throw(ArgumentError("r must be in (0,1]"))
    Compress.nonnegative(eta,"eta") > 0 || throw(ArgumentError("eta must be positive"))
    a = isnothing(alpha) ? nothing : Compress.nonnegative(alpha,"alpha")
    mode = Symbol(lowercase(String(fillna)))
    mode in (:ffill,:bfill,:mean,:median,:zero,:error) || throw(ArgumentError("unknown fill policy"))
    alphabet = alphabet_set isa AbstractVector ? copy(alphabet_set) : alphabet_set
    return JointConfig{M,typeof(alphabet)}(Compress.nonnegative(tol,"tol"),
        auto_digitize ? nothing : a, String(sorting), Compress.nonnegative(scl,"scl"),
        max_len, algorithm, k, r, max_iter, random_state, eta, mode, alphabet,
        partition, partition_rate, last_dim, Symbol(trim_method),
        checkbits(bits_for_len), checkbits(bits_for_inc))
end

"""Configure joint symbolic approximation using a shared length/increment codebook."""
JABBA(; kwargs...) = config(Val(:joint); kwargs...)

"""Configure JABBA with independently quantized lengths and increments."""
QABBA(; random_state=42, kwargs...) = config(Val(:quantized); random_state, kwargs...)

"""Configure quantized joint approximation using absolute segment endpoints."""
XABBA(; alpha=0.1, random_state=42, trim_method=:pad, kwargs...) =
    config(Val(:endpoint); alpha, random_state, trim_method, kwargs...)

"""Configure sampled k-means on scaled segments. Use fit_transform or fit."""
fastABBA(; kwargs...) = JABBA(; init=:sampled, kwargs...)

"""Fitted, reusable joint encoder. The codebook is independent of batch layout."""
struct Fitted{C,B}
    options::C
    parameters::B
    alpha::Union{Float64,Nothing}
end

"""Return a copy of the physical [length, increment or endpoint] centers."""
centers(m::Fitted) = copy(unpack(m.parameters).centers)
centers(m::Model) = copy(m.centers)

# Preserve training and test layouts separately. Indexing returns a symbol vector.
"""Rows of symbols, one starting value per row and the layout required for decoding."""
struct EncodedBatch{N} <: AbstractVector{Vector{Char}}
    rows::Vector{Vector{Char}}
    starts::Vector{Float64}
    shape::NTuple{N,Int}
    last_dim::Bool
end
Base.size(b::EncodedBatch) = size(b.rows)
Base.getindex(b::EncodedBatch, i::Int) = b.rows[i]
Base.IndexStyle(::Type{<:EncodedBatch}) = IndexLinear()

# Python flattens trailing axes in C order. Reversing the axes once gives Julia
# contiguous time series in columns and keeps the Python row order.
function split_input(x::AbstractArray, cfg, jobs)
    isempty(x) && throw(ArgumentError("empty batch"))
    Base.require_one_based_indexing(x)
    if ndims(x) == 1 && first(x) isa AbstractVector
        all(row -> row isa AbstractVector && length(row) >= 2, x) ||
            throw(ArgumentError("expected a batch of vectors with at least two samples each"))
        return x, ()
    elseif ndims(x) == 1
        n = length(x)
        n >= 2 || throw(ArgumentError("need at least two samples"))
        count = partitions(n÷2, cfg.partition, cfg.partition_rate, jobs)
        values = Compress.clean_row(x,cfg.fillm)
        width, extra = divrem(n,count)
        # np.array_split puts the extra samples in the first few chunks.
        edge(i) = width*i + min(i,extra)
        return [view(values, edge(i-1)+1:edge(i)) for i in 1:count], size(x)
    end
    ndims(x) >= 2 || throw(ArgumentError("expected a vector, matrix or tensor"))
    width = cfg.last_dim ? size(x,ndims(x)) : length(x)÷size(x,1)
    width >= 2 || throw(ArgumentError("each series needs two or more samples"))
    # Short strides let the scan consume a matrix directly without a transpose.
    x isa StridedMatrix && size(x,1) <= 32 && return eachrow(x), size(x)
    return eachcol(reshape(reverse_axes(x), width, :)), size(x)
end
reverse_axes(x) = permutedims(x, reverse(ntuple(identity,ndims(x))))

function scan_rows(emit, cfg::JointConfig{M}, rows, shape, jobs) where M
    starts = Vector{Float64}(undef,length(rows))
    limit = cfg.max_len == -1 ? typemax(Int) : cfg.max_len
    foreach_job(length(rows),jobs) do i
        row = length(shape)==1 ? rows[i] : Compress.clean_row(rows[i],cfg.fillm)
        starts[i] = first(row)
        Compress.foreach_segment(row,cfg.tol,limit) do width, inc, _, dest
            emit(i,width,M == :endpoint ? dest : inc)
        end
    end
    return starts
end

function prepare(cfg, x, jobs)
    rows, shape = split_input(x,cfg,jobs)
    return collect_features(cfg,rows,shape,jobs)
end

function collect_features(cfg,rows,shape,jobs)
    parts = [NTuple{2,Float64}[] for _ in 1:length(rows)]
    starts = scan_rows(cfg,rows,shape,jobs) do i, width, value
        push!(parts[i], (width,value))
    end
    counts = length.(parts)
    p = Matrix{Float64}(undef,sum(counts),2)
    offset = 0
    for part in parts
        for (j,(width,value)) in enumerate(part)
            p[offset+j,1] = width
            p[offset+j,2] = value
        end
        offset += length(part)
    end
    return p, counts, starts, shape, sum(length,rows)
end

function cluster_labels(z,cfg,jobs)
    rng = Xoshiro(cfg.random_state)
    n = size(z,1)
    m = cfg.init == :sampled ? min(n,max(cfg.k,floor(Int,n*cfg.r))) : n
    sample = m == n ? z : z[sort!(randperm(rng,n)[1:m]),:]
    unique_rows = unique(sample; dims=1)
    k = min(cfg.k,size(unique_rows,1))
    k == 1 && return ones(Int,n)
    if k == size(unique_rows,1)
        if m == n
            ids = Dict((row[1],row[2])=>i for (i,row) in enumerate(eachrow(unique_rows)))
            return [ids[(row[1],row[2])] for row in eachrow(z)]
        end
        return nearest(z,unique_rows)
    end
    result = kmeans(permutedims(sample),k; rng, max_iters=cfg.max_iter,
                    n_threads=min(m,jobs,Threads.nthreads()))
    return m == n ? result.assignments : nearest(z,permutedims(result.centers))
end

function train(cfg::JointConfig{M}, p, samples, jobs) where M
    z = Digitization.scaled(p,cfg.scl)
    n = size(p,1)
    alpha = cfg.alpha
    if cfg.init == :agg
        if isnothing(alpha)
            alpha = (30*(samples-n)*cfg.tol^2/(cfg.eta^4*samples))^0.25
        end
        labels, seeds = Digitization.aggregate(z,alpha,cfg.sorting)
        # Joint aggregation represents each group by its seed, not its mean.
        coords = p[seeds,1:2]
        if cfg.scl == 0
            _, averages = Digitization.encode(p,labels,cfg.alphabet)
            coords[:,1] .= averages.centers[:,1]
        end
        chars = Digitization.alphabet(length(seeds),cfg.alphabet)
        book = Model(coords,Dict(c=>i for (i,c) in enumerate(chars)))
        symbols = chars[labels]
    else
        labels = cluster_labels(z,cfg,jobs)
        symbols,book = Digitization.encode(p,labels,cfg.alphabet)
        alpha = nothing
    end
    parameters = M == :joint ? book : pack_book(book,cfg.bits_for_len,cfg.bits_for_inc)
    return symbols, Fitted(cfg,parameters,alpha)
end

"""
    fit_transform(config, data; n_jobs=1)

Learn a shared codebook and return (encoded_batch, fitted_model).
The last axis is time by default. A vector of vectors can hold unequal lengths.
"""
function fit_transform(cfg::JointConfig, x::AbstractArray; n_jobs=1)
    jobs = workers(n_jobs)
    pieces, counts, starts, shape, samples = prepare(cfg,x,jobs)
    symbols, fitted = train(cfg,pieces,samples,jobs)
    rows = Vector{Vector{Char}}(undef,length(counts))
    offset = 0
    for i in eachindex(rows)
        count = counts[i]
        rows[i] = symbols[offset+1:offset+count]
        offset += count
    end
    return EncodedBatch(rows,starts,shape,cfg.last_dim), fitted
end

"""Fit a shared codebook without retaining training samples or starts."""
function fit(cfg::JointConfig, x::AbstractArray; n_jobs=1)
    jobs = workers(n_jobs)
    pieces, _, _, _, samples = prepare(cfg,x,jobs)
    return last(train(cfg,pieces,samples,jobs))
end

"""Encode held-out data by nearest physical center. Return the batch and its starts."""
function transform(m::Fitted, x::AbstractArray; n_jobs=1)
    jobs = workers(n_jobs)
    series, shape = split_input(x,m.options,jobs)
    book = unpack(m.parameters)
    chars = Vector{Char}(undef,length(book.hashmap))
    for (char,id) in book.hashmap
        chars[id] = char
    end
    c = book.centers
    index = size(c,1) >= 32 && sum(length,series) >= 128 ? CenterIndex(c) : c
    return encode_rows(m,series,shape,jobs,chars,index)
end

function encode_rows(m,series,shape,jobs,chars,index)
    rows = [Char[] for _ in eachindex(series)]
    starts = scan_rows(m.options,series,shape,jobs) do i, width, value
        push!(rows[i], chars[nearest_id(width,value,index)])
    end
    # Release excess growth capacity before callers retain the encoded batch.
    for row in rows
        sizehint!(row,length(row))
    end
    return EncodedBatch(rows,starts,shape,m.options.last_dim), starts
end
