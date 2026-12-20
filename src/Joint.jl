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

# The Python fast quantized variants fit a single series and sample during k-means.
function fast_quantized(alg; init=:agg,r=1,alpha=.5,partition=1,
                        random_state=2022,max_iter=2,kwargs...)
    method = Symbol(init) == :kmeans ? :sampled : init
    return alg(;init=method,r,alpha,partition,random_state,max_iter,kwargs...)
end

"""Single-series QABBA preset. Select init=:kmeans for sampled clustering."""
fastQABBA(;kwargs...) = fast_quantized(QABBA;kwargs...)

"""Single-series XABBA preset with absolute endpoint quantization."""
fastXABBA(;kwargs...) = fast_quantized(XABBA;kwargs...)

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
    durations::Union{Nothing,Vector{Vector{Int}}}
end
EncodedBatch(rows,starts,shape,last_dim) = EncodedBatch(rows,starts,shape,last_dim,nothing)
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
        plan = length(rows)==1 ? Compress.plan_row(row,cfg.tol,limit,jobs) : nothing
        a = 1
        while a<length(row)
            w,inc = Compress.row_segment(plan,row,a,cfg.tol,limit)
            emit(i,Float64(w),M == :endpoint ? row[a+w] : inc)
            a += w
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

function train(cfg::JointConfig{M}, p, samples, jobs, clusterer) where M
    z = Digitization.scaled(p,cfg.scl)
    n = size(p,1)
    alpha = cfg.alpha
    if !isnothing(clusterer)
        cfg.init == :kmeans || throw(ArgumentError("custom clusterer requires init=:kmeans"))
        k = min(cfg.k,n)
        ids = clusterer(z,k)
        ids isa AbstractVector && length(ids)==n &&
            all(i -> i isa Integer && !(i isa Bool) && 1 <= i <= k,ids) ||
            throw(ArgumentError("clusterer must return one integer label in 1:k per segment"))
        symbols,book = Digitization.encode(p,Int.(ids),cfg.alphabet)
        alpha = nothing
    elseif cfg.init == :agg
        if isnothing(alpha)
            alpha = (30*(samples-n)*cfg.tol^2/(cfg.eta^4*samples))^0.25
        end
        labels, seeds = Digitization.joint_aggregate(z,alpha,cfg.sorting,jobs)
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
    fit_transform(config, data; n_jobs=1, exact_lengths=false, clusterer=nothing)

Learn a shared codebook and return (encoded_batch, fitted_model). The last axis is time by default. A vector of vectors can hold unequal lengths.
"""
function fit_transform(cfg::JointConfig, x::AbstractArray; n_jobs=1,
                       exact_lengths::Bool=false, clusterer=nothing)
    jobs = workers(n_jobs)
    pieces, counts, starts, shape, samples = prepare(cfg,x,jobs)
    symbols, fitted = train(cfg,pieces,samples,jobs,clusterer)
    rows = Vector{Vector{Char}}(undef,length(counts))
    return assemble_batch(rows,symbols,pieces,counts,starts,shape,cfg.last_dim,exact_lengths), fitted
end

function assemble_batch(rows,symbols,pieces,counts,starts,shape,last_dim,exact)
    widths = exact ? Vector{Vector{Int}}(undef,length(rows)) : nothing
    offset = 0
    for i in eachindex(rows)
        span = offset+1:offset+counts[i]
        rows[i] = symbols[span]
        exact && (widths[i] = Int.(view(pieces,span,1)))
        offset += counts[i]
    end
    return EncodedBatch(rows,starts,shape,last_dim,widths)
end

"""Fit a shared codebook without retaining training samples or starts."""
function fit(cfg::JointConfig, x::AbstractArray; n_jobs=1, clusterer=nothing)
    jobs = workers(n_jobs)
    pieces, _, _, _, samples = prepare(cfg,x,jobs)
    return last(train(cfg,pieces,samples,jobs,clusterer))
end

"""An independent, reusable snapshot of a fitted encoder and its search index."""
struct PreparedEncoder{F,I}
    model::F
    chars::Vector{Char}
    index::I
end

function ordered_chars(book)
    chars = Vector{Char}(undef,length(book.hashmap))
    for (char,id) in book.hashmap
        chars[id] = char
    end
    return chars
end

"""
    prepare_encoder(model)
    prepare_encoder(backend, model; search=:auto)

Build a read-only snapshot for repeated `transform(encoder, x)` calls. With KernelAbstractions loaded, the backend overload keeps the codebook on the active Float64 device. Choose `:indexed` for exact pruning or `:scan` for exhaustive search. The default switches to indexing at 32 centers. Keep the same device active and rebuild the snapshot after fitting a new model.
"""
function prepare_encoder(m::Fitted)
    snapshot = deepcopy(m)
    book = unpack(snapshot.parameters)
    c = book.centers
    index = size(c,1) >= 32 ? CenterIndex(c) : c
    return PreparedEncoder(snapshot,ordered_chars(book),index)
end

function transform(enc::PreparedEncoder, x::AbstractArray; n_jobs=1, exact_lengths::Bool=false)
    jobs = workers(n_jobs)
    series, shape = split_input(x,enc.model.options,jobs)
    return encode_rows(enc.model,series,shape,jobs,enc.chars,enc.index,exact_lengths)
end

"""Encode held-out data. Set exact_lengths=true to retain every original segment width."""
function transform(m::Fitted, x::AbstractArray; n_jobs=1, exact_lengths::Bool=false)
    jobs = workers(n_jobs)
    series, shape = split_input(x,m.options,jobs)
    book = unpack(m.parameters)
    chars = ordered_chars(book)
    c = book.centers
    index = size(c,1) >= 32 && sum(length,series) >= 128 ? CenterIndex(c) : c
    return encode_rows(m,series,shape,jobs,chars,index,exact_lengths)
end

function encode_rows(m,series,shape,jobs,chars,index,exact_lengths)
    rows = [Char[] for _ in eachindex(series)]
    durations = exact_lengths ? [Int[] for _ in eachindex(series)] : nothing
    starts = scan_rows(m.options,series,shape,jobs) do i, width, value
        push!(rows[i], chars[nearest_id(width,value,index)])
        isnothing(durations) || push!(durations[i],Int(width))
    end
    # Release excess growth capacity before callers retain the encoded batch.
    for row in rows
        sizehint!(row,length(row))
    end
    return EncodedBatch(rows,starts,shape,m.options.last_dim,durations), starts
end
