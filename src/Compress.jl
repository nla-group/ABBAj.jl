module Compress
using ..ABBAj: partitions, foreach_job, workers

using Statistics: mean, median
export compress, fillna

function nonnegative(x, name)
    x isa Real && !(x isa Bool) && isfinite(Float64(x)) && x >= 0 ||
        throw(ArgumentError("$name must be finite and nonnegative"))
    return Float64(x)
end

function fill_mode(method)
    mode = Symbol(lowercase(String(method)))
    mode in (:error, :zero, :mean, :median, :ffill, :bfill) ||
        throw(ArgumentError("invalid fill method"))
    return mode
end

# The segment scanner is read-only. Public fillna always returns an independent copy.
clean_row(row,method) = fillna(row,method)
function clean_row(row::AbstractVector{Float64},method)
    return firstindex(row) == 1 && all(isfinite,row) ? row : fillna(row,method)
end

"""Copy real data and fill missing or NaN values with the specified policy."""
function fillna(series::AbstractVector, method=:zero)
    mode = fill_mode(method)
    all(v -> ismissing(v) || v isa Real, series) || throw(ArgumentError("expected real samples"))
    x = Float64[ismissing(v) ? NaN : v for v in series]
    any(isinf, x) && throw(ArgumentError("infinite sample"))
    any(isnan, x) || return x
    mask = isnan.(x)
    mode == :error && throw(ArgumentError("missing sample"))
    if mode in (:mean, :median)
        all(mask) && throw(ArgumentError("no observed samples"))
        x[mask] .= mode == :mean ? mean(x[.!mask]) : median(x[.!mask])
    elseif mode == :zero
        x[mask] .= 0
    else
        prev = 0.0
        for i in (mode == :ffill ? eachindex(x) : reverse(eachindex(x)))
            if mask[i]
                x[i] = prev
            else
                prev = x[i]
            end
        end
    end
    return x
end

"""Greedy polygonal compression. Each row is [intervals, increment, squared error]."""
function compress(series::AbstractVector; tol=0.5, max_len=-1, fillm=:bfill,
                  partition=nothing, partition_rate=nothing, n_jobs=1)
    length(series) >= 2 || throw(ArgumentError("need at least two samples"))
    max_len isa Integer && !(max_len isa Bool) && (max_len == -1 || max_len >= 1) ||
        throw(ArgumentError("max_len must be -1 or a positive integer"))
    t = nonnegative(tol, "tol")
    x = clean_row(series, fill_mode(fillm))
    limit = max_len == -1 ? length(x) : max_len
    jobs = workers(n_jobs)
    isnothing(partition) && isnothing(partition_rate) && return segments(x,t,limit)
    # Adjacent chunks share an endpoint, covering exactly n intervals.
    n = length(x)-1
    count = partitions(n, partition, partition_rate, jobs)
    chunks = Vector{Matrix{Float64}}(undef,count)
    foreach_job(count,jobs) do i
        a, b = fld((i-1)*n,count)+1, fld(i*n,count)+1
        chunks[i] = segments(view(x,a:b), t, limit)
    end
    return reduce(vcat, chunks)
end

@inline function residual(x,a,w,slope)
    err = 0.0
    @inbounds for j in 1:w-1
        err += abs2((x[a] + slope*j) - x[a+j])
    end
    return err
end

# Shared CPU/device primitive. Callers check non-finite results outside the kernel.
@inline function segment_candidate(x,a,last,t,limit)
    @inbounds begin
        # One interval is always exact. Accept it before trying longer segments.
        width = 1
        # Weighted variance of the slopes to interior samples. The weight
        # j² converts a slope residual into a squared vertical residual.
        weight = 1.0
        avg = x[a+1]-x[a]
        m2 = 0.0
        for w in 2:min(limit, last-a)
            slope = (x[a+w] - x[a]) / w
            budget = t * (w-1) + eps(Float64)
            delta = slope - avg
            err = m2 + weight * abs2(delta)
            if !isfinite(err) || abs(err-budget) <= 1e-8*budget
                err = residual(x, a, w, slope)
            end
            err <= budget || break
            width = w
            added = abs2(Float64(w))
            total = weight + added
            m2 += weight * (added/total) * abs2(delta)
            avg += (added/total) * delta
            weight = total
        end
        accepted = width
        inc = x[a+width] - x[a]
        besterr = residual(x,a,width,inc/width)
        # Large offsets can make the slope and original-unit calculations
        # disagree at a boundary. Never emit a segment outside its budget.
        while width > 1 && !(besterr <= t*(width-1) + eps(Float64))
            width -= 1
            inc = x[a+width] - x[a]
            besterr = residual(x,a,width,inc/width)
        end
        return width,inc,besterr,accepted
    end
end

@inline function next_segment(x,a,last,t,limit)
    width,inc,err,_ = segment_candidate(x,a,last,t,limit)
    return width,inc,err
end

function foreach_segment(emit, x, t, limit)
    a = 1
    while a < length(x)
        width,inc,besterr = next_segment(x,a,length(x),t,limit)
        isfinite(inc) && isfinite(besterr) || throw(ArgumentError("segment overflow"))
        emit(Float64(width), inc, besterr, x[a+width])
        a += width
    end
    return nothing
end

function segments(x, t, limit)
    rows = NTuple{3,Float64}[]
    foreach_segment(x,t,limit) do width, inc, err, _
        push!(rows, (width, inc, err))
    end
    pieces = Matrix{Float64}(undef, length(rows), 3)
    for i in eachindex(rows)
        pieces[i,1], pieces[i,2], pieces[i,3] = rows[i]
    end
    return pieces
end

compress(x::AbstractVector, tol, max_len=typemax(Int)) = compress(x; tol, max_len, fillm=:error)

end
