# Bound task count independently of the number of time series.
function workers(n_jobs)
    n_jobs isa Integer && !(n_jobs isa Bool) && (n_jobs == -1 || n_jobs > 0) ||
        throw(ArgumentError("n_jobs must be -1 or a positive integer"))
    return n_jobs == -1 ? Threads.nthreads() : Int(n_jobs)
end

function foreach_job(f, n, jobs)
    count = min(n, workers(jobs), Threads.nthreads())
    if count <= 1
        foreach(f, 1:n)
    else
        @sync for worker in 1:count
            Threads.@spawn for i in worker:count:n
                f(i)
            end
        end
    end
end

function partitions(n, partition, rate, jobs)
    n > 0 || throw(ArgumentError("not enough samples"))
    if !isnothing(partition)
        isnothing(rate) || throw(ArgumentError("choose partition or partition_rate"))
        partition isa Integer && !(partition isa Bool) && partition > 0 ||
            throw(ArgumentError("partition must be a positive integer"))
        return Int(min(n, partition))
    end
    isnothing(rate) && return min(n,jobs)
    rate isa Real && !(rate isa Bool) && isfinite(rate) && rate > 0 ||
        throw(ArgumentError("partition_rate must be finite and positive"))
    return min(n, round(Int, exp(min(log(n),1/rate))) * min(n,jobs))
end
