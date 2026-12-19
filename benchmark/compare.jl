# Run twice in separate Julia processes, with the respective packages activated.
using ABBAj, Statistics, SHA, LinearAlgebra
BLAS.set_num_threads(1)

function measure(f, reps)
    f()
    duration = @elapsed f()
    n = clamp(ceil(Int, 0.005/max(duration, 1e-9)), 1, 256)
    GC.gc(false)
    samples = map(1:reps) do _
        s = @timed for _ in 1:n
            f()
        end
        (time=s.time/n, bytes=s.bytes/n)
    end
    times = [s.time * 1000 for s in samples]
    return (median(times), minimum(times), maximum(times), median([s.bytes for s in samples]))
end

function record(out, dir, name, mode, jobs, rows, book, symbols, decoded, phases)
    id = join((name, mode, jobs), "-")
    open(joinpath(dir, id * ".bin"), "w") do io
        for row in decoded
            write(io, Int64(length(row)), row)
        end
    end
    io = IOBuffer()
    for s in symbols
        write(io, Int64(length(s)), s)
    end
    write(io, centers(book))
    digest = sha256(take!(io))
    fields = (name, mode, jobs, size(centers(book), 1), sum(length, symbols),
              Base.summarysize((rows, book)), bytes2hex(digest), Iterators.flatten(phases)...)
    println(out, join(fields, ','))
    flush(out)
end

function single(out, dir, name, x, tol, alpha, reps)
    train = () -> fit_transform(x; tol, alpha)
    s, m = train()
    decode = () -> inverse_transform(s, m, first(x))
    phases = (measure(train, reps), ("", "", "", ""), measure(decode, reps))
    record(out, dir, name, "f", 1, (s, first(x)), m, [s], [decode()], phases)
end

function joint(out, dir, name, mode, cfg, x, y, jobs, reps)
    train = () -> fit_transform(cfg, x; n_jobs=jobs)
    _, m = train()
    encode = () -> transform(m, y; n_jobs=jobs)
    s, starts = encode()
    decode = () -> inverse_transform(s, m, starts; n_jobs=jobs, restore_shape=false)
    phases = (measure(train, reps), measure(encode, reps), measure(decode, reps))
    record(out, dir, name, mode, jobs, s, m, s, decode(), phases)
end

function run(data, dir, repetitions="11")
    reps = parse(Int, repetitions)
    mkpath(dir)
    open(joinpath(dir, "results.csv"), "w") do out
        cols = [p*"_"*v for p in ("fit","encode","decode") for v in ("ms","min","max","alloc")]
        println(out, "name,mode,jobs,k,symbols,retained,hash,", join(cols, ','))
        for line in readlines(joinpath(data, "cases.csv"))[2:end]
            name, mode, r, w, t, a, l, b = split(line, ',')
            tol, alpha = parse.(Float64, (t, a))
            rows, width = parse.(Int, (r, w))
            load(s) = permutedims(reshape(reinterpret(Float64, read(joinpath(data, name*"."*s))), width, rows))
            x = load("train")
            if mode == "f"
                single(out, dir, name, vec(x), tol, alpha, reps)
            else
                y = load("test")
                C = Dict("J"=>JABBA, "Q"=>QABBA, "X"=>XABBA)[mode]
                cfg = C(; tol, alpha, bits_for_len=parse(Int,l), bits_for_inc=parse(Int,b))
                for jobs in (occursin(r"^(bits|sweep)", name) ? (1,) : unique((1,Threads.nthreads())))
                    joint(out, dir, name, mode, cfg, x, y, jobs, reps)
                end
            end
        end
    end
    println("Julia ", VERSION, " / ", reps, " samples / process peak RSS ", Sys.maxrss())
end
run(ARGS...)
