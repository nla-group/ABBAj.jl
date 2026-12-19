# Each block count should be run in a fresh process. The output is one CSV row.
using ABBAj

function exercise(ws,x,blocks,path)
    # A lazy source reuses one input array, as a sensor or file reader might.
    first = firstblock(ws,x)
    encode = @timed compress_stream(path,ws,(x for _ in 1:blocks);entropy=:auto)
    @assert encode.value == filesize(path)
    decoded = Ref(0)
    decode = @timed decompress_stream(path) do y
        @assert y==first
        decoded[] += 1
    end
    @assert decoded[] == blocks == decode.value
    return (blocks,blocks*length(x),encode.value,encode.time,decode.time,
            encode.bytes,decode.bytes,Sys.maxrss())
end

function firstblock(ws,x)
    y = similar(x)
    return reconstruct!(y,ws,x)
end

function run(blocks)
    x = [sin(i/20+j)+.02cos(i*j) for j in 1:16, i in 1:1024]
    ws = CodecWorkspace(fit(JABBA(tol=.001,alpha=.1),x))
    mktempdir() do dir
        path = joinpath(dir,"payload.abs")
        exercise(ws,x,2,path)
        GC.gc()
        println(join(exercise(ws,x,blocks,path),','))
    end
end
run(parse(Int,only(ARGS)))
