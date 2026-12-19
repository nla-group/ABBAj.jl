# Reusable inference and streams

A `CodecWorkspace` holds a model snapshot and reuses memory for symbols, durations and device arrays. Pass a prepared encoder to `CodecWorkspace(enc)` to reuse its index. Give each concurrent task its own workspace and create a new one after retraining.

## Borrowing output

```@example pipeline
using ABBAj
train = [sin(j/10+i) for i in 1:16, j in 1:256]
x = [cos(j/10+i) for i in 1:8, j in 1:256]
m = fit(QABBA(tol=.001,alpha=.1),train)
ws = CodecWorkspace(m)
y = similar(x)
b, starts = transform!(ws,x;exact_lengths=true)
inverse_transform!(y,ws,b)
@assert y == inverse_transform(b,m)
saved = deepcopy(b)
reconstruct!(y,ws,x)
@assert y == inverse_transform(saved,m)
execution_path(ws)
```

The next call to `transform!` or `reconstruct!` overwrites the batch and its starts. Use `deepcopy(b)` to keep a batch. `inverse_transform!` writes to a separate Float64 array with the original shape and applies the same trimming policy as `restore_shape=true`. Use `inverse_transform` for ragged batches.

### Buffer allocation

Finite Float64 matrices can reuse the same buffers across calls. Filling missing values, changing layouts, restoring partitioned vectors and starting worker tasks may allocate memory. Fix `partition` when varying `n_jobs` on a single vector so the input boundaries stay the same.

## Device execution

```julia
using ABBAj, KernelAbstractions, OpenCL
backend = OpenCLBackend()  # uses the active device
ws = CodecWorkspace(backend,m; execution=:auto,search=:indexed)
reconstruct!(y,ws,x; n_jobs=4)
execution_path(ws)
```

* `execution=:gpu` requires a Float64 backend and dense Float64 matrices with finite input values. Keep the same device and context active. A kernel tests candidate segment starts in parallel, looking ahead up to 32 intervals. A row pass follows the greedy chain and rechecks unresolved long candidates with the full configured limit. A parallel kernel maps the selected segments to IDs. One more kernel interpolates and trims each decoded row. Training and file operations remain on the host.
* `transform!` returns host symbols. `inverse_transform!` maps those symbols to IDs on the host before device interpolation. For a complete round trip, `reconstruct!` keeps starts, IDs and segment widths on the device and reuses the sample buffer for output. It defaults to exact durations. Use `exact_lengths=false` to reproduce symbol-only timing.
* `execution=:cpu` skips device setup. With `execution=:auto`, unsupported layouts, nonfinite inputs and matrices below either threshold (128 rows and 32,768 samples) stay on the CPU.
* For eligible inputs, calibration compares the fastest of three synchronized calls per backend after warm-up. The GPU must be more than 5% faster and match the CPU result. Symbols and durations must match exactly. Reconstructed values allow floating-point rounding. The workspace caches the choice by operation, shape, worker count and duration mode. Recreate it to recalibrate after a change in workload or hardware. Device errors propagate to the caller.
* For an m by n matrix the device scratch payload is `16*m*n + 8*m` bytes plus codebook arrays. The host also reserves an Int64 code matrix. Changing shape reallocates device scratch. Use uniform blocks and warm up outside time-critical sections. A few very long rows offer little parallelism. Compare with the [lookup-only path](archives.md).

## Archive entropy coding

```@example pipeline
buf = IOBuffer()
bytes = save_archive(buf,saved,m;entropy=:auto)
data = take!(buf)
restored,model = load_archive(IOBuffer(data))
@assert inverse_transform(restored,model) == y
(; format=String(data[1:4]),bytes)
```

The default remains ABJ1. Use `packed=true` for ABJ2. The option `entropy=:huffman` wraps an entire ABJ2 file, including its checksum, in ABJ3. `entropy=:auto` compares the complete ABJ2 and ABJ3 sizes and uses ABJ2 on ties. Huffman can slow both reads and writes on nearly uniform data. Both compressed and expanded lengths must fit `max_bytes`. These formats retain the same quantization error.

## Incremental compression and decoding

```@example pipeline
io = IOBuffer()
nbytes = compress_stream(io,ws,x;block_size=3,entropy=:auto)
blocks = Matrix{Float64}[]
count = decompress_stream(seekstart(io)) do block
    push!(blocks,block)
end
@assert count==3 && reduce(vcat,blocks)==y
(; count,nbytes)
```

A vector splits into blocks of 65,536 samples by default. A final single sample joins the preceding block. Each vector block restarts segmentation and missing-value handling, which can change the reconstruction near a boundary. Matrix blocks contain 64 complete rows by default. Set `block_size` to change either limit. A lazy iterator can supply its own dense blocks when `block_size` is omitted.

### Stream integrity and memory

Each callback receives an independent array. For bounded memory, use a file or pipe and discard each block after processing. An `IOBuffer` retains the entire stream. The reader stops at the terminator and leaves subsequent streams unread. If a later block fails validation, earlier callbacks have already run. The limits `max_bytes` and `max_samples` apply per frame. Opening a path for writing replaces its contents, and an interrupted write can leave a partial file. CRC32C detects accidental corruption without authenticating the source.

## Wire formats

All integers follow the [little-endian archive conventions](archives.md).

* ABJ3 contains magic ABJ3, one Huffman payload, and UInt32 CRC32C over all preceding bytes. The decoded payload must be an ABJ2 file.
* Huffman starts with a UInt16 distinct byte count. In ascending byte order write the UInt8 byte followed by its positive unsigned LEB128 frequency. Merge the two lightest nodes repeatedly. Break ties by leaf byte first, then internal nodes in creation order. First child is zero, second one. Write root-to-leaf paths low bit first in each byte, padding with zeros. A single distinct byte requires no path bits. Its frequency supplies the decoded length. The decoder verifies the histogram and final padding.
* ABS1 starts with magic ABS1. The first frame contains only an ABJ2 header and shared codebook with rank and row count zero. Each data frame contains UInt8 rank, UInt64 dimensions, UInt32 row count and ABJ2 row data.
* Each frame contains a UInt32 tag, payload and UInt32 chained CRC32C. The high tag bit indicates Huffman compression. The low 31 bits give the stored payload size. The checksum is `crc32c(payload,previous ⊻ tag)`, starting with previous zero. A zero tag and the last checksum end the stream.
