# Device training, inference and streams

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

* `execution=:gpu` requires a Float64 backend and dense Float64 matrices with finite input values. Keep the same device and context active. A kernel tests candidate segment starts in parallel, looking ahead up to 32 intervals. A row pass follows the greedy chain and rechecks unresolved long candidates with the full configured limit. A parallel kernel maps the selected segments to IDs. File operations run on the host.
* `transform!` returns host symbols. `inverse_transform!` maps those symbols to IDs on the host before device interpolation. For a complete round trip, `reconstruct!` keeps starts, IDs and segment widths on the device and reuses the sample buffer for output. It defaults to exact durations. Use `exact_lengths=false` to reproduce symbol-only timing.
* `execution=:cpu` skips device setup. With `execution=:auto`, unsupported layouts, nonfinite inputs and matrices below either threshold (128 rows and 32,768 samples) stay on the CPU.
* For eligible inputs, calibration compares the fastest of three synchronized calls per backend after warm-up. The GPU must be more than 5% faster and match the CPU result. Symbols and durations must match exactly. Reconstructed values allow floating-point rounding. The workspace caches the choice by operation, shape, worker count and duration mode. Recreate it to recalibrate after a change in workload or hardware. Device errors propagate to the caller.
* For an m by n matrix samples, segment IDs, durations and starts use `16*m*n + 8*m` bytes on the device. The codebook and prefix scan require separate storage. The host also reserves an Int64 code matrix. Changing shape reallocates device scratch. Use uniform blocks and warm up outside time-critical sections. The greedy chain still runs in order within each row. Compare with the [lookup-only path](archives.md).

### Parallel interpolation

For exact durations and rows of at least 1,024 samples, `scan=:auto` groups 32 consecutive segments per tile. An exclusive prefix scan computes the sample offset and cumulative increment before each tile. Tiles then interpolate disjoint ranges in parallel. XABBA takes the preceding absolute endpoint directly. The workspace reuses two Float64 values per tile at each level. For a row of width `n`, the first level holds `cld(n-1,32)` tiles. Divide the count by 32 and round up until at most 32 remain.

Use `CodecWorkspace(backend,m;execution=:gpu,scan=:serial)` for sequential summation. Parallel summation can change low bits and amplify cancellation in long increment sequences. Use `scan=:parallel` to try shorter rows. Estimated durations and exact rows that require trimming or padding always run serially to preserve rounding and layout. The scan setting applies after the workspace selects device execution. For a single long row pass a 1-by-n matrix and set `execution=:gpu` explicitly.

### Fitting a model on a device

```julia
cfg = XABBA(init=:kmeans,k=16,max_iter=10,random_state=42)
model = fit(backend,cfg,train)
batch,model = fit_transform(backend,cfg,train;exact_lengths=true)
```

Pass a finite `Matrix{Float64}` with one series per row and a backend supporting Float64. JABBA, QABBA and XABBA perform segmentation and feature extraction on the device. With `init=:kmeans`, the device computes scale factors, assigns segments and updates centers for `max_iter` Lloyd iterations. Each lane accumulates private sums and counts in a fixed order. Empty centers keep their coordinates during training and are omitted from the final model. The host computes row offsets, samples distinct starting indices with the configured seed, and builds the final alphabet and quantized codebook. Only `fit_transform` needs the training labels and it copies the features back for exact durations.

CPU K-means uses ParallelKMeans with different initialization and stopping rules. Compare held-out reconstruction error as well as elapsed time. With long series, small biases in JABBA or QABBA increments can accumulate across many segments. XABBA stores absolute endpoints. For small batches the cost of transfers and kernel launches can exceed CPU fitting time. The default `init=:agg` and `init=:sampled` transfer the segment features for CPU clustering using `n_jobs`. Use the CPU API for custom clusterers, missing values or ragged rows.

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

### One continuous series

```@example pipeline
series = vec(x)
source = Iterators.partition(series,37)
io = IOBuffer()
nbytes = compress_stream(io,m,source;continuous=true,block_size=128)
decoded = Float64[]
frames = decompress_stream(block -> append!(decoded,block),seekstart(io))
whole = first(transform(m,series;exact_lengths=true,n_jobs=1))
@assert decoded == inverse_transform(whole,m)
(; frames,nbytes)
```

Use `continuous=true` for a vector or an iterator of consecutive real vectors with no overlapping samples. This mode runs one CPU worker, requires finite samples and exact durations, and treats the input as one unpartitioned series. A source block may contain just one sample. The encoder keeps the unfinished segment and closes it only when the next candidate fails, the model reaches `max_len`, or the input ends. Changing the input chunks therefore leaves the encoded bytes unchanged for a fixed frame target.

Here `block_size` targets intervals per output frame and defaults to 65,536. A frame may grow to finish a segment. The encoder retains memory proportional to the target plus the longest unresolved segment. Set a finite `max_len` when fitting to bound memory and latency on straight stretches. Allow for the shared first sample in `max_samples`. For an unlimited straight segment the frame can span the entire input. ABS1 restarts from an observed value each block and can have lower accumulated error than continuous reconstruction.

### Stream integrity and memory

Each callback receives an independent array. For bounded memory, use a file or pipe and discard each block after processing. An `IOBuffer` retains the entire stream. The reader stops at the terminator and leaves subsequent streams unread. If a later block fails validation, earlier callbacks have already run. The limits `max_bytes` and `max_samples` apply per frame. Opening a path for writing replaces its contents, and an interrupted write can leave a partial file. CRC32C detects accidental corruption without authenticating the source.

## Wire formats

All integers follow the [little-endian archive conventions](archives.md).

* ABJ3 contains magic ABJ3, one Huffman payload, and UInt32 CRC32C over all preceding bytes. The decoded payload must be an ABJ2 file.
* Huffman starts with a UInt16 distinct byte count. In ascending byte order write the UInt8 byte followed by its positive unsigned LEB128 frequency. Merge the two lightest nodes repeatedly. Break ties by leaf byte first, then internal nodes in creation order. First child is zero, second one. Write root-to-leaf paths low bit first in each byte, padding with zeros. A single distinct byte requires no path bits. Its frequency supplies the decoded length. The decoder buffers 32 bits at a time and resolves up to three bytes per prefix lookup. A majority byte has a one-bit code and can be expanded eight times at once. Long codes continue through the tree. The decoder verifies the histogram and final padding.
* ABS1 starts with magic ABS1. The first frame contains only an ABJ2 header and shared codebook with rank and row count zero. Each data frame contains UInt8 rank, UInt64 dimensions, UInt32 row count and ABJ2 row data.
* ABS2 uses the same frame layout with magic ABS2 and initial checksum state one. It requires exact durations and at least one data frame. Each data frame has rank one and a single encoded row. After the first frame its start must equal the preceding reconstructed endpoint. The decoder checks and omits that duplicate sample.
* Each frame contains a UInt32 tag, payload and UInt32 chained CRC32C. The high tag bit indicates Huffman compression. The low 31 bits give the stored payload size. The checksum is `crc32c(payload,previous ⊻ tag)`, starting with zero for ABS1 or one for ABS2. A zero tag and the last checksum end the stream.
