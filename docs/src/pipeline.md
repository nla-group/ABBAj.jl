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

For CUDA.jl, load `CUDA` and `KernelAbstractions` in a separate environment and use `backend = KernelAbstractions.get_backend(CUDA.zeros(Float64,1))`. The same workspace methods apply. See [Validation and performance](validation.md) for device tests.

* `execution=:gpu` requires a Float64 backend and dense Float64 matrices with finite input values. Keep the same device and context active. A kernel tests candidate segment starts in parallel, looking ahead up to 32 intervals. A row pass follows the greedy chain and rechecks unresolved long candidates with the full configured limit. For at least 1,024 rows of at most 256 samples each, one worker follows each row directly, avoiding speculative starts. A parallel kernel maps the selected segments to IDs. File operations run on the host.
* `transform!` returns host symbols. `inverse_transform!` maps those symbols to IDs on the host before device interpolation. Both paths transfer one count per row and only the first `maximum(length,batch)` columns of packed codes. For a complete round trip, `reconstruct!` keeps starts, IDs and segment widths on the device and reuses the sample buffer for output. It defaults to exact durations. Use `exact_lengths=false` to reproduce symbol-only timing.
* `execution=:cpu` skips device setup. Automatic dispatch keeps unsupported layouts, nonfinite inputs and matrices below 32,768 samples on the CPU. It considers both backends for at least 128 rows, for at least eight rows with 131,072 samples in total, or for exact decoding with at least 4,096 columns.
* The sparsest class (at most one rough midpoint in 64, or at most one symbol per 64 samples when decoding) stays on the CPU. Otherwise calibration compares the median of three synchronized calls per backend after warm-up. Two GPU timings outside the target already rule out a win. A GPU route must be more than 5% faster and pass an output check. Symbols and durations must match exactly. Reconstructed values allow rounding per sample. The CPU result is copied for verification only when the GPU wins the timing comparison.
* Each workspace caches up to 64 choices by operation, shape, effective CPU worker count, duration mode and signal density. Decoding uses the ratio of symbols to samples. Encoding and round trips estimate roughness at 64 midpoints. A new density class triggers a separate calibration. Device errors propagate to the caller.
* For an m by n matrix, samples, codes and starts use `16*m*n + 8*m` device bytes before the prefix scan. To budget 256 MiB for this scratch space including the scan, use `CodecWorkspace(backend,m;max_device_bytes=256*1024^2)`. Automatic execution stays on the CPU when the estimated size exceeds the limit. Forced GPU execution raises an error. The budget excludes the codebook, allocator overhead, training, host memory and driver caches. A fresh device round trip needs no host code matrix. For a fixed shape, host staging retains the largest column prefix seen plus the row counts. A single dense row can make the prefix as wide as the entire batch of symbols. Compare with the [lookup-only path](archives.md).

### Parallel interpolation

For exact durations and rows of at least 1,024 samples, `scan=:auto` groups 32 consecutive segments per tile. An exclusive prefix scan computes the sample offset and cumulative increment before each tile. Tiles then interpolate disjoint ranges in parallel. XABBA takes the preceding absolute endpoint directly. The workspace reuses two Float64 values per tile at each level. For a row of width `n`, the first level holds `cld(n-1,32)` tiles. Divide the count by 32 and round up until at most 32 remain.

Use `CodecWorkspace(backend,m;execution=:gpu,scan=:serial)` for sequential summation. Parallel summation can change low bits and amplify cancellation in long increment sequences. Use `scan=:parallel` to try shorter rows. Estimated durations and exact rows that require trimming or padding always run serially to preserve rounding and layout. The scan setting applies after the workspace selects device execution. Pass a 1-by-n matrix for a single long row. Automatic dispatch can calibrate its exact decoding. Use `execution=:gpu` to force all three operations.

### Fitting a model on a device

```julia
cfg = XABBA(init=:kmeans,k=16,max_iter=10,random_state=42)
stats = Ref{NamedTuple}()
model = fit(backend,cfg,train;convergence_tol=1e-6,stats)
stats[].iterations, stats[].updates, stats[].selected
batch,model = fit_transform(backend,cfg,train;exact_lengths=true)
sampled = fit(backend,fastABBA(k=16,r=.2),train)
groups = fit(backend,JABBA(alpha=.1,sorting="pca"),train)
```

Pass a finite `Matrix{Float64}` with one series per row and a Float64 backend. JABBA, QABBA and XABBA segment rows and extract features on the device. The host computes row offsets and builds the final alphabet and quantized codebook. `fit_transform` also retrieves training labels and, for `exact_lengths=true`, one Int32 duration per segment. Use the CPU overloads for custom clusterers, missing values or ragged rows.

#### Radius aggregation

The default `init=:agg` sorts by a stable merge on the device. For `"norm"`, `"2-norm"` and `"lexi"`, separated widths can form groups independently. Each point finds the first successor outside its radius. A worker follows these links to select seeds and a parallel pass assigns the labels. The host orders the compact representatives for the alphabet. Overlapping widths and `"1-norm"` require an ordered device pass that can be slow on dense inputs. Device reductions can change the last bits of distances near a radius boundary.

For `sorting="pca"`, device kernels accumulate centered products of scaled lengths and increments or endpoints, solve the two-dimensional covariance eigenproblem and project the segments onto the leading axis. The first projection is oriented toward nonpositive values. An exactly repeated eigenvalue selects the length axis. An exactly zero first projection keeps the computed axis orientation. CPU SVD can select a different direction for ties and near ties. The feature matrix stays on the device. For separated widths and a non-horizontal projection, each width follows a monotone run in the projected order.

#### Full and sampled K-means

`init=:kmeans` uses all segments. `init=:sampled` draws `min(n,max(k,floor(Int,n*r)))` of the `n` segments without replacement using a seeded permutation on the device. Both use full-data standard deviations. After at most `max_iter` Lloyd steps on a proper subset, a full assignment and center update give every segment a label. Empty centers keep their coordinates between iterations and are omitted if unused at the selected update. For small point sets, the same kernel assigns labels and accumulates partial sums.

`seeding=:kmeanspp` selects centers with probability proportional to squared distance from the nearest selected center. The device samples from at most `max(2048,16k)` training points to bound initialization cost. Use `seeding=:random` for uniformly sampled starting indices.

Physical refinement uses the distance metric of `transform`. With `refine=:auto`, XABBA allows five physical updates. JABBA and QABBA allow two for rows shorter than 1,024 samples. For longer rows, full K-means allows eight updates and sampled K-means allows sixteen. The device saves candidate centers after updates 2, 5 and 8 when reached, plus the final update. The host scores the resulting codebooks, including QABBA quantization, by reconstructing training samples with exact durations. It compares squared errors in signal units because small increment errors can accumulate across a row. For multiple rows, the minimum must improve on the five-update reference by at least one standard error of the paired row differences. Otherwise the reference wins. If refinement stopped earlier, the final update serves as the reference. A single row uses the minimum directly. Identical scores on every row favor the earliest candidate. Only a selected earlier pass needs its labels replayed for `fit_transform`.

The score uses evenly spaced training rows within a budget of 16,384 samples. For wider inputs it uses the first 16,384 samples of the middle row. This estimate cannot guarantee lower error on other inputs or when durations are estimated. An integer `refine` sets an explicit update limit and skips this comparison. Use `refine=0` to keep scaled assignments, especially when `scl=0` should exclude duration from every assignment.

Every four iterations, if more remain, the device computes the squared displacement of each center in the current metric. The host stops the stage when the largest displacement is at most `convergence_tol` (default `1e-6`). Scaled training and physical refinement stop independently. Pass `convergence_tol=nothing,refine=2` for fixed iterations with two physical updates. Supplying `stats=Ref{NamedTuple}()` records the scaled iterations (`iterations`), physical updates performed (`updates`), update used for the returned codebook (`selected`), sample size (`sampled`) and total segment count (`segments`). The mandatory full-data assignment after a proper subset is separate from both counts. These options apply to backend K-means calls.

CPU K-means uses ParallelKMeans with different initialization and stopping rules. Compare held-out reconstruction error as well as time. Smaller feature loss does not guarantee lower signal error after quantization. For small batches, transfer and launch costs can exceed CPU fitting time. The backend argument selects the training path explicitly. Workspace calibration only affects inference.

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
nbytes = compress_stream(io,m,source;continuous=true,block_size=128,n_jobs=4,max_pending=4097)
decoded = Float64[]
frames = decompress_stream(block -> append!(decoded,block),seekstart(io))
whole = first(transform(m,series;exact_lengths=true,n_jobs=1))
@assert decoded == inverse_transform(whole,m)
(; frames,nbytes)
```

Use `continuous=true` for a vector or an iterator of consecutive real vectors with no overlapping samples. This CPU path requires finite samples and exact durations and treats the input as one unpartitioned series. A source block may contain just one sample. The encoder keeps the unfinished segment and closes it only when the next candidate fails, the model reaches `max_len`, or the input ends. Changing the input chunks therefore leaves the encoded bytes unchanged for a fixed frame target.

Here `block_size` targets intervals per output frame and defaults to 65,536. A frame may grow to finish a segment. Set a finite `max_len` when fitting to bound memory and latency on straight stretches. Allow for the shared first sample in `max_samples`. For an unlimited straight segment the frame can span the entire input. ABS1 restarts from an observed value each block and can have lower accumulated error than continuous reconstruction.

### Parallel compression and memory limits

With multiple workers, `segmentation=:auto` splits windows of 16,384 to 65,536 intervals into disjoint ranges of starting positions. Each worker follows a speculative greedy chain with a 256-interval lookahead. The producer follows the actual chain from the previous endpoint, uses a cached length only at a matching start and recomputes gaps or unresolved decisions in order. An unfinished tail stays in the input buffer. The reusable UInt16 lookup table needs at most 128 KiB. Longer unresolved windows and unit-length caps skip speculation. Use `segmentation=:serial` to parallelize only lookup and packing, or `segmentation=:parallel` to also try small windows.

The producer owns the source iterator, final boundaries, endpoint accumulation and checksum chain. CPU tasks match segments against the shared read-only codebook, pack the frames and optionally apply Huffman coding. The producer writes completed frames in order. With the same model, frame target and entropy setting, worker count does not change the bytes. For one worker the encoder processes frames synchronously. Small frames can cost more to schedule than they save.

* Set `n_jobs` to a positive count or `-1` for all Julia threads. With `d` effective workers, at most `2d-1` frame slots are live, including the one being filled. Each slot stores at most `block_size` segment widths, values and characters. Tasks can also hold packed and entropy-coded payloads. Reduce `block_size` or `n_jobs` to shrink this part of the working set.
* `max_pending` limits raw samples retained for segment decisions, including the starting sample. The default has no explicit cap. For a finite `max_len`, allow at least `max_len+1` samples. With no segment length bound, a straight stretch can exhaust any finite buffer. In that case compression throws `ArgumentError` before changing the greedy segmentation. The limit counts samples, excluding iterator storage, vector spare capacity, encoded frames and IO buffers.
* With `max_len=4096` and `block_size=65536`, a frame can contain up to 69,632 samples including the shared boundary. The reader's `max_samples` must allow this size.

### Stream integrity and memory

Each callback receives an independent array. For bounded memory, use a file or pipe and discard each block after processing. An `IOBuffer` retains the entire stream. The reader stops at the terminator and leaves subsequent streams unread. If a later block fails validation, earlier callbacks have already run. The limits `max_bytes` and `max_samples` apply per frame. Opening a path for writing replaces its contents, and an interrupted write can leave a partial file. CRC32C detects accidental corruption without authenticating the source.

## Wire formats

All integers follow the [little-endian archive conventions](archives.md).

* ABJ3 contains magic ABJ3, one Huffman payload, and UInt32 CRC32C over all preceding bytes. The decoded payload must be an ABJ2 file.
* Huffman starts with a UInt16 distinct byte count. In ascending byte order write the UInt8 byte followed by its positive unsigned LEB128 frequency. Merge the two lightest nodes repeatedly. Break ties by leaf byte first, then internal nodes in creation order. First child is zero, second one. Write root-to-leaf paths low bit first in each byte, padding with zeros. A single distinct byte requires no path bits. Its frequency supplies the decoded length. The decoder buffers 32 bits at a time and resolves up to three bytes per prefix lookup. A majority byte has a one-bit code and can be expanded eight times at once. Long codes continue through the tree. The decoder verifies the histogram and final padding.
* ABS1 starts with magic ABS1. The first frame contains only an ABJ2 header and shared codebook with rank and row count zero. Each data frame contains UInt8 rank, UInt64 dimensions, UInt32 row count and ABJ2 row data.
* ABS2 uses the same frame layout with magic ABS2 and initial checksum state one. It requires exact durations and at least one data frame. Each data frame has rank one and a single encoded row. After the first frame its start must equal the preceding reconstructed endpoint. The decoder checks and omits that duplicate sample.
* Each frame contains a UInt32 tag, payload and UInt32 chained CRC32C. The high tag bit indicates Huffman compression. The low 31 bits give the stored payload size. The checksum is `crc32c(payload,previous ⊻ tag)`, starting with zero for ABS1 or one for ABS2. A zero tag and the last checksum end the stream.
