# Archives and acceleration

## Reuse a fitted encoder

A prepared encoder owns a deep copy of the fitted book and a read-only
lookup table. Build it once per model. Share it between tasks without
mutating its fields. Rebuild it after retraining to pick up new centers.

```@example archive
using ABBAj
train = [sin(i/6+j) for j in 1:6, i in 1:256]
test = [cos(i/6+j) for j in 1:3, i in 1:256]
m = fit(XABBA(tol=.001, alpha=.1),train; n_jobs=2)
enc = prepare_encoder(m)
batch, starts = transform(enc,test; n_jobs=2,exact_lengths=true)
y = inverse_transform(batch,enc)
@assert size(y) == size(test)
sum(length,batch)
```

Pass `exact_lengths=true` to joint fit-transform or transform to keep the
original number of intervals in each segment. Decoding a complete
`EncodedBatch` uses them automatically. Passing only its symbol rows
discards the timing information. This option preserves sample positions
and row lengths. Quantization and aggregation can still affect values.
The default stores only symbols, starts and layout.

## Measure an actual file

```@example archive
mktempdir() do dir
    path = joinpath(dir,"example.abj")
    legacy = save_archive(IOBuffer(),batch,enc)
    bytes = save_archive(path,batch,enc; packed=true)
    b, restored = load_archive(path)
    @assert bytes == filesize(path)
    @assert inverse_transform(b,restored) == y
    @assert transform(restored,test)[1] == batch
    (; legacy, bytes, ratio=sizeof(test)/bytes)
end
```

The default writer produces ABJ1 for older readers. Pass `packed=true` to
write ABJ2. The current reader detects both. Packing changes the physical
representation without changing the symbols, center values or durations.
A small file can grow slightly due to per-row tags and padding. Compare
actual bytes with `sizeof(test)` for a dense Float64 matrix. The logical
estimate from `compute_storage` excludes parts of the file.

The archive contains a joint batch and the inference settings required
to encode more observations. It preserves integer codebooks, custom
alphabets and the original layout. It does not save training state, RNGs
or device indexes. An IOBuffer works in place of a path. A path write
replaces existing contents. Read limits default to 256 MiB and 50 million
samples. Both file and decoded data must fit into memory. Use
`max_bytes` and `max_samples` to adjust the limits for trusted data.
CRC32C detects accidental damage and provides no authentication.

### ABJ1 layout

All multibyte numbers are little-endian. Fields appear in the following order.

* Four ASCII magic bytes ABJ1. Four UInt8 fields indicate representation
  (1 joint, 2 quantized, 3 endpoint), flags, rank and fill policy.
  Flag bits 0, 1 and 2 mean last axis is time, pad trimming and exact widths.
  Fill codes 1 through 6 select error, zero, mean, median, ffill or bfill.
* UInt64 dimensions, then Float64 tolerance and alpha (-1 for absent),
  Int64 maximum length and partition count, and Float64 partition rate.
  Zero denotes an absent count or rate.
* UInt32 alphabet and row counts. Each symbol is a UInt32 Unicode scalar.
  Floating centers are two column-major Float64 columns. Each packed
  column has a UInt8 bit count, Float64 scale and offset, and signed
  codes in the smallest of Int8, Int16 or Int32 that holds the column.
* Each row contains a Float64 start, UInt32 symbol count, zero-based IDs
  in UInt8, UInt16 or UInt32 according to alphabet size, followed when
  enabled by one positive unsigned LEB128 interval count per ID.
* A UInt32 CRC32C over every preceding byte ends the file.

### ABJ2 layout

Start with the ABJ1 layout and change the magic to ABJ2. Keep the header,
alphabet, floating centers and CRC32C. The following streams each start on
a byte boundary. Append each integer least significant bit first, filling
the low bits of a byte first. The unused high bits of the last byte must
be zero. For example, the three-bit values 1, 2, 7, 4 yield bytes D1 09.

* Each quantized column keeps its bit count, scale and offset. Write its
  signed two's complement codes using exactly the specified 2–32 bits.
* In a row with alphabet size `k`, store each zero-based ID in
  `max(1, ndigits(k-1; base=2))` bits. Codes at or above `k` are invalid.
* If exact durations are enabled, follow the IDs with a UInt8 tag per row.
  A tag of 1–32 gives the unsigned bit width of each positive duration.
  Use the bit length of the row maximum when the padded stream fits in
  the same space as unsigned LEB128 or less. Otherwise, including when
  the maximum requires more than 32 bits, write tag zero and ABJ1-style
  unsigned LEB128 values.

## Training and optional devices

For 16,384 segments or more with multiple Julia threads, norm and
lexicographic aggregation can partition by duration when scaled widths
are farther apart than the radius. Each worker sorts and groups independent
buckets in disjoint spans of a shared permutation. Workers read the
original features directly. The bucket ID buffer is reused for seed
ownership and final labels. Groups with at least 2,048 nonnegative
Float64 norms use stable byte-wise radix sorting. This step borrows the
label buffer before any groups write labels. Smaller groups and
lexicographic ordering use comparison sorting. Ties use the original index. Overlapping
durations, more than 1,024 groups, unsupported orderings, small batches
and ambiguous boundary matches use the serial aggregation path.

After installing KernelAbstractions and a device package in the calling
environment, pass the device backend as the first argument to transform.

```julia
using ABBAj, KernelAbstractions, OpenCL
backend = OpenCLBackend()
gpu = prepare_encoder(backend,m; search=:auto)
batch, starts = transform(gpu,test; n_jobs=4,exact_lengths=true)
@assert batch.rows == transform(m,test)[1].rows
# A single call can build and upload a temporary index.
once, _ = transform(backend,m,test; search=:indexed)
```

Keep the same device and context active while using a prepared encoder.
Its snapshot owns the device storage. Drop references when finished and
let the backend reclaim it. To change devices, prepare a new encoder.
Loading an archive restores a host model suitable for a fresh upload.

* `search=:auto` scans fewer than 32 centers and indexes larger books.
  Force `:scan` or `:indexed` to compare on a specific device.
* The index packs sorted durations, group offsets, sorted values and
  original IDs into one Float64 buffer for a single upload. Offsets and
  IDs fit exactly. For each query, the kernel visits duration groups by
  distance, starting each value search at its binary insertion point.
  Strict distance bounds retain ties in original center order.
* Only nearest-center lookup runs on the device. CPU segmentation uses
  `n_jobs`. Each call transfers features and returns IDs to the host.
  The backend must support Float64. Compilation, synchronization and
  transfers can outweigh the saved work. Compare with threaded CPU
  encoding on your actual batch size.

Run `include("test/kernel.jl")`
from the repository root and then `check_backend(backend)` to test against
the ordinary CPU lookup. A CPU kernel check alone does not validate a GPU.
The optional `interop/check_opencl.jl` script enumerates the actual OpenCL
devices and verifies each Float64-capable backend. Supply the directory
from `benchmark/cases.py` to time the complete host-to-host transform too.
The OpenCL check uses OpenCL.jl 0.10.12 and KernelAbstractions 0.9.48.
CUDA.jl users can pass `KernelAbstractions.get_backend(CUDA.zeros(Float64,1))`
instead. CUDA.jl and FAISS GPU require separate validation.

## Clustering and Python interoperation

`fastQABBA()` and `fastXABBA()` are single-series presets using one
partition, alpha 0.5, seed 2022, sampling fraction 1 and two maximum
iterations. For these presets `init=:kmeans` selects sampled clustering.
They use the ordinary Julia fit-transform and batch APIs. These settings
approximate the experimental Python variants. Exact scikit-learn RNG and
label agreement are not guaranteed.

Joint fit and fit-transform accept a `clusterer` callback with
`init=:kmeans`. It receives a scaled Float64 matrix and a maximum number of
groups. Return one integer in 1 through k per segment. Julia computes
physical centers, encodes and optionally quantizes the result. See
`interop/README.md` for an optional FAISS adapter and an offline converter
for trusted single-series fABBA pickles.

## Beef dataset

```julia
train, test = load_beef("data/beef"; fetch=true)
```

The first explicit fetch downloads two fixed NPY files from the fABBA
revision used in the reference tests. Subsequent calls verify the local
SHA-256 digests before reading. Pass a local fABBA checkout's
`fABBA/jabba/data` directory to work entirely offline. This reader is
specific to the pinned Beef files. No dataset is downloaded on import.
