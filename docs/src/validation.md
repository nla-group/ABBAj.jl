# Validation and performance

Run from the repository root. Tests run without Python or downloaded datasets.

```sh
julia --project=. -t 4 -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. -t 4 examples/workflows.jl
julia --project=. -t 4 benchmark/run.jl
```

The baseline is [Python fABBA 1.5.5 at 33332e8](https://github.com/nla-group/fABBA/tree/33332e80ae2203cea939b8654b1c335d75466c33).
The checked-in joint fixtures contain training and held-out sinusoids
at two aggregation radii for all three joint variants. To regenerate,
use the Python backend without compiled extensions, NumPy 2.5.5 and
Python 3.12. From the repository root, run
`python test/reference/generate.py` in that environment. Review the
fixture diff before accepting changes. The test runner never regenerates it.

## Interpreting numerical differences

For each segment, interpolation SSE is limited by
`tol * (intervals - 1) + eps(Float64)` up to roundoff. Each interior
sample contributes its squared slope deviation weighted by its squared
distance from the segment start. Updating the weighted mean and variance
avoids rescanning every prefix of a straight line. Near the threshold the
implementation checks the residuals directly. Grouping, integer codebooks
and grid rounding introduce additional error.

Norm ties and PCA directions can permute the alphabet. Compare per-symbol
physical coordinates and reconstructed values as well as exact strings.
The single-series k-means API retains its original signal standardization.
The joint k-means backends use scaled pieces and a Julia RNG. Matching
scikit-learn's exact labels or initialization is not guaranteed.

## Benchmark protocol

The benchmark script warms each function, then reports median wall time
and allocated bytes over seven repetitions for linear signals and
16 series of 20,000 points. It separates fitting, encoding and decoding.
Compare the same Julia version, CPU, thread count and parameters. Avoid
hard timing thresholds in CI. Thread scheduling overhead can dominate
small inputs.

For cross-language measurements see `benchmark/README.md` and
`benchmark/comparison.csv` in the source distribution. The comparison
uses shared Float64 data, separate joint training and test sets, and
reports both clock-preserving and duration-normalized reconstruction errors.
Allocated bytes, retained object sizes, traced peaks and the estimated
numeric payload measure different things. Use the phase allocation columns
to compare Julia implementations, not the Python peak columns.

Held-out encoding visits duration groups in increasing order of distance
and searches sorted values within each group. Equal rounded Euclidean
distances keep the first original center. Small queries use a direct scan.
The index is shared by workers. Use `prepare_encoder` to reuse a snapshot
across calls. Calling transform on a mutable fitted book rebuilds the index.
The test suite checks indexed results against exhaustive lookup, including
equal distances, duplicate centers and extreme values.

For the device and archive comparison, run `benchmark/phase4.jl` as
described in `benchmark/README.md`. The 15-sample medians separate
preparation, one-shot and repeated transforms. GPU timings include host
work and synchronization. Julia allocations exclude GPU storage. The
resident byte column counts only the persistent device array payload.
Archive timings measure in-memory serialization and parsing. Compression
ratios use complete files on disk. Reconstruction error compares samples
on the original clock, extending a short row with its last value and
truncating a long one. Inspect changed row counts alongside this error.

## Compatibility scope

Julia 1.10 is the minimum. The optional kernel extension supports
Float64 nearest-center lookup. The optional Python adapters cover FAISS
clustering and trusted single-series pickle conversion. See
[Archives and acceleration](archives.md) for constraints. Core package
tests require neither Python, network access to datasets nor a GPU.
Native archives and v2 JSON codebooks preserve inference settings.
A JSON codebook alone does not include symbols, starts or durations.
