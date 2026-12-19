# Changelog

## 0.2.0 (unreleased)

### Breaking changes

- Julia 1.10 is the minimum supported version.
- Decoding starts in original units, defaulting to zero. Regenerate old
  codebooks because the prior decoder relied on the last fit's global state.
- k is an upper bound on the number of distinct piece clusters. Empty,
  invalid and nonfinite inputs are checked. Quantization copies its input
  and rounds cumulative durations half up.

### Added

- Device-resident encoder snapshots and exact indexed lookup for Float64
  KernelAbstractions backends, with an explicit full scan option.
- Opt-in ABJ2 bit packing for symbol IDs, quantized columns and exact
  durations. The default writer keeps ABJ1 compatibility.
- Shared in-place bucket sorting and label buffers for threaded aggregation.

- Prepared encoder snapshots, optional exact durations, ABJ1 archives and
  deterministic parallel sorting and aggregation for independent widths.
- Explicit Beef dataset loading, KernelAbstractions lookup, custom clustering
  callbacks, fastQABBA and fastXABBA presets, and optional Python adapters for FAISS and trusted v1 pickles.
- A Pkg test workspace, Aqua checks and CPU backend extension CI.

- Native radius aggregation, five sorting modes, custom alphabets, fill
  policies, partitioned compression, interpolation and patch utilities.
- JABBA, sampled k-means, QABBA and XABBA. Reusable fitted models, integer
  codebooks, threaded batches, multichannel layouts and storage estimates.
- Optional JSON extension. Python single-series v1 and Julia joint v2
  dictionaries have distinct schemas.
- Offline reference tests, examples, benchmarks and executable documentation.

### Fixed

- Module loading on Julia 1.13, constant signals, shared model state,
  nonzero starts, zero-length segments, noncontiguous labels and tests
  that previously rewrote tracked data.
