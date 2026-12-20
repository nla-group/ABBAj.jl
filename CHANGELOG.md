# Changelog

## 0.2.0 (unreleased)

### Breaking changes

- ABBAj now requires Julia 1.10 or later.
- Codebooks store increments in original units. Regenerate models fitted with 0.1.1 and pass the original first sample to `inverse_transform`. The default start is zero.
- The cluster count `k` is an upper bound when fewer distinct segments exist.
- `quantize` copies its input and rounds cumulative durations half up.

### Added

- Radius aggregation with five sorting modes, custom alphabets, missing-value policies and partitioned compression.
- Shared codebooks for JABBA, QABBA and XABBA, sampled k-means, custom clustering callbacks and the fastQABBA and fastXABBA presets.
- Threaded aggregation for independent duration groups, prepared search indexes and reusable buffers for `transform!`, `inverse_transform!` and `reconstruct!`.
- Optional KernelAbstractions support for device segmentation, PCA sorting, radius aggregation, full and sampled K-means with adaptive stopping, nearest-center search, parallel prefix scans and CPU/GPU selection.
- Training-signal scoring for long increment codebooks, compact GPU transfers and native CUDA.jl tests.
- Exact segment durations, ABJ1 archives, ABJ2 bit packing, ABJ3 Huffman coding with multi-symbol decoding, blockwise ABS1 streams and continuous ABS2 streams with parallel greedy segmentation, ordered compression and configurable input limits.
- JSON codebook exchange, Beef dataset loading, FAISS adapters and conversion of trusted single-series pickles.
- A Pkg test workspace, offline reference fixtures, Aqua checks and executable documentation.

### Fixed

- Independent models retain their own scaling and starting values.
- Compression and decoding handle constant signals, nonzero starts and noncontiguous labels. Invalid inputs and zero-length segments raise errors.
- The package loads on Julia 1.13. Tests no longer overwrite tracked files.
