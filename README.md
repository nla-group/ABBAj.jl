# ABBAj.jl

[![Build Status](https://github.com/nla-group/ABBAj.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/nla-group/ABBAj.jl/actions) [![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause) [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6286546.svg)](https://doi.org/10.5281/zenodo.6286546)

ABBAj converts a time series into a sequence of symbols. Each symbol represents a line segment in a learned codebook. To reconstruct the series, keep the codebook and the first sample together with the symbols.

## Quick start

ABBAj requires Julia 1.10 or later. From the repository root, run `julia --project=. -e 'using Pkg; Pkg.instantiate()'` and start Julia with `julia --project=.`.

```julia
using ABBAj

x = 10 .+ load_sample()
symbols, book = fit_transform(x; tol=0.01, alpha=0.2)
y = inverse_transform(symbols, book, first(x))
```

The keyword form groups segments by radius. To fit up to four clusters with k-means on standardized samples, use `fit_transform(x, 4, 0.1)`. The [parameter guide](docs/src/index.md) explains the error tolerance, scaling and missing-value policies.

## Shared codebooks

Fit a model on training rows and use it to encode new observations. `JABBA` stores segment lengths and increments. `QABBA` quantizes both coordinates. `XABBA` quantizes lengths and absolute endpoints. With `exact_lengths=true`, reconstruction preserves each segment's original duration.

```julia
using ABBAj

train = [sin(i/6+j) for j in 1:6, i in 1:256]
test = [cos(i/6+j) for j in 1:3, i in 1:256]
model = fit(QABBA(tol=0.001, alpha=0.1), train)
batch, starts = transform(model, test; exact_lengths=true)
y = inverse_transform(batch, model)
features = symbol_counts(batch, model; normalize=true)
```

The [joint encoding guide](docs/src/joint.md) covers variable-length inputs, array layouts and threading. For existing models from 0.1.1, retrain the codebook and store the first sample in original units.

## Repeated calls and storage

A `CodecWorkspace` reuses the model index and output buffers. Give each concurrent caller its own workspace. The next encoding overwrites the borrowed batch, so save it or copy it first.

```julia
ws = CodecWorkspace(model)
dest = similar(test)
b, _ = transform!(ws, test; exact_lengths=true)
inverse_transform!(dest, ws, b)

io = IOBuffer()
save_archive(io, b, model; entropy=:auto)
stored, restored = load_archive(seekstart(io))
@assert inverse_transform(stored, restored) == dest
```

[Binary archives](docs/src/archives.md) contain both the model and the encoded batch. Use `compress_stream(io,model,source;continuous=true,n_jobs=4)` to preserve segments across input blocks while encoding frames in parallel. The [device and streaming guide](docs/src/pipeline.md) covers device PCA, adaptive K-means, parallel greedy segmentation and workspace memory limits. [Codebook exchange](docs/src/quantization.md) describes the JSON schemas. The [Python adapters](interop/README.md) support FAISS clustering and conversion of trusted single-series pickles.

## Tests and benchmarks

```sh
julia --project=. -t 4 -e 'using Pkg; Pkg.test()'
julia --project=. -t 4 examples/workflows.jl
julia --project=. -t 4 benchmark/run.jl
```

Tests use local fixtures. The [validation guide](docs/src/validation.md) covers numerical checks and optional hardware tests for CUDA.jl and OpenCL.jl. The [benchmark scripts](benchmark/README.md) reproduce the [performance and reconstruction measurements](benchmark/RESULTS.zh.md).

## References

Elsworth, S., Güttel, S. ABBA: adaptive Brownian bridge-based symbolic aggregation of time series. Data Min Knowl Disc 34, 1175–1200 (2020). https://doi.org/10.1007/s10618-020-00689-6

Chen, X. and Güttel, S. (2023). An efficient aggregation method for the symbolic representation of temporal data. https://doi.org/10.1145/3532622
