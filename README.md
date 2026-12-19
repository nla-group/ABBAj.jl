# ABBAj

[![Build Status](https://github.com/nla-group/ABBAj.jl/actions/workflows/CI.yml/badge.svg)](https://github.com/nla-group/ABBAj.jl/actions)
[![License](https://img.shields.io/badge/License-BSD%203--Clause-blue.svg)](https://opensource.org/licenses/BSD-3-Clause)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.6286546.svg)](https://doi.org/10.5281/zenodo.6286546)

ABBAj approximates real-valued time series by line segments, then replaces each
segment with a symbol from a learned codebook. Keep the codebook and first value
with the symbols to reconstruct a series.

## Quick start

For this development version use Julia 1.10 or later and run
`julia --project=. -e 'using Pkg; Pkg.instantiate(); Pkg.test()'` in the checkout.
Start Julia with `julia --project=.` for the examples.

```julia
using ABBAj
x = 10 .+ load_sample()
s, book = fit_transform(x, 4, 0.1)
y = inverse_transform(s, book, first(x))

# Greedy fABBA aggregation, with no fixed number of clusters
symbols, model = fit_transform(x; tol=0.01, alpha=0.2, sorting="2-norm")
decoded = inverse_transform(String(symbols), model, first(x))
```

## Joint encoding

Use one codebook across training and test series. JABBA learns shared
representatives. QABBA quantizes their lengths and increments. XABBA
quantizes lengths and absolute endpoints. All three use native Julia
arrays and threads. Python is only needed to regenerate reference fixtures.

```julia
using ABBAj
t = range(0,12; length=120)
train = [sin.(t), cos.(t)]
model = fit(JABBA(tol=0.01, alpha=0.1), train; n_jobs=2)
encoded, starts = transform(model, [sin.(t .+ 0.1)])
reconstruction = inverse_transform(encoded, model, starts)
features = symbol_counts(encoded, model; normalize=true)
```

Use `QABBA(bits_for_len=8, bits_for_inc=16)` or `XABBA()` in the same
workflow. Dense arrays use the last dimension for time by default.
Held-out sequences can change duration. See [joint encoding](docs/src/joint.md)
and [quantization and data exchange](docs/src/quantization.md) for details.

## Choosing parameters

The positional API retains the original standardized, threaded k-means path.
The requested k is an upper bound when fewer distinct pieces exist.
The keyword API compresses the original samples. For a segment of w intervals,
the allowed sum of squared interpolation errors is `tol * (w - 1)` plus roundoff.
This bound applies before grouping. Larger tolerances allow greater deviations.
The radius `alpha` applies in the two-dimensional feature space scaled by
population standard deviations, with length weighted by `scl`.
Choose `sorting` from `"2-norm"`, `"1-norm"`, `"lexi"`, `"norm"`, or `"pca"`.
Ties and floating-point differences can change symbol order across implementations.
`max_len=1` forces one interval per piece. The unlimited setting is `-1`.

Use `fillna(x, :bfill)` before saving the first value if it can be missing.
The keyword API accepts `fillm=:bfill` (default), `:ffill`, `:zero`, `:mean`,
`:median` or `:error`. A custom `alphabet_set` can be a string of distinct characters.

## Codebook exchange

`codebook_dict(model)` returns independent arrays in the fABBA schema v1
format. Encode this dictionary using your JSON library. To decode, pass the
parsed dictionary to `codebook_from_dict` and keep symbols and the starting
value separately. Backend-specific aggregation diagnostics are omitted.

## Migration from 0.1.1

The decoder takes an original-unit starting value and defaults to zero.
Codebooks now contain original-unit increments, eliminating shared scaling state.
Regenerate old models and save the first sample with each encoding.
`quantize` returns a copy and rounds cumulative durations half up.
Julia 1.10 is the new minimum.

## Indexed encoding and archives

```julia
using ABBAj
train = [sin(i/6+j) for j in 1:6, i in 1:256]
test = [cos(i/6+j) for j in 1:3, i in 1:256]
enc = prepare_encoder(fit(XABBA(tol=.001,alpha=.1),train; n_jobs=2))
batch, starts = transform(enc,test; exact_lengths=true)
io = IOBuffer()
bytes = save_archive(io,batch,enc; packed=true)
stored, model = load_archive(seekstart(io))
@assert size(inverse_transform(stored,model)) == size(test)
```

Use `packed=true` for ABJ2 bit streams. The default writes ABJ1 and the
reader accepts either format. For repeated Float64 device lookup, load
KernelAbstractions and use `prepare_encoder(backend, model; search=:auto)`.
See the [GPU, archive and memory measurements](benchmark/PHASE4.zh.md).

Exact durations cost additional bytes. The default keeps the existing
symbol-only timing behavior. See [archives and acceleration](docs/src/archives.md)
for the binary layout, parallel training, pinned Beef files and optional
KernelAbstractions lookup. [Python adapters](interop/README.md) cover FAISS
and trusted single-series pickle migration. See [measurements](benchmark/NEXT.zh.md)
for actual file sizes and the cost of preserving timing.

## Validation

```sh
julia --project=. -t 4 examples/workflows.jl
julia --project=. -t 4 benchmark/run.jl
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```

Tests use local fixtures and require no Python installation. For a
reproducible reference run, see [validation](docs/src/validation.md).
For performance comparisons, memory definitions, reconstruction error
and the full measurements, see [the benchmark guide](benchmark/README.md)
and [the results in Chinese](benchmark/REPORT.zh.md).

To load the optional JSON extension install JSON.jl 1.x in the calling
environment and use `using ABBAj, JSON`. The single-series decoder uses
fABBA schema v1. Joint encoders use an ABBAj-specific schema v2.

## References

Elsworth, S., Güttel, S. ABBA: adaptive Brownian bridge-based symbolic aggregation of time series. Data Min Knowl Disc 34, 1175–1200 (2020). https://doi.org/10.1007/s10618-020-00689-6

Chen, X. and Güttel, S. (2023). An efficient aggregation method for the symbolic representation of temporal data. https://doi.org/10.1145/3532622
