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

## References

Elsworth, S., Güttel, S. ABBA: adaptive Brownian bridge-based symbolic aggregation of time series. Data Min Knowl Disc 34, 1175–1200 (2020). https://doi.org/10.1007/s10618-020-00689-6

Chen, X. and Güttel, S. (2023). An efficient aggregation method for the symbolic representation of temporal data. https://doi.org/10.1145/3532622
