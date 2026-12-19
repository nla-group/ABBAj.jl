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

## Compatibility scope

The package targets Julia 1.10 and later 1.x releases. Core routines run
on CPU. No Python runtime, GPU/FAISS bindings, external dataset downloaders,
estimator plug-ins or Python pickle readers are included. Serialized
codebooks only carry inference information. The API returns Julia tuples
and separate model objects. Preserve starts and batch shapes separately.
