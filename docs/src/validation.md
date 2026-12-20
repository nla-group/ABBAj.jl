# Validation and performance

Run the tests from the repository root. The suite uses local fixtures and needs neither Python nor a GPU.

```sh
julia --project=. -t 4 -e 'using Pkg; Pkg.instantiate(); Pkg.test()'
julia --project=. -t 4 examples/workflows.jl
julia --project=. -t 4 benchmark/run.jl
```

## CUDA.jl and OpenCL

Use a separate environment for hardware tests. From the repository root on an NVIDIA host with a compatible driver, run the following commands. The first command adds the local checkout and optional packages to the specified environment.

```sh
julia --project=/path/to/cuda-env -e 'using Pkg; Pkg.develop(path=pwd()); Pkg.add(["CUDA","KernelAbstractions"])'
julia --project=/path/to/cuda-env -t 4 interop/check_cuda.jl
```

The CUDA test requires a functional Float64 GPU, disables scalar indexing and runs the same numerical checks as the CPU backend. It synchronizes before returning. The OpenCL equivalent is `interop/check_opencl.jl` with OpenCL.jl in place of CUDA.jl. Both check training, indexed search, compact code transfers, prefix scans and workspace dispatch. The CUDA job in CI runs only on manual request on a self-hosted runner labeled `cuda`.

## Reference data

The fixtures use [Python fABBA 1.5.5 at 33332e8](https://github.com/nla-group/fABBA/tree/33332e80ae2203cea939b8654b1c335d75466c33). They cover training and held-out sinusoids at two aggregation radii for all three joint variants. To regenerate, use the Python backend without compiled extensions, NumPy 2.5.5 and Python 3.12. From the repository root, run `python test/reference/generate.py` in that environment. Regeneration overwrites the reference arrays.

## Interpreting numerical differences

For each segment, interpolation SSE is limited by `tol * (intervals - 1) + eps(Float64)` up to roundoff. Each interior sample contributes its squared slope deviation weighted by its squared distance from the segment start. Updating the weighted mean and variance avoids rescanning every prefix of a straight line. Near the threshold the implementation checks the residuals directly. Grouping, integer codebooks and grid rounding introduce additional error.

## Symbol ordering

Norm ties and PCA directions can permute the alphabet. Compare per-symbol physical coordinates and reconstructed values as well as exact strings. The single-series k-means API retains its original signal standardization. The joint k-means backends use scaled pieces and a Julia RNG. Matching scikit-learn's exact labels or initialization is not guaranteed.

## Benchmarks

`benchmark/run.jl` reports median wall time and cumulative allocations for fitting, encoding and decoding over seven repetitions after warm-up. The other benchmarks use the inputs and commands in `benchmark/README.md`.

| Script | Measurement |
|---|---|
| `compare.jl` | Julia and fABBA on the same Float64 data, including reconstruction error before and after time alignment |
| `archives.jl` | Prepared search indexes, exact durations and ABJ1 file sizes |
| `lookup.jl` | Index construction, device lookup, parallel aggregation and ABJ2 packing |
| `inference.jl` | Buffer reuse, device calibration, round trips, entropy coding and streams |
| `inference.jl` with `kernels` | CPU and device fitting, serial and parallel decoding, continuous series |
| `inference.jl` with `clustering` or `streams` | Held-out error by training method, ordered frame writes at different worker counts |
| `inference.jl` with `adaptive` or `greedy` | PCA, convergence, routing and single-series greedy scans |
| `streamscale.jl` | Peak process memory with fixed block sizes and different stream lengths |

GPU timing includes host work, transfers and synchronization. Julia allocation counters exclude device memory. The archive tests time serialization in memory and measure the resulting files on disk. For the original sampling clock, the error calculation extends short rows with their final value and truncates long rows. The changed-row count records how often this adjustment was necessary.

## Building the documentation

```sh
julia --project=docs -e 'using Pkg; Pkg.develop(path="."); Pkg.instantiate()'
julia --project=docs docs/make.jl
```
