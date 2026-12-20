# Benchmarks

Run `julia --project=. -t 4 benchmark/run.jl` for a CPU benchmark with synthetic inputs. The [results](RESULTS.zh.md) cover training, encoding, reconstruction, file size and memory use.

| Experiment | Script | Measurements |
|---|---|---|
| Julia and Python fABBA | `compare.jl`, `reference.py`, `analyze.py` | [Timing and error](comparison.csv) |
| Alternating Julia runs | `paired.jl` | [CPU pairs](paired.csv) |
| Prepared encoders and exact durations | `archives.jl` | [Short queries and file sizes](RESULTS.zh.md) |
| Device lookup and bit packing | `lookup.jl` | [Lookup and archive costs](lookup.csv) |
| Parallel aggregation | `aggregation_pairs.jl` | [Aggregation pairs](aggregation_pairs.csv) |
| Reusable buffers, device inference and entropy coding | `inference.jl` | [Inference and storage](inference.csv) |
| Buffer reuse on long and short rows | `workspace_pairs.jl` | [Workspace pairs](workspace_pairs.csv) |
| Streaming with fixed blocks | `streamscale.jl` | [Process memory](streamscale.csv) |

## Inputs

Run the PowerShell commands from the ABBAj checkout. The input generator uses Python 3.12, NumPy and a local copy of [fABBA 1.5.5](https://github.com/nla-group/fABBA/tree/33332e80ae2203cea939b8654b1c335d75466c33). It writes little-endian Float64 rows in C order. The fixed seed is 2026. Use a separate checkout for each baseline and set `$base` to its path.

```powershell
$ref = Resolve-Path ../fABBA
$base = Resolve-Path ../ABBAj-baseline
$work = Join-Path ([IO.Path]::GetTempPath()) "abbaj-bench"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
julia --project=$base -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python benchmark/cases.py "$work/data" $ref
```

## Julia and fABBA

The recorded comparison uses Julia baseline `1bf1b92`. The Python reference requires psutil and the fABBA dependencies. To compare Julia versions alone, omit the Python reference run and the final directory argument to `analyze.py`. For a second Python backend, change `PYTHONPATH`, write to a separate directory and append that directory to the analysis command. Keep Python assertions enabled.

```powershell
julia --startup-file=no --project=$base -t 4 benchmark/compare.jl "$work/data" "$work/before" 15
julia --startup-file=no --project=. -t 4 benchmark/compare.jl "$work/data" "$work/after" 15
$env:PYTHONPATH = $ref
python benchmark/reference.py "$work/data" "$work/pure" 7
python benchmark/analyze.py "$work/data" "$work/before" "$work/after" "$work/pure"
julia --startup-file=no --project=. -t 4 benchmark/paired.jl $base "$work/data"
julia --project=. -t 4 benchmark/archives.jl "$work/data"
```

Single-series cases measure fitting and reconstruction on one signal. Joint cases fit on training rows and encode and decode separate test rows. The analysis checks Julia symbols, centers, row lengths and reconstructed samples against the baseline. The Python runs use one worker. Julia collects 15 batch averages after two warm-ups and Python collects seven individual samples.

| Field | Interpretation |
|---|---|
| `sum_ms` | Sum of separate timing medians. Round-trip benchmarks time the entire call. |
| `*_alloc`, `retained` | Julia cumulative allocations per call and reachable bytes in returned objects |
| `*_peak` | Python tracemalloc peak from a separate run. Native allocations may be missing. |
| `points_per_symbol` | Sample count divided by symbol count |
| `byte_ratio` | Float64 input bytes divided by estimated numeric payload. The estimate excludes headers, alphabet and model settings. |
| `rmse`, `mae`, `max_error` | Errors after linear interpolation onto a common time grid |
| `clock_rmse`, `changed_rows` | Error on the original clock after truncation or repeating the final value, and count of rows with changed lengths |
| `max_vs_baseline` | Maximum difference before alignment, or NaN for unequal lengths |

## Device and archive comparisons

Use baseline `822f816` for `lookup.jl` and `aggregation_pairs.jl`, or `a3e3ceb` for `inference.jl` and `workspace_pairs.jl`. The CSV labels `indexed` and `workspace` identify the corresponding implementations. Run the same script from the current checkout with both environments. For CPU measurements, use the two repository projects directly and omit the final `opencl` argument. For GPU measurements, create separate environments for each pair of checkouts.

```powershell
$case = "inference"  # or "lookup"
$old = Join-Path $work "$case-baseline"
$new = Join-Path $work "$case-current"
$setup = 'using Pkg; Pkg.develop(path=only(ARGS)); Pkg.add([PackageSpec(name="OpenCL",version="0.10.12"),PackageSpec(name="KernelAbstractions",version="0.9.48")])'
julia --project=$old -e $setup $base
julia --project=$new -e $setup .
julia --project=$new -t 4 interop/check_opencl.jl
julia --startup-file=no --project=$old -t 4 "benchmark/$case.jl" "$work/data" "$work/$case-before" before opencl
julia --startup-file=no --project=$new -t 4 "benchmark/$case.jl" "$work/data" "$work/$case-after" after opencl
```

Each run writes `metrics.csv`. The combined tables add the revision column. The median, minimum and maximum cover 15 samples after warm-up. GPU timings include transfers and synchronization. The `first_ms` field can include compilation and calibration. The `route` column identifies the selected backend or archive format. Persistent model arrays and device scratch buffers are reported separately from Julia allocations. Archive timings use encoded batches and in-memory buffers. Stream timings include encoding or reconstruction. File sizes come from complete files on disk.

## Training, prefix scans and continuous streams

Use `after` for both checkouts when comparing implementations that already have workspaces, ABJ3 and ABS1. The `kernels` mode uses the current checkout. Omit `opencl` for the CPU subset.

```powershell
julia --startup-file=no --project=$new -t 4 benchmark/inference.jl "$work/data" "$work/kernels" kernels opencl
foreach ($n in 8,128,1024) {
    julia --startup-file=no --project=. -t 4 benchmark/streamscale.jl $n continuous
}
```

The `fit` and `fit_transform` rows use JABBA with 16 centers and five iterations. The `endpoints` case repeats the 2,500 training rows eight times and uses XABBA with 64 centers and ten iterations. Rows and width describe training. Symbols, archive bytes, compression ratio and RMSE describe the held-out set encoded with exact durations and `entropy=:auto`. Initialization differs by backend. Host allocations exclude device memory. The `decode` rows use the same CPU-trained model and include ID mapping, transfers and synchronization. The scratch column counts resident samples, codes, starts and scan buffers.

The vector case concatenates 16 held-out rows of 20,000 samples. Route suffixes give the requested block size. Maximum differences use unpartitioned reconstruction as the reference. The continuous memory test streams repeated 16,384-sample vectors through XABBA with `max_len=4096`, checks the sample count and calculates error without retaining the decoded series. Output columns are input blocks, samples, file bytes, write and read seconds, write and read allocated bytes, peak process bytes, Float64 compression ratio and RMSE.

## Paired timings and stream memory

Each paired script checks output equality and alternates execution order over 20 pairs per case in one process. Choose the script matching the baseline. The stream benchmark runs each block count in a fresh process, writes a temporary file, verifies every decoded block and discards it. `Sys.maxrss()` includes compilation, warm-up and the Julia runtime.

```powershell
$pairs = if ($case -eq "inference") { "workspace_pairs" } else { "aggregation_pairs" }
julia --startup-file=no --project=. -t 4 "benchmark/$pairs.jl" $base "$work/data" "$work/$pairs.csv"
foreach ($n in 4,64,512) {
    julia --startup-file=no --project=. -t 4 benchmark/streamscale.jl $n
}
```
