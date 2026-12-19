# ABBAj performance and reconstruction benchmarks

Run `julia --project=. -t 4 benchmark/run.jl` for a Julia-only smoke benchmark.
The comparison below is optional. It adds no Julia package dependencies.
Use a little-endian host, Julia 1.10 or newer, and Python 3.12 with NumPy,
psutil and the dependencies of [fABBA 1.5.5](https://github.com/nla-group/fABBA/tree/33332e80ae2203cea939b8654b1c335d75466c33).
Use the two local ABBAj project directories as separate Julia environments.
For example, in PowerShell from the updated repository:

```powershell
$base = "D:\baseline-ABBAj"
$ref = "D:\fABBA"
$work = Join-Path ([IO.Path]::GetTempPath()) "abbaj-bench"
$env:OPENBLAS_NUM_THREADS = $env:OMP_NUM_THREADS = $env:MKL_NUM_THREADS = "1"
julia --project=$base -e 'using Pkg; Pkg.instantiate()'
julia --project=. -e 'using Pkg; Pkg.instantiate()'
python benchmark/cases.py "$work/data" $ref
julia --startup-file=no --project=$base -t 4 benchmark/compare.jl "$work/data" "$work/before" 15
julia --startup-file=no --project=. -t 4 benchmark/compare.jl "$work/data" "$work/after" 15
$env:PYTHONPATH = $ref
python benchmark/reference.py "$work/data" "$work/pure" 7
python benchmark/analyze.py "$work/data" "$work/before" "$work/after" "$work/pure"
```

For the optional paired run with matching dependencies, run
`julia --startup-file=no --project=. -t 4 benchmark/paired.jl $base "$work/data"`.
It loads the baseline in a separate module, checks identical results,
and alternates timing order across 20 pairs. It writes `data/paired.csv`.
The five single-series tests time fit and inverse in one call. The large
case times only held-out encoding. The recorded pairs are in [paired.csv](paired.csv).

The reference script prints the loaded single-series compressor and joint
aggregator. Check their module names before labeling a run. To include a
compiled checkout, change `PYTHONPATH`, run the reference script into a
second directory (e.g. `"$work/cy"`) and append that directory to the
analysis command. Omit both Python **reference** runs to compare Julia
versions alone. Generation and analysis use NumPy and the local Beef files.
Run processes sequentially on an idle machine. Do not use Python's `-O` mode
as the scripts use assertions. Binary data and predictions go under the
temporary directory, not the package source.

## Workloads and measurements

* Seed 2026. Five single-series cases (f) measure fit-transform and inverse
  on one signal. Joint cases (J, Q, X) time fit-transform on training rows,
  transform on separate test rows and inverse on the test symbols with their
  actual starts. They include fABBA's 30 × 470 Beef train/test matrices,
  mixed waves, Gaussian noise and a 320,000-point JABBA case. Raw samples
  are identical Float64 values in C row order. Python uses one worker.
* Julia adds a 3 × 3 Beef tolerance/radius grid and four extra bit settings
  per quantized algorithm. `bits16v8` means 16 length bits and 8 value bits.
  Thread scaling uses the same rows and parameters. No data generation,
  I/O, metric calculation or first compilation is timed.
* After two warm-ups per timed phase, Julia collects 15 batch averages
  (target 5 ms, 1–256 calls per batch), Python seven individual samples.
  Each phase has a median, minimum and maximum in milliseconds.
  `sum_ms` adds the phase medians. It is a workflow estimate, not a
  separate end-to-end observation. GC can run in the measured intervals.
* Julia reports cumulative allocated bytes per call (`*_alloc`) and
  the reachable size of the encoding, starts and fitted model together
  (`retained`, via `Base.summarysize`). Python uses a separate tracemalloc
  run (`*_peak`), which can miss native allocations. Never divide the two
  metrics to claim a cross-language memory ratio. Process high-water marks
  printed by the scripts include runtime, libraries, compilation and inputs.
* `points_per_symbol` is the original sample count divided by symbol count.
  `byte_ratio` divides the original Float64 size by a hypothetical numeric
  payload. Each row has an 8-byte start and 4-byte symbol count. Labels
  occupy 1, 2 or 4 bytes according to vocabulary size. Floating centers
  use 16 bytes each. Quantized columns round each coordinate up to a whole
  byte and add 32 bytes per book for scales and offsets. The book is counted
  once per test batch. This excludes container headers, model settings,
  alphabet text and alignment. It is neither Julia heap size nor a JSON size.
* `rmse`, `mae` and `max_error` compare aligned rows. When length changes,
  linearly interpolate over normalized duration, keeping endpoints.
  `clock_rmse` instead truncates or extends with the last value, preserving
  the original sample clock. `changed_rows`, maximum absolute length change
  and mean absolute endpoint error quantify drift without realignment.
* Analysis writes `data/comparison.csv` and rejects Julia output changes
  using SHA-256 over row lengths, symbol arrays and physical centers, plus
  a byte comparison of decoded Float64 rows and their lengths. Python
  differences from the baseline are reported as `max_vs_baseline` on
  unmodified predictions (NaN if lengths differ). Empty fields are
  inapplicable. Timings are diagnostic and are never CI thresholds.

See [the measured results and limitations](REPORT.zh.md) and
[the complete table](comparison.csv).

## Archive and index measurements

After generating the inputs, run
`julia --project=. -t 4 benchmark/next.jl "$work/data"`.
This measures real ABJ1 files on held-out observations, checks serial and
threaded symbol equivalence and compares repeated 128-point transforms
against an explicit snapshot. See [the follow-up report](NEXT.zh.md).

## Device lookup, bit packing and shared aggregation buffers

Use the input generation command above. Set `$base` to a separate copy of
revision `822f816`. Run both commands with the script in the **new**
checkout. Without OpenCL, omit the final `opencl` argument and use
`--project=$base` and `--project=.` directly. For the hardware comparison
prepare two isolated environments, one per revision. Use the same
Julia, driver, device order, package versions and thread count.

```powershell
$old = Join-Path $work "old-device"
$new = Join-Path $work "new-device"
$setup = 'using Pkg; Pkg.develop(path=only(ARGS)); Pkg.add([PackageSpec(name="OpenCL",version="0.10.12"),PackageSpec(name="KernelAbstractions",version="0.9.48")])'
julia --project=$old -e $setup $base
julia --project=$new -e $setup .
julia --project=$new -t 4 interop/check_opencl.jl
julia --startup-file=no --project=$old -t 4 benchmark/phase4.jl "$work/data" "$work/p4before" before opencl
julia --startup-file=no --project=$new -t 4 benchmark/phase4.jl "$work/data" "$work/p4after" after opencl
julia --startup-file=no --project=. -t 4 benchmark/aggregation_pairs.jl $base "$work/data" "$work/aggregation_pairs.csv"
```

Each phase writes a row to `metrics.csv` in the corresponding output
directory. The [combined CSV](phase4.csv) adds a revision column. Empty
cells indicate inapplicable measurements. The `N` suffix means all Julia
threads. `fresh` includes upload and lookup. `build` measures creating the
snapshot. `reuse` excludes its construction. Device timings include CPU
segmentation, synchronization and data movement. `resident_bytes` counts
persistent array payload only. `alloc_bytes` measures cumulative Julia
allocations per call. No process or GPU peak is inferred. Check actual
archive sizes separately from in-memory read and write timings.

The [paired CSV](aggregation_pairs.csv) alternates version order in the
same process. It tests the original training segments and a fourfold
repetition to exercise many ties. Both versions must match serial labels
and seed order. See the [results and tradeoffs](PHASE4.zh.md).
