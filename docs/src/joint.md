# Joint encoding

## Train once, encode held-out data

Use a matrix with series in rows or a vector of vectors for different durations. A batch contains the starting values and shape of the encoded input. Encoding another batch leaves both the fitted model and earlier batches untouched.

```@example joint
using ABBAj
t = range(0, 12; length=120)
training = [sin.(t), cos.(t)]
held = [sin.(t .+ 0.1)]
cfg = JABBA(tol=0.01, alpha=0.1)
b, m = fit_transform(cfg, training; n_jobs=2)
before = centers(m)
z, starts = transform(m, held)
y = inverse_transform(z, m, starts)
@assert centers(m) == before
@assert first(only(y)) == first(starts)
(length.(b), starts, length.(y))
```

Call `fit(cfg, training)` when you only need the model. With a shared codebook, the columns returned by `symbol_counts(z, m; normalize=true)` represent the same symbols across batches. Keep the trained codebook with the symbols. Separately fitted alphabets can assign the same character to different centers.

```@example joint
features = symbol_counts(z, m; normalize=true)
@assert sum(features) ≈ 1
features
```

## Model fitting

- For `init=:agg`, scale segment lengths and increments by their population standard deviations. Weight length by `scl`. Joint models use the first group member as representative. Single-series fABBA averages each group. With `scl=0`, joint lengths use group averages.
- `alpha=nothing` or `auto_digitize=true` computes `(30 * (N-P) * tol^2 / (eta^4 * N))^0.25`, where N is the total sample count, P is the segment count and eta defaults to 3. Inspect `m.alpha`.
- On the CPU, `init=:kmeans` uses ParallelKMeans on scaled pieces. `init=:sampled` (also `"f-kmeans"`) uses a fraction `r` of rows, assigns all pieces to the nearest sampled centers and recomputes the means. `fastABBA(k=4, r=0.5)` selects this mode. `k` is an upper bound. The RNG is local to each fit. The defaults are k=2, r=0.5, max_iter=10 and random_state=2022 for JABBA, 42 for QABBA and XABBA.
- Held-out matching uses nearest centers in physical coordinates. Ties select the first center. No distance matrix of size pieces × centers is built. Re-encoding the training set can differ from its original greedy assignment.

## Input and output layouts

| Input | Encoding | Default reconstruction |
|---|---|---|
| Vector of numbers | One or more contiguous chunks | Concatenated vector |
| Vector of vectors | One sequence per vector | Vector of vectors |
| Matrix | One sequence per row | Matrix for unchanged durations, otherwise a vector of rows |
| Higher-rank array | Last dimension is time, preceding axes flattened in row-major order | Original shape |
| Higher rank, `last_dim=false` | First axis indexes samples, remaining axes flattened in row-major order | Original shape |

Use `restore_shape=false` for natural durations or `restore_shape=true` to force dense arrays back to their input dimensions. Short rows are padded with the final value. `trim_method=:keep_ends` retains the last value when truncating. `:pad` takes the first required samples. These are the respective defaults for JABBA/QABBA and XABBA.

## Partitioning and threading

Start Julia with `-t 4`. Use `n_jobs=1` (default), a positive task limit or `-1` for the current thread count. Workers process independent rows and merge results in input order. For large batches, [parallel aggregation](archives.md) can process independent duration groups concurrently. To compare thread counts on a single vector set a fixed `partition`.

### Chunk boundaries

Single-series `compress` and `fit_transform(x; ...)` with explicit partitioning share endpoints. Joint models split a numeric vector into disjoint chunks, each with its own start. The default joint chunk count follows n_jobs and is capped at half the sample count. `partition_rate` instead uses the capped rounded value of exp(1/rate) times the job count. Multi-row arrays always use their existing rows.

```@example joint
x = sin.(range(0, 10; length=103))
b3, m3 = fit_transform(JABBA(partition=3, max_len=1, alpha=0), x; n_jobs=2)
@assert inverse_transform(b3,m3) ≈ x
length.(b3)
```

## Parameter defaults

JABBA and QABBA default to `tol=0.2`, automatic alpha, `sorting="norm"`, `scl=1`, `max_len=-1`, `fillna=:ffill`, `alphabet_set=0` and `last_dim=true`. XABBA starts with `alpha=0.1`. Sorting modes and alphabet options are shared with the single-series path. Invalid or infinite samples are rejected. Filling happens before partitioning a single numeric vector.

## One long series

`compress(x;n_jobs=4)` preserves serial greedy boundaries when neither partition option is set. For joint fitting and transformation specify `partition=1` to keep a vector as one series regardless of worker count. Single rows above 16,384 samples can reuse parallel greedy probes. The temporary width table uses two bytes per interval and a workspace can reuse it. If three probes all span 256 intervals, the scanner skips the table and follows the serial chain. Explicit partitions retain their independent boundaries. For bounded input windows see [continuous streams](pipeline.md).
