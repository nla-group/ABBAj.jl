# Quantization and data exchange

QABBA encodes each segment's increment. XABBA stores the absolute endpoint and interpolates from the preceding endpoint. Changing the start of a QABBA encoding translates the reconstruction. For XABBA it only changes the first segment up to the first stored endpoint.

```@example packed
using ABBAj
x = [0., 1., 2.]
for method in (QABBA, XABBA)
    b, m = fit_transform(method(bits_for_len=8,bits_for_inc=16), x)
    println(method, " ", inverse_transform(b, m, [10.]))
end
```

Lengths and values have independent affine grids. The default storage types are Int8 and Int16. Widths 2–32 are supported, using the smallest of Int8, Int16 and Int32 that fits. The historical name `bits_for_inc` controls endpoint precision for XABBA. A constant column uses zero codes and a constant offset. At prediction time the codebook is decoded once per batch. Cumulative duration rounding restarts for each row. Integer quantization and duration rounding can both introduce error.

```@example packed
q = quantize_values([-2., -0.3, 0.7, 3.]; bits=8)
(q.codes, q.scale, q.offset, dequantize(q))
```

## Storage units

`compute_storage(batch, model)` returns estimated bits for logical center widths, labels, starting values and the four Float64 grid parameters of packed codebooks. By default each start costs 64 bits, and labels cost at least 8 bits. Select `symbol_bits` explicitly for a packed representation. This estimate excludes shape, character maps and container overhead. `save_archive(...; packed=true)` packs quantized columns and symbol IDs into [ABJ2 files](archives.md). Measure a saved file with `filesize` and a Julia object with `Base.summarysize`.

## Reusing a model

`codebook_dict` produces independent data. Version 1 is a decoder compatible with the Python fABBA single-series schema. The optional backend diagnostics are omitted on import and empty on export. Version 2 is specific to ABBAj and retains joint transform settings, mode, alphabet, physical or integer centers and affine maps. The decoder can reuse the fitted centers without retraining. Save the corresponding symbols, starts and layout separately.

```@example packed
training = [[1.,2.,4.,3.], [4.,3.,1.]]
b, model = fit_transform(XABBA(), training)
restored = codebook_from_dict(codebook_dict(model))
@assert inverse_transform(b,restored) == inverse_transform(b,model)
compute_storage(b, model)
```

Install JSON.jl 1.x in your calling environment and load it to enable the optional extension. Both file paths and IO streams are supported. Reading or writing codebooks does not require a Python runtime.

```julia
using ABBAj, JSON
save_codebook("model.json", model)
restored = load_codebook("model.json")
rows = String.(b)
decoded = inverse_transform(rows, restored, b.starts)
```

Passing raw strings with starts returns separate rows, since shape information is only present on an EncodedBatch.

## Images and higher-dimensional data

```@example packed
img = reshape(UInt8.(1:24), 2,4,3)
s, info = image_compress(img; tol=0, alpha=0)
@assert image_decompress(s,info) == img
b, meta = general_compress(JABBA(tol=0,alpha=0), img)
@assert general_decompress(b,meta;int_type=true) == img
size(general_decompress(b,meta))
```

`image_compress` flattens numeric images in row-major order and optionally standardizes the full image. `general_compress` flattens dimensions after the first one and uses per-column normalization across samples. Disable normalization with `adjust=false`. Image decoding defaults to rounded, clipped UInt8 values. General decoding defaults to Float64. Use `int_type=false` for floating point values outside the byte range.
