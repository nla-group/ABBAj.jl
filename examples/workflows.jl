using ABBAj

# A signal, its original-unit starting value and a self-contained decoder.
t = range(0,12; length=120)
x = 10 .+ sin.(t)
s, book = fit_transform(x; tol=.01,alpha=.2)
y = inverse_transform(s,book,first(x))
@assert first(y)==first(x) && length(y)==length(x)

# Keep test rows out of model selection and fitting.
train = [sin.(t),cos.(t)]
held = [sin.(t .+ .1)]
for alg in (JABBA,QABBA,XABBA)
    batch, model = fit_transform(alg(tol=.01,alpha=.1),train;n_jobs=2)
    z, starts = transform(model,held)
    decoded = inverse_transform(z,model,starts)
    features = symbol_counts(z,model;normalize=true)
    @assert only(decoded)[1]==first(starts)
    @assert sum(features) ≈ 1
    println(alg, "  centers=", size(centers(model),1),
            "  training bits=", compute_storage(batch,model),
            "  held-out duration=",length(only(decoded)))
end

# Numeric arrays need no imaging or plotting dependency.
img = reshape(UInt8.(1:24),2,4,3)
symbols, info = image_compress(img;tol=0,alpha=0)
@assert image_decompress(symbols,info)==img
