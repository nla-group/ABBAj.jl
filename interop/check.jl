# Run with a Julia environment containing ABBAj and JSON, and a trusted Python executable.
using ABBAj, JSON, Test
include("faiss.jl")

python = isempty(ARGS) ? "python" : first(ARGS)
x = [sin(i/4+j) for i in 1:10, j in 1:400]
cfg = JABBA(init=:kmeans,k=4,tol=.001)
b,m = fit_transform(cfg,x;clusterer=faiss_clusterer(python),exact_lengths=true)
@test size(centers(m)) == (4,2)
@test size(inverse_transform(b,m)) == size(x)
mktempdir() do dir
    source = joinpath(dir,"own.pkl")
    dest = joinpath(dir,"decoder.json")
    script = joinpath(@__DIR__,"convert_pickle.py")
    generate = """
import pickle, sys
from fABBA import fABBA
model = fABBA(tol=.01, alpha=.1, verbose=0)
model.fit_transform([1., 2., 3., 4.])
with open(sys.argv[1], "wb") as f:
    pickle.dump(model.parameters, f)
"""
    run(`$python -c $generate $source`)
    @test !success(pipeline(`$python $script $source $dest`;stderr=devnull))
    @test !isfile(dest)
    run(`$python $script $source $dest --trusted`)
    model = load_codebook(dest)
    @test inverse_transform([only(keys(model.hashmap))],model,1) == [1.,2.,3.,4.]
end
