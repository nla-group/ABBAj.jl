# Optional external backend. Does not load a Python runtime into Julia.
function faiss_clusterer(python="python"; gpu=false, iterations=20, seed=2026)
    iterations isa Integer && iterations > 0 || throw(ArgumentError("need positive iterations"))
    script = joinpath(@__DIR__,"faiss_labels.py")
    device = gpu ? "gpu" : "cpu"
    return function (z,k)
        mktempdir() do dir
            features,labels = joinpath(dir,"features"),joinpath(dir,"labels")
            x = permutedims(Float32.(z))
            all(isfinite,x) || throw(ArgumentError("features exceed FAISS Float32 range"))
            write(features,htol.(x))
            run(`$python $script $features $labels $k $iterations $seed $device`)
            return Int.(ltoh.(reinterpret(Int32,read(labels))))
        end
    end
end
