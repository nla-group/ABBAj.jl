"""FAISS callback for interop/faiss.jl. Input rows contain two Float32 features."""
import sys
import faiss
import numpy as np


def main(source, output, k, iterations, seed, device):
    x = np.fromfile(source, dtype="<f4").reshape(-1, 2)
    if device not in ("gpu", "cpu"):
        raise ValueError("expected cpu or gpu")
    if device == "gpu" and faiss.get_num_gpus() < 1:
        raise RuntimeError("GPU FAISS requested but no GPU index is available")
    model = faiss.Kmeans(2, int(k), niter=int(iterations), seed=int(seed),
                         gpu=device == "gpu", verbose=False)
    model.train(x)
    _, ids = model.index.search(x, 1)
    (ids[:, 0] + 1).astype("<i4").tofile(output)


if __name__ == "__main__":
    main(*sys.argv[1:])
