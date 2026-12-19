using ABBAj, Test, Random

@testset "independent models and original-unit starts" begin
    x = [10., 11., 12., 13.]
    s, m = fit_transform(x, 1)
    @test inverse_transform(s, m, x[1]) ≈ x
    fit_transform([100., 200., 300.], 1)
    @test inverse_transform(String(s), m, x[1]) ≈ x
    @test inverse_transform(s, m, 0) ≈ x .- x[1]
    @test inverse_transform("", m, 3) == [3.]
    @test_throws ArgumentError inverse_transform("?", m)
    @test_throws ArgumentError inverse_transform(s, m, NaN)
    @test standard_data(fill(7, 5)) == (zeros(5), 7., 1.)
    @test_throws ArgumentError fit_transform(x, 0)
    @test_throws ArgumentError fit_transform(x, 1, 0.1, 0)
    @test_throws ArgumentError fit_transform([0., NaN], 1)
    for k in (1, 4, 30), threads in (1, 2)
        v = load_sample()
        sym, model = fit_transform(v, k, 0.1, threads)
        y = inverse_transform(sym, model, first(v))
        @test length(y) == length(v)
        @test y[end] ≈ v[end] atol=1e-12
        @test 1 <= length(model.hashmap) <= min(k, length(sym))
    end
    sym, model = fit_transform(fill(7, 50), 30)
    @test inverse_transform(sym, model, 7) == fill(7., 50)
end

@testset "compression and reconstruction" begin
    for x in (fill(7., 50), collect(1:31), sin.(range(0,8,length=100)), [1., 2.],
              [zeros(12); ones(15); zeros(8)], [0,1,0,1,0])
        for t in (0, 0.001, 0.1, 1.)
            p = compress(x; tol=t)
            @test sum(p[:,1]) == length(x)-1
            @test all(p[:,3] .<= t .* (p[:,1] .- 1) .+ 1e-12)
            @test sum(abs2, inverse_compress(p, first(x)) .- x) <= t*(length(x)-1-size(p,1))+1e-10
        end
        for mode in ("lexi", "1-norm", "2-norm", "norm", "pca")
            s, m = fit_transform(x; tol=0, alpha=0, sorting=mode)
            @test inverse_transform(s, m, first(x)) ≈ x atol=1e-12
        end
    end
    x = [10., 15., 9., 12.]
    @test compress(x; max_len=1)[:,2] == diff(x)
    @test compress(view(x, 1:2:4)) == [1. -1. 0.]
    p = [1.5 2.; 1.5 -2.; 2.2 1.; 1.8 0.]
    before = copy(p)
    q = quantize(p)
    @test p == before
    @test q[:,1] == [2.,1.,2.,2.]
    @test quantize([1.5 0; 1. 0])[:,1] == [2.,1.]
    @test length(inverse_compress(q)) == 8
    @test_throws ArgumentError inverse_compress(p)
    @test_throws ArgumentError quantize([0. 1.])
end

@testset "Python fABBA 1.5.5 reference and validation" begin
    x = [3,5,8,6,5,2,9,7,3,4,9]
    s, m = fit_transform(x; sorting="lexi", tol=0.1, alpha=0.5)
    @test String(s) == "BbaaAcaABC"
    @test m.centers ≈ [1 -3.5; 1 -5/3; 1 1.5; 1 3; 1 5; 1 7]
    @test inverse_transform(s, m, 3) ≈ [3.,4.5,7.5,35/6,25/6,2/3,23/3,6.,2.5,4.,9.]
    @test first(digitize(compress(x; tol=.1); sorting="lexi")) == s
    s, m = fit_transform([0,1,0]; alpha=0, max_len=1, alphabet_set="↑↓")
    @test Set(s) == Set("↑↓")
    @test inverse_transform(String(s), m) == [0.,1.,0.]
    for invalid in ("A", "AA")
        @test_throws ArgumentError fit_transform([0,1,0]; alpha=0, max_len=1, alphabet_set=invalid)
    end
    x = [missing, 1, NaN, 3, missing]
    for (method, expected) in ((:bfill, [1,1,3,3,0]), (:ffill, [0,1,1,3,3]),
                               (:zero, [0,1,0,3,0]), (:mean, [2,1,2,3,2]), (:median, [2,1,2,3,2]))
        @test fillna(x, method) == expected
        s, m = fit_transform(x; tol=0, alpha=0, fillm=method)
        @test inverse_transform(s, m, first(expected)) ≈ expected
    end
    @test ismissing(x[1]) && isnan(x[3])
    for bad in ([], [1], [1, Inf], [1, 2im])
        @test_throws ArgumentError fit_transform(bad)
    end
    @test_throws ArgumentError fillna([NaN, NaN], :mean)
    @test_throws ArgumentError fit_transform([1,2]; max_len=0)
    @test_throws ArgumentError fit_transform([1,2]; tol=-1)
    @test_throws ArgumentError fit_transform([1,2]; alpha=NaN)
    @test_throws ArgumentError fit_transform([1,2]; scl=Inf)
    @test_throws ArgumentError fit_transform([1,2]; sorting="bad")
end

@testset "independent fABBA schema v1 decoder" begin
    book = Dict{String,Any}("schema_version"=>1, "centers"=>[[1,2],[1,-2]], "alphabets"=>["↓","↑"])
    model = codebook_from_dict(book)
    @test inverse_transform("↓↑", model, 5) == [5.,7.,5.]
    d = codebook_dict(model)
    @test d["alphabets"] == book["alphabets"]
    d["centers"][1][2] = 10
    @test inverse_transform("↓↑", model, 5) == [5.,7.,5.]
    @test_throws ArgumentError codebook_from_dict(merge(book, Dict("schema_version"=>2)))
    @test_throws ArgumentError codebook_from_dict(merge(book, Dict("alphabets"=>["a","a"])))
    @test_throws ArgumentError codebook_from_dict(merge(book, Dict("centers"=>[[0,1],[1,2]])))
end

include("joint.jl")
include("utilities.jl")
include("reference_tests.jl")
include("json.jl")


include("compression.jl")
include("performance.jl")
include("integration.jl")
include("packing.jl")
include("pipeline.jl")

using Aqua
@testset "package quality" begin
    Aqua.test_all(ABBAj)
end
