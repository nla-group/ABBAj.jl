using JSON
@testset "optional JSON extension" begin
    x = [[0.,1.,2.,-1.,3.],[5.,2.,2.,1.]]
    for alg in (JABBA,QABBA,XABBA)
        batch,m = fit_transform(alg(tol=.01,alpha=.1),x)
        io = IOBuffer()
        save_codebook(io,m)
        restored = load_codebook(seekstart(io))
        @test codebook_dict(restored)==codebook_dict(m)
        @test inverse_transform(batch,restored) == inverse_transform(batch,m)
        @test transform(restored,x)==transform(m,x)
    end
    mktempdir() do dir
        s, m = fit_transform([0,1,0];tol=0,alpha=0,alphabet_set="↑↓")
        path = joinpath(dir,"model.json")
        save_codebook(path,m)
        @test inverse_transform(s,load_codebook(path)) == [0.,1.,0.]
    end
    @test_throws ArgumentError load_codebook(IOBuffer("[]"))
    @test_throws ArgumentError load_codebook(IOBuffer("{}"))
end
