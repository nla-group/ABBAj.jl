@testset "images, signals and storage" begin
    for x in (fill(UInt8(17),3,4), reshape(UInt8.(1:24),2,4,3))
        for adjust in (true,false)
            s, info = image_compress(x;adjust,tol=0,alpha=0)
            @test image_decompress(s,info)==x
            @test image_decompress(s,info;int_type=false) ≈ x
            b,meta = general_compress(JABBA(tol=0,alpha=0),x;adjust,n_jobs=2)
            @test general_decompress(b,meta;int_type=true)==x
        end
    end
    x = [1.,3.,5.,2.,-1.]
    p = compress(x;tol=0)
    s,m = digitize(p;alpha=0)
    @test wcss(p,s,m)==0
    @test length(get_patches(x,p,s,m))==2
    @test patched_reconstruction(x,p,s,m) ≈ x
    @test compute_storage(s,m) == 2*128+2*8+64
    @test_throws DimensionMismatch get_patches(x,p,s[1:1],m)
    @test_throws ArgumentError compute_storage(s,m;symbol_bits=0)
end
