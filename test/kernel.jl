# Standalone extension check. On GPU hosts also call check_backend(CUDABackend()).
using ABBAj, KernelAbstractions, Test

function training_tests(backend)
    x = [sin(i/5+j)+.02cos(i*j) for j in 1:8,i in 1:171]
    for alg in (JABBA,QABBA,XABBA)
        for init in (:agg,:kmeans)
            cfg = alg(;init,tol=.001,alpha=.1,k=6,max_iter=4)
            b,m = fit_transform(backend,cfg,x;exact_lengths=true)
            @test centers(fit(backend,cfg,x)) ≈ centers(m)
            @test size(inverse_transform(b,m)) == size(x)
            p,counts,_,_,_ = ABBAj.prepare(cfg,x,1)
            @test reduce(vcat,b.durations)==p[:,1] && length.(b)==counts
            if init==:agg
                ref,book = fit_transform(cfg,x)
                @test b.rows == ref.rows && centers(m)==centers(book)
            else
                @test 1 <= size(centers(m),1) <= cfg.k
                if alg===JABBA
                    b,m = fit_transform(backend,cfg,x;seeding=:random,refine=0)
                    labels = [m.parameters.hashmap[c] for c in Iterators.flatten(b.rows)]
                    @test centers(m) ≈ ABBAj.Digitization.encode(p,labels,0)[2].centers
                    # Independently replay seeded Lloyd updates on the CPU.
                    ext = Base.get_extension(ABBAj,:ABBAjKernelExt)
                    z = ABBAj.Digitization.scaled(p,cfg.scl)
                    c = z[ext.seed_indices(cfg,size(p,1),cfg.k),:]
                    ids = Int[]
                    for _ in 1:cfg.max_iter
                        ids = ABBAj.nearest(z,c)
                        for j in axes(c,1)
                            mask = ids.==j
                            any(mask) && (c[j,:] .= vec(sum(z[mask,:];dims=1))./count(mask))
                        end
                    end
                    @test ABBAj.Digitization.encode(p,ids,0)[1] == reduce(vcat,b.rows)
                end
            end
        end
    end
    cfg = JABBA(init=:kmeans,k=8,max_iter=2)
    @test size(centers(fit(backend,cfg,zeros(4,22)))) == (1,2)
    @test_throws ArgumentError fit(backend,cfg,fill(Inf,2,10))
    @test_throws ArgumentError fit(backend,cfg,zeros(2,1))
    tiny = [0. 1.; 2. 3.]
    @test centers(fit(backend,cfg,tiny)) == [1. 1.]
    @test isnothing(first(fit_transform(backend,cfg,tiny)).durations)
    sampled = fastABBA(k=3,max_iter=3)
    @test size(centers(fit(backend,sampled,x))) == (3,2)
    for alg in (JABBA,QABBA,XABBA), ratio in (.01,.25,1.)
        conf = alg(init=:sampled,r=ratio,k=4,max_iter=3)
        b,m = fit_transform(backend,conf,x;exact_lengths=true)
        @test centers(m) ≈ centers(fit(backend,conf,x))
        @test b.durations==first(transform(m,x;exact_lengths=true)).durations
        @test all(isfinite,inverse_transform(b,m))
        if ratio==1
            full = alg(init=:kmeans,k=4,max_iter=3)
            @test centers(m) ≈ centers(fit(backend,full,x))
        end
    end
    @test_throws ArgumentError fit(backend,cfg,x;refine=-1)
    @test_throws ArgumentError fit(backend,cfg,x;seeding=:invalid)
    # Non-power-of-two inputs must sample without replacement.
    ext = Base.get_extension(ABBAj,:ABBAjKernelExt)
    for n in (2,3,5,64,127,2049)
        mask = nextpow(2,n)-1
        indices = [ext.sample_index(i,n,mask,11,9,max(1,ndigits(mask,base=2)÷2)) for i in 1:n]
        @test sort(indices)==1:n
    end
    for mode in ("norm","lexi","2-norm","1-norm","pca"), scl in (0.,1.)
        for radius in (.0,.15,1.1)
            conf = JABBA(tol=.001,alpha=radius,sorting=mode,scl=scl)
            b,m = fit_transform(backend,conf,x)
            ref,model = fit_transform(conf,x)
            @test b.rows==ref.rows
            @test centers(m)==centers(model)
        end
    end
    # Opposite signs share at most one seed in each independent width.
    alternating = [sin(j/9+i)*(-1)^j for i in 1:4, j in 1:1031]
    for ordering in ("norm","lexi")
        conf = JABBA(max_len=1,alpha=.45,sorting=ordering)
        b,m = fit_transform(backend,conf,alternating)
        ref,model = fit_transform(conf,alternating)
        @test b.rows==ref.rows && centers(m)==centers(model)
    end
    # A Lloyd step in physical units cannot increase nearest-center loss
    # on the training features of an unquantized model.
    for init in (:kmeans,:sampled)
        conf = JABBA(;init,tol=.001,k=8,r=.2)
        p = first(ABBAj.prepare(conf,x,1))
        loss(c) = sum(minimum(abs2(a-u)+abs2(b-v) for (u,v) in eachrow(c))
                      for (a,b) in eachrow(p))
        baseline = fit(backend,conf,x;refine=0)
        adjusted = fit(backend,conf,x)
        @test loss(centers(adjusted))<=loss(centers(baseline))+1e-10
    end
    for conf in (JABBA(tol=.001),XABBA(alpha=.01),JABBA(max_len=1,alpha=0.))
        data = [0. 1. 0. 1. 0.; 0. -1. 0. -1. 0.; 2. 2. 2. 2. 2.]
        b,m = fit_transform(backend,conf,data)
        ref,model = fit_transform(conf,data)
        @test m.alpha==model.alpha && centers(m)==centers(model) && b.rows==ref.rows
    end
end

function adaptive_tests(backend)
    ext = Base.get_extension(ABBAj,:ABBAjKernelExt)
    @test ext.select_checkpoint([1. 1. 1.; 2. 2. 2.],2)==1
    @test ext.select_checkpoint([1. 4. 6.; 4. 4. 4.],2)==2
    @test ext.select_checkpoint(reshape([2.,1.],2,1),1)==2
    @test ext.select_checkpoint(ones(3,2),2)==1
    cfg = JABBA(init=:kmeans,k=4,max_iter=24)
    stats = Ref{NamedTuple}()
    x = zeros(4,64)
    early = fit(backend,cfg,x;stats,refine=12)
    @test stats[].iterations==4 && stats[].updates==4
    fixed = fit(backend,cfg,x;stats,refine=12,convergence_tol=nothing)
    @test stats[].iterations==24 && stats[].updates==12
    @test centers(fixed)==centers(early)
    @test_throws ArgumentError fit(backend,cfg,x;convergence_tol=-1)
    @test_throws ArgumentError fit(backend,cfg,x;convergence_tol=NaN)
    @test_throws ArgumentError fit(backend,cfg,x;stats=1)
    conf = fastABBA(k=3,max_iter=12,r=.25)
    x = [sin(i/4+j) for j in 1:4,i in 1:1101]
    b,m = fit_transform(backend,conf,x;stats,convergence_tol=0.0,exact_lengths=true)
    @test stats[].sampled==max(3,floor(Int,stats[].segments*.25))
    @test stats[].selected<=stats[].updates<=16 && stats[].iterations<=12 && sum(length,b)==stats[].segments
    @test centers(m)≈centers(fit(backend,conf,x;convergence_tol=nothing))
    books = [[j==1 ? Float64(i) : sin(i) for i in 1:n,j in 1:2] for n in (32,31)]
    @test ext.reconstruction_scores(conf,x,books)≈ext.reconstruction_scores(conf,x,books,books)
    for alg in (JABBA,QABBA), init in (:kmeans,:sampled)
        config = alg(;init,k=8,r=.25,tol=.001,max_iter=9)
        train = [sin(i/13+j)+.2cos(i*j/5) for j in 1:3,i in 1:1201]
        best,model = fit_transform(backend,config,train;stats,exact_lengths=true,convergence_tol=nothing)
        @test stats[].selected in (2,5,8,16)
        same,other = fit_transform(backend,config,train;refine=stats[].selected,
                                   exact_lengths=true,convergence_tol=nothing)
        @test centers(other)==centers(model)
        @test best.rows==same.rows && best.durations==same.durations
        loss(m) = sum(abs2,train.-inverse_transform(first(transform(m,train;exact_lengths=true)),m))
        reference = fit(backend,config,train;refine=5,convergence_tol=nothing)
        @test loss(model)<=loss(reference)+1e-9
    end
    for alg in (JABBA,QABBA,XABBA)
        pca = alg(tol=.0001,sorting="pca",alpha=.15)
        for a in (zeros(4,51),x,repeat(reshape(collect(1.:10.),1,:),3,1))
            batch,model = fit_transform(backend,pca,a;exact_lengths=true)
            @test centers(fit(backend,pca,a))==centers(model)
            @test size(inverse_transform(batch,model))==size(a)
            @test all(isfinite,centers(model))
        end
    end
    data = repeat(x,32,1)
    auto = CodecWorkspace(backend,m;max_device_bytes=1024)
    @test first(transform!(auto,data))==first(transform(m,data))
    @test execution_path(auto)==:cpu && isempty(auto.routes)
    forced = CodecWorkspace(backend,m;execution=:gpu,max_device_bytes=1024)
    @test_throws ArgumentError reconstruct!(similar(data),forced,data)
    @test_throws ArgumentError CodecWorkspace(backend,m;max_device_bytes=-1)
    ws = CodecWorkspace(backend,m;execution=:gpu)
    @test reconstruct!(similar(x),ws,x)≈inverse_transform(first(transform(m,x;exact_lengths=true)),m)
    @test isempty(ws.device.host)
    auto = CodecWorkspace(backend,m)
    dense = [isodd(i) ? -1. : 1. for j in 1:128,i in 1:259]
    for input in (dense,zeros(size(dense)),dense)
        @test first(transform!(auto,input)).rows==first(transform(m,input)).rows
    end
    @test length(auto.routes)==2
    @test :cpu in values(auto.routes)
    flat = zeros(1024,63)
    mixed = copy(flat)
    mixed[2,32:end] .= 2.0
    compact = CodecWorkspace(backend,m;execution=:gpu)
    for input in (flat,mixed,flat)
        got = first(transform!(compact,input;exact_lengths=true))
        expected = first(transform(m,input;exact_lengths=true))
        @test got.rows==expected.rows && got.durations==expected.durations
        @test inverse_transform!(similar(input),compact,expected)≈inverse_transform(expected,m)
        @test reconstruct!(similar(input),compact,input)≈inverse_transform(expected,m)
        @test size(compact.device.host,2)<size(input,2)
    end
    long = reshape(repeat(vec(x),9),1,:)
    batch = first(transform(m,long;exact_lengths=true))
    @test inverse_transform!(similar(long),auto,batch)≈inverse_transform(batch,m)
    @test length(auto.routes)==3
end

function pipeline_tests(backend)
    x = [sin(i/3+j)+.01cos(i*j) for j in 1:7,i in 1:257]
    for alg in (JABBA,QABBA,XABBA), search in (:indexed,:scan)
        m = fit(alg(tol=.0005,alpha=.15,max_len=18),x)
        ws = CodecWorkspace(backend,m;execution=:gpu,search)
        for y in (x,x[:,1:2],x[:,1:113]), exact_lengths in (false,true)
            b,s = transform!(ws,y;exact_lengths)
            ref,_ = transform(m,y;exact_lengths)
            @test b.rows == ref.rows && b.durations == ref.durations && s == ref.starts
            out = similar(y)
            expected = inverse_transform(ref,m;restore_shape=true)
            @test inverse_transform!(out,ws,ref) ≈ expected
            @test reconstruct!(out,ws,y;exact_lengths) ≈ expected
            @test execution_path(ws)==:gpu
        end
    end
    for alg in (JABBA,QABBA,XABBA)
        m = fit(alg(tol=.01,alpha=.1,max_len=1),x)
        ws = CodecWorkspace(backend,m;execution=:gpu,scan=:parallel)
        for n in (2,33,34,1026,32775)
            a = [sin(i/7+j) for j in 1:3,i in 1:n]
            b = first(transform(m,a;exact_lengths=true))
            ref = inverse_transform(b,m)
            @test inverse_transform!(similar(a),ws,b) ≈ ref
            @test reconstruct!(similar(a),ws,a) ≈ ref
            tree = ws.device.tree
            @test inverse_transform!(similar(a),ws,b) ≈ ref
            @test ws.device.tree === tree
        end
    end
    @test_throws ArgumentError CodecWorkspace(backend,fit(JABBA(),x);scan=:bad)
    m = fit(JABBA(tol=.1),x)
    auto = CodecWorkspace(backend,m)
    @test first(transform!(auto,x)) == first(transform(m,x))
    @test execution_path(auto)==:cpu
    wide = repeat(x,20,1)
    for _ in 1:2
        b,_ = transform!(auto,wide;exact_lengths=true)
        @test b.rows == first(transform(m,wide)).rows
        expected = inverse_transform(b,m)
        @test inverse_transform!(similar(wide),auto,b) ≈ expected
        @test reconstruct!(similar(wide),auto,wide) ≈ expected
    end
    @test length(auto.routes) == 3
    # Long straight segments exceed the speculative cap, including one
    # breakpoint immediately beyond the candidate window.
    z = repeat(reshape(collect(1.:257.),1,:),3,1)
    z[2,34:end] .+= 2.0
    z[3,65:end] .-= 10.0
    line = fit(JABBA(tol=0.,alpha=.1),z)
    direct = CodecWorkspace(backend,line;execution=:gpu)
    expected,_ = transform(line,z;exact_lengths=true)
    got,_ = transform!(direct,z;exact_lengths=true)
    @test got.durations==expected.durations && got.rows==expected.rows
    @test reconstruct!(similar(z),direct,z) ≈ inverse_transform(expected,line)
    wide[1,1] = NaN
    @test first(transform!(auto,wide)).rows == first(transform(m,wide)).rows
    @test execution_path(auto)==:cpu
    prepared = prepare_encoder(backend,m;search=:indexed)
    kept = CodecWorkspace(prepared;execution=:gpu)
    @test kept.device.index === prepared.index
    @test first(transform!(kept,x)).rows==first(transform(m,x)).rows
    forced = CodecWorkspace(backend,m;execution=:gpu)
    @test_throws ArgumentError compress_stream(IOBuffer(),forced,x[1,:];continuous=true)
    @test_throws ArgumentError transform!(forced,x[1,:])
    @test_throws ArgumentError transform!(forced,fill(NaN,3,4))
    @test_throws ArgumentError CodecWorkspace(backend,m;execution=:other)
end

function check_backend(backend)
    pipeline_tests(backend)
    training_tests(backend)
    adaptive_tests(backend)
    @test !isnothing(Base.get_extension(ABBAj,:ABBAjKernelExt))
    x = [sin(i/3+j)+.01cos(i*j) for j in 1:4,i in 1:257]
    for alg in (JABBA,QABBA,XABBA)
        m = fit(alg(tol=.0005,alpha=.15),x)
        b,s = transform(backend,m,x;exact_lengths=true)
        ref,t = transform(m,x;exact_lengths=true)
        @test b.rows == ref.rows
        @test b.durations == ref.durations && s == t
        @test inverse_transform(b,m) == inverse_transform(ref,m)
        for mode in (:indexed,:scan,:auto)
            enc = prepare_encoder(backend,m;search=mode)
            resident = enc.index.arrays
            @test transform(enc,x;exact_lengths=true)[1].durations == ref.durations
            @test transform(enc,x;n_jobs=2) == (ref,t)
            @test transform(enc,x[:,1:27]) == transform(m,x[:,1:27])
            @test enc.index.arrays === resident
            @test inverse_transform(b,enc) == inverse_transform(ref,m)
        end
        @test_throws ArgumentError prepare_encoder(backend,m;search=:invalid)
    end
    # Adversarial ties and a first center that is not first in sorted order.
    for centers in ([2. sqrt(eps()); 2. 0.; 2. -sqrt(eps())],
                    [3. 0.;1. 0.;3. 0.], [1. 0.;1. 0.;1. 0.],
                    [1. 0.;2. 1.;3. -1.])
        m = Fitted(JABBA(tol=0.),Model(centers,Dict('a'=>1,'b'=>2,'c'=>3)),0.)
        enc = prepare_encoder(backend,m;search=:indexed)
        y = [[0.,0.],[0.,0.,0.],[0.,2.,4.],[0.,-2.,-4.],[0.,1e200]]
        @test transform(enc,y) == transform(m,y)
        before = transform(enc,y)
        m.parameters.centers .= 100.
        @test transform(enc,y) == before
    end
end
check_backend(CPU())
