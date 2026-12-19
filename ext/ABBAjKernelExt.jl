module ABBAjKernelExt
using ABBAj
using KernelAbstractions

@kernel function nearest_kernel!(ids,@Const(p),@Const(c))
    i = @index(Global,Linear)
    @inbounds begin
        a,b = p[i,1],p[i,2]
        best = Inf
        id = 1
        for j in axes(c,1)
            d = sqrt(abs2(a-c[j,1])+abs2(b-c[j,2]))
            if d < best
                best,id = d,j
            end
        end
        ids[i] = id
    end
end

function ABBAj.transform(backend::Backend,m::Fitted,x::AbstractArray;
                         n_jobs=1,exact_lengths::Bool=false)
    p,counts,starts,shape,_ = ABBAj.prepare(m.options,x,ABBAj.workers(n_jobs))
    book = ABBAj.unpack(m.parameters)
    ids = allocate(backend,Int,size(p,1))
    gp = allocate(backend,Float64,size(p))
    gc = allocate(backend,Float64,size(book.centers))
    copyto!(gp,p)
    copyto!(gc,book.centers)
    nearest_kernel!(backend,256)(ids,gp,gc;ndrange=length(ids))
    synchronize(backend)
    symbols = ABBAj.ordered_chars(book)[Array(ids)]
    rows = Vector{Vector{Char}}(undef,length(counts))
    batch = ABBAj.assemble_batch(rows,symbols,p,counts,starts,shape,m.options.last_dim,exact_lengths)
    return batch,starts
end
end
