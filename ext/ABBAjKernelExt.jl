module ABBAjKernelExt
using ABBAj
using KernelAbstractions
import KernelAbstractions as KA

# Early 0.9 releases do not expose multi-device selection.
device_ordinal(backend) = isdefined(KA,:device) ? KA.device(backend) : 1

# These arrays belong to one device. No per-query state is shared by callers.
struct DeviceIndex{B,A}
    backend::B
    ordinal::Int
    arrays::A
end

@kernel function scan_kernel!(ids,@Const(p),@Const(c))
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

# Half-open bounds avoid allocating slices or constructing an ordering on device.
@inline function lower_bound(x,v,lo,stop)
    while lo < stop
        mid = (lo+stop) >>> 1
        if @inbounds(x[mid]) < v
            lo = mid+1
        else
            stop = mid
        end
    end
    return lo
end

@inline function indexed_id(a,b,data,n,k)
    offset = 2n+1
    right = lower_bound(data,a,1,n+1)
    left = right-1
    best,id = Inf,1
    @inbounds while left >= 1 || right <= n
        # Both halves are monotone in their horizontal lower bound.
        if right > n || (left >= 1 && a-data[left] <= data[right]-a)
            group = left
            left -= 1
        else
            group = right
            right += 1
        end
        dx2 = abs2(a-data[group])
        sqrt(dx2) > best && break
        lo = offset + unsafe_trunc(Int,data[n+group])
        stop = offset + unsafe_trunc(Int,data[n+group+1])
        mid = lower_bound(data,b,lo,stop)
        # Visit both sides of the insertion point. Strict pruning preserves
        # equal rounded distances, even for repeated quantized coordinates.
        for step in (1,-1)
            j = step == 1 ? mid : mid-1
            while lo <= j < stop
                d = sqrt(dx2 + abs2(b-data[j]))
                d > best && break
                candidate = unsafe_trunc(Int,data[j+k])
                if d < best || candidate < id
                    best,id = d,candidate
                end
                j += step
            end
        end
    end
    return id
end

@kernel function indexed_kernel!(ids,@Const(p),@Const(data),n,k)
    i = @index(Global,Linear)
    @inbounds ids[i] = indexed_id(p[i,1],p[i,2],data,n,k)
end

function upload(backend,src)
    dst = allocate(backend,eltype(src),size(src))
    copyto!(dst,src)
    return dst
end

function device_index(backend,c,search)
    search in (:auto,:scan,:indexed) || throw(ArgumentError("expected :auto, :scan or :indexed"))
    KA.supports_float64(backend) || throw(ArgumentError("device must support Float64"))
    if search == :scan || (search == :auto && size(c,1) < 32)
        arrays = (upload(backend,c),)
    else
        idx = ABBAj.CenterIndex(c)
        # One transfer instead of four. Group offsets and IDs are bounded by
        # the Unicode alphabet size plus one, hence exact in Float64.
        data = vcat(idx.widths,idx.starts,idx.values,idx.ids)
        arrays = (upload(backend,data),length(idx.widths),length(idx.ids))
    end
    synchronize(backend)
    return DeviceIndex(backend,device_ordinal(backend),arrays)
end

function ABBAj.prepare_encoder(backend::Backend,m::Fitted;search=:auto)
    snapshot = deepcopy(m)
    book = ABBAj.unpack(snapshot.parameters)
    index = device_index(backend,book.centers,search)
    return PreparedEncoder(snapshot,ABBAj.ordered_chars(book),index)
end

function ABBAj.transform(backend::Backend,m::Fitted,x::AbstractArray;
                         n_jobs=1,exact_lengths::Bool=false,search=:auto)
    book = ABBAj.unpack(m.parameters)
    index = device_index(backend,book.centers,search)
    return transform(PreparedEncoder(m,ABBAj.ordered_chars(book),index),x;n_jobs,exact_lengths)
end

function ABBAj.transform(enc::PreparedEncoder{F,I},x::AbstractArray;
                         n_jobs=1,exact_lengths::Bool=false) where {F,I<:DeviceIndex}
    index = enc.index
    backend = index.backend
    device_ordinal(backend) == index.ordinal ||
        throw(ArgumentError("activate the device used to prepare this encoder"))
    m = enc.model
    p,counts,starts,shape,_ = ABBAj.prepare(m.options,x,ABBAj.workers(n_jobs))
    ids = allocate(backend,Int,size(p,1))
    gp = upload(backend,p)
    kernel = length(index.arrays) == 1 ? scan_kernel! : indexed_kernel!
    kernel(backend,256)(ids,gp,index.arrays...;ndrange=length(ids))
    synchronize(backend)
    symbols = enc.chars[Array(ids)]
    rows = Vector{Vector{Char}}(undef,length(counts))
    batch = ABBAj.assemble_batch(rows,symbols,p,counts,starts,shape,m.options.last_dim,exact_lengths)
    return batch,starts
end
include("Pipeline.jl")
include("Training.jl")
end
