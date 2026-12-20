# Each tile contributes (intervals, increment). Store all levels in one
# matrix. A parent owns a disjoint span of children in the level below it.
const TILE = 32

function scan_columns(width)
    total = 0
    n = width-1
    while n > 0
        n = cld(n,TILE)
        total += 2n
        n <= TILE && break
    end
    return total
end

@kernel function tile_totals!(tree,@Const(codes),@Const(c),endpoint)
    q = @index(Global,Linear)
    @inbounds begin
        rows = size(codes,1)
        i,j = (q-1)%rows+1,(q-1)÷rows
        count = Int(codes[i,end])
        intervals,delta = 0,0.0
        for p in j*TILE+1:min(count,(j+1)*TILE)
            code = codes[i,p]
            intervals += Int(code>>32)
            if !endpoint
                delta += c[unpack_id(code),2]
            end
        end
        tree[i,2j+1] = intervals
        tree[i,2j+2] = delta
    end
end

@kernel function scan_level!(tree,offset,n,down,top)
    q = @index(Global,Linear)
    @inbounds begin
        rows = size(tree,1)
        i,j = (q-1)%rows+1,(q-1)÷rows
        parent = offset+2n+2j
        time = down && !top ? tree[i,parent+1] : 0.0
        delta = down && !top ? tree[i,parent+2] : 0.0
        for p in j*TILE:min(n,(j+1)*TILE)-1
            k = offset+2p
            w,v = tree[i,k+1],tree[i,k+2]
            if down
                tree[i,k+1],tree[i,k+2] = time,delta
            end
            time += w
            delta += v
        end
        if !down
            tree[i,parent+1],tree[i,parent+2] = time,delta
        end
    end
end

function exclusive_scan!(backend,tree,offset,n)
    blocks = cld(n,TILE)
    slots = blocks*size(tree,1)
    level = scan_level!(backend,64)
    if blocks > 1
        level(tree,offset,n,false,false;ndrange=slots)
        exclusive_scan!(backend,tree,offset+2n,blocks)
    end
    level(tree,offset,n,true,blocks==1;ndrange=slots)
    return nothing
end

@kernel function render_tiles!(y,@Const(starts),@Const(codes),@Const(c),@Const(tree),endpoint)
    q = @index(Global,Linear)
    @inbounds begin
        rows = size(y,1)
        i,j = (q-1)%rows+1,(q-1)÷rows
        count = Int(codes[i,end])
        first = j*TILE+1
        if j == 0
            y[i,1] = count < 0 ? NaN : starts[i]
        end
        if first <= count
            pos = unsafe_trunc(Int,tree[i,2j+1])+1
            value = endpoint && j>0 ? c[unpack_id(codes[i,first-1]),2] : starts[i]+tree[i,2j+2]
            row = view(y,i,:)
            for p in first:min(count,first+TILE-1)
                code = codes[i,p]
                width = Int(code>>32)
                value = ABBAj.draw_segment!(row,pos,width,value,c[unpack_id(code),2],endpoint)
                pos += width
            end
        end
    end
end

function parallel_playback!(d,endpoint)
    backend = d.index.backend
    rows,width = size(d.codes)
    n = cld(width-1,TILE)
    columns = scan_columns(width)
    if size(d.tree) != (rows,columns)
        d.tree = allocate(backend,Float64,(rows,columns))
    end
    tile_totals!(backend,128)(d.tree,d.codes,d.centers,endpoint;ndrange=rows*n)
    exclusive_scan!(backend,d.tree,0,n)
    render_tiles!(backend,128)(d.samples,d.starts,d.codes,d.centers,d.tree,endpoint;ndrange=rows*n)
end
