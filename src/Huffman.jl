# Static byte Huffman over a packed payload. Leaf IDs are byte+1. Merge
# equal weights in ascending node ID order, taking leaves before branches.
function huffman_tree(freq)
    leaves = sort!(findall(!iszero,freq);by=i->(freq[i],i))
    require_archive(!isempty(leaves))
    weights = zeros(Int,511)
    copyto!(weights,1,freq,1,256)
    children = fill((0,0),511)
    leaf,branch = 1,257
    root = first(leaves)
    for node in 257:255+length(leaves)
        l,leaf,branch = take_lightest(weights,leaves,leaf,branch)
        r,leaf,branch = take_lightest(weights,leaves,leaf,branch)
        children[node] = (l,r)
        weights[node] = Base.Checked.checked_add(weights[l],weights[r])
        root = node
    end
    return children,root
end

@inline function take_lightest(weights,leaves,leaf,branch)
    if leaf <= length(leaves) && (weights[branch]==0 || weights[leaves[leaf]] <= weights[branch])
        return leaves[leaf],leaf+1,branch
    end
    return branch,leaf,branch+1
end

function make_codes!(codes,bits,children,node,path,depth)
    if node <= 256
        codes[node] = path
        bits[node] = depth
        return
    end
    require_archive(depth < 56)
    l,r = children[node]
    make_codes!(codes,bits,children,l,path,depth+1)
    make_codes!(codes,bits,children,r,path | (UInt64(1)<<depth),depth+1)
end

function huffman(data,minimum_saving)
    require_archive(0 < length(data) <= typemax(UInt32))
    freq = zeros(Int,256)
    for byte in data
        @inbounds freq[Int(byte)+1] += 1
    end
    children,root = huffman_tree(freq)
    codes,bits = zeros(UInt64,256),zeros(Int,256)
    make_codes!(codes,bits,children,root,UInt64(0),0)
    io = IOBuffer()
    putle(io,UInt16(count(!iszero,freq)))
    for i in eachindex(freq)
        freq[i]==0 && continue
        write(io,UInt8(i-1))
        write_durations(io,(freq[i],),false)
    end
    nbits = sum(Int64(bits[i])*freq[i] for i in eachindex(freq))
    if minimum_saving >= 0 && position(io)+cld(nbits,8)+minimum_saving >= length(data)
        return nothing
    end
    buf,used = UInt64(0),0
    for byte in data
        i = Int(byte)+1
        buf |= codes[i] << used
        used += bits[i]
        while used >= 8
            write(io,buf % UInt8)
            buf >>= 8
            used -= 8
        end
    end
    used > 0 && write(io,UInt8(buf))
    return take!(io)
end

# Decode the first eight bits in one lookup. Longer paths continue in the
# tree. The last partial byte may be zero-extended for lookup only.
function prefix_table(children,root)
    table = Vector{Tuple{UInt16,UInt16}}(undef,256)
    for byte in 0:255
        node,used = root,0
        while node > 256 && used < 8
            node = children[node][1+((byte>>used)&1)]
            used += 1
        end
        table[byte+1] = (node,used)
    end
    return table
end

function unhuffman(io,limit)
    n = Int(getle(io,UInt16))
    require_archive(1 <= n <= 256)
    freq = zeros(Int,256)
    prev,total = 0,0
    for _ in 1:n
        i = Int(read(io,UInt8))+1
        f = read_width(io)
        require_archive(i > prev && 0 < f <= min(limit,typemax(UInt32))-total)
        freq[i] = f
        prev,total = i,total+f
    end
    children,root = huffman_tree(freq)
    require_archive(n==1 || cld(total,8) <= bytesavailable(io))
    data = Vector{UInt8}(undef,total)
    table = prefix_table(children,root)
    buf,left = UInt16(0),0
    for j in eachindex(data)
        if left < 8 && !eof(io)
            buf |= UInt16(read(io,UInt8)) << left
            left += 8
        end
        code,used = table[1+Int(buf & 0xff)]
        require_archive(used <= left)
        buf >>= used
        left -= Int(used)
        node = Int(code)
        while node > 256
            if left==0
                buf,left = UInt16(read(io,UInt8)),8
            end
            node = children[node][1+Int(buf & 1)]
            buf >>= 1
            left -= 1
        end
        require_archive(freq[node] > 0)
        freq[node] -= 1
        data[j] = UInt8(node-1)
    end
    require_archive(eof(io) && left<8 && iszero(buf))
    return data
end

function entropy_payload(data,mode,overhead)
    mode in (:none,:auto,:huffman) || throw(ArgumentError("expected :none, :auto or :huffman"))
    mode === :none && return nothing
    return huffman(data,mode === :auto ? overhead : -1)
end
