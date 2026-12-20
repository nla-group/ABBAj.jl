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

# Each entry consumes up to three symbols. An internal node in the first
# slot resumes a long code in the tree. Slots two and three hold leaves only.
function prefix_table(children,root,bits)
    table = Vector{NTuple{4,UInt16}}(undef,1<<bits)
    for prefix in 0:length(table)-1
        node,used = root,0
        while node > 256 && used < bits
            node = children[node][1+((prefix>>used)&1)]
            used += 1
        end
        second,third = 0,0
        if used < bits
            next = root
            for k in used:bits-1
                next = children[next][1+((prefix>>k)&1)]
                if next <= 256
                    used = k+1
                    if second != 0
                        third = next
                        break
                    end
                    second,next = next,root
                end
            end
        end
        table[prefix+1] = (node,second,third,used)
    end
    return table
end

function decode_bytes!(data,io,freq,children,root,bits,::Val{runs}) where runs
    table = prefix_table(children,root,bits)
    mask = UInt64(length(table)-1)
    common = argmax(freq)
    repeated = children[root][1]==common ? 0x00 : 0xff
    buf,left,j = UInt64(0),0,1
    remaining = bytesavailable(io)
    while j <= length(data)
        if left < bits
            if remaining >= 4
                buf |= UInt64(ltoh(read(io,UInt32))) << left
                remaining -= 4
                left += 32
            else
                for _ in 1:remaining
                    buf |= UInt64(read(io,UInt8)) << left
                    left += 8
                end
                remaining = 0
            end
        end
        # A strict majority gets a one-bit code. Expand eight repetitions
        # together and infer that byte's frequency from the output length.
        if runs && left>=8 && (buf & 0xff)==repeated && j+7<=length(data)
            @inbounds for k in j:j+7
                data[k] = UInt8(common-1)
            end
            buf >>= 8
            left -= 8
            j += 8
            continue
        end
        a,b,c,used = @inbounds table[1+Int(buf & mask)]
        if left >= used && j+2 <= length(data)
            buf >>= used
            left -= Int(used)
            if a <= 256
                @inbounds data[j] = (a-1) % UInt8
                j += 1
                if b != 0
                    @inbounds data[j] = (b-1) % UInt8
                    j += 1
                    if c != 0
                        @inbounds data[j] = (c-1) % UInt8
                        j += 1
                    end
                end
                continue
            end
            node = Int(a)
        else
            # No speculative output or zero extension at the end of a frame.
            node = root
        end
        while node > 256
            if left==0
                require_archive(remaining>0)
                buf,left = UInt64(read(io,UInt8)),8
                remaining -= 1
            end
            node = children[node][1+Int(buf & 1)]
            buf >>= 1
            left -= 1
        end
        data[j] = UInt8(node-1)
        j += 1
    end
    require_archive(remaining==0 && left<8 && iszero(buf))
    runs && (freq[common] = 0)
    for byte in data
        runs && Int(byte)+1==common && continue
        @inbounds freq[Int(byte)+1] -= 1
    end
    require_archive(all(iszero,freq))
    return data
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
    if n==1
        require_archive(eof(io))
        return fill(UInt8(prev-1),total)
    end
    require_archive(cld(total,8) <= bytesavailable(io))
    children,root = huffman_tree(freq)
    data = Vector{UInt8}(undef,total)
    runs = maximum(freq) > total÷2
    return decode_bytes!(data,io,freq,children,root,total>=16384 ? 10 : 8,Val(runs))
end

function entropy_payload(data,mode,overhead)
    mode in (:none,:auto,:huffman) || throw(ArgumentError("expected :none, :auto or :huffman"))
    mode === :none && return nothing
    return huffman(data,mode === :auto ? overhead : -1)
end
