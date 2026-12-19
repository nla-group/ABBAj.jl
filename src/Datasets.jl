using Downloads: download
using SHA: sha256

const BEEF_SOURCE = "https://raw.githubusercontent.com/nla-group/fABBA/33332e80ae2203cea939b8654b1c335d75466c33/fABBA/jabba/data/"
const BEEF_HASHES = ("b160b36f0de966845bbf82afad8c87db8ac46130db17dd0d88e24100ce0a2835",
                     "a340bdb394ee136ec424fd4ac9bb9293ca4009b7f65c7e892f332e92ea335cf5")

function read_beef(file,hash)
    # Both pinned NPY v1 files have 128-byte headers and column-major Float64 data.
    filesize(file) == 128+30*470*8 || throw(ArgumentError("unexpected Beef file size"))
    bytes = read(file)
    bytes2hex(sha256(bytes)) == hash || throw(ArgumentError("Beef checksum mismatch"))
    return reshape(ltoh.(reinterpret(Float64,view(bytes,129:length(bytes)))),30,470)
end

"""Load the pinned Beef train/test matrices from a directory. Downloads require fetch=true."""
function load_beef(directory::AbstractString; fetch::Bool=false)
    fetch && mkpath(directory)
    return map(("beef_train.npy","beef_test.npy"),BEEF_HASHES) do name,hash
        path = joinpath(directory,name)
        if isfile(path)
            return read_beef(path,hash)
        end
        fetch || throw(ArgumentError("missing $path, use fetch=true to download"))
        mktemp(directory) do temp,io
            close(io)
            download(BEEF_SOURCE*name,temp)
            x = read_beef(temp,hash)
            mv(temp,path)
            return x
        end
    end
end
