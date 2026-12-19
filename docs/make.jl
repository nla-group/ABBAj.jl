using Documenter, ABBAj

makedocs(
    authors="Stefan Güttel & Xinye Chen",
    sitename="ABBAj",
    format=Documenter.HTML(),
    pages=["Home" => "index.md"],
    modules=[ABBAj],
    checkdocs=:exports,
    remotes=nothing,
)

if get(ENV, "GITHUB_EVENT_NAME", "") == "push" && !isempty(get(ENV,"DOCUMENTER_KEY",""))
    deploydocs(repo="github.com/nla-group/ABBAj.jl.git", devbranch="master")
end
