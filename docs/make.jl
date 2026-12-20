using Documenter, ABBAj

makedocs(
    authors="Stefan Güttel & Xinye Chen",
    sitename="ABBAj",
    format=Documenter.HTML(repolink="https://github.com/nla-group/ABBAj.jl",
                           edit_link="master", prettyurls=get(ENV,"CI","false")=="true"),
    pages=["Getting started" => "index.md",
           "Joint encoding" => "joint.md",
           "Quantization and exchange" => "quantization.md",
           "Archives and acceleration" => "archives.md",
           "Device training, inference and streams" => "pipeline.md",
           "Validation" => "validation.md",
           "API" => "api.md"],
    modules=[ABBAj],
    checkdocs=:exports,
    remotes=nothing,
)

if get(ENV, "GITHUB_EVENT_NAME", "") == "push" && !isempty(get(ENV,"DOCUMENTER_KEY",""))
    deploydocs(repo="github.com/nla-group/ABBAj.jl.git", devbranch="master")
end
