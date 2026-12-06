using BigFloatLinearAlgebra
using Documenter

makedocs(;
    sitename="BigFloatLinearAlgebra.jl",
    modules=[BigFloatLinearAlgebra],
    format=Documenter.HTML(; prettyurls=false, edit_link="main"),
    checkdocs=:all,
    pages=[
        "Getting started" => "index.md",
        "Symmetric problems" => "symmetric.md",
        "Precision and performance" => "performance.md",
        "API reference" => "api.md",
    ],
)
