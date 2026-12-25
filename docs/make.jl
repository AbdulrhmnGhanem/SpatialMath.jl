using SpatialMath
using Documenter
using RecipesBase # loads the extension with the plot recipes

const RecipesExt = Base.get_extension(SpatialMath, :SpatialMathRecipesBaseExt)

# For the reference: leaves out the helpers of the package, but keeps the methods that it adds
# to functions such as `exp`. `Private = false` would leave out both.
in_reference(x) =
  !(x isa Union) &&
  x !== SpatialMath.Unchecked &&
  !(x isa Union{Function,Type} && startswith(string(nameof(x)), "_"))

DocMeta.setdocmeta!(SpatialMath, :DocTestSetup, :(using SpatialMath); recursive = true)

const page_rename = Dict("developer.md" => "Developer docs") # Without the numbers
const numbered_pages = [
  file for file in readdir(joinpath(@__DIR__, "src")) if
  file != "index.md" && splitext(file)[2] == ".md"
]

makedocs(;
  modules = [SpatialMath, RecipesExt],
  checkdocs = :exports,
  authors = "AbdulrhmnGhanem <research@abdulrhmnghanem.tech>",
  repo = "https://github.com/AbdulrhmnGhanem/SpatialMath.jl/blob/{commit}{path}#{line}",
  sitename = "SpatialMath.jl",
  format = Documenter.HTML(;
    canonical = "https://AbdulrhmnGhanem.github.io/SpatialMath.jl",
    size_threshold_ignore = ["95-reference.md"], # all docstrings on one page
  ),
  pages = ["index.md"; numbered_pages],
)

deploydocs(; repo = "github.com/AbdulrhmnGhanem/SpatialMath.jl")
