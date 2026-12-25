using SpatialMath
using Test

#=
Don't add your tests to runtests.jl. Instead, create files named

    test-title-for-my-test.jl

The file will be automatically included inside a `@testset` with title "Title For My Test".

Each file runs in a module of its own, so the names it defines don't affect other files.
`SpatialMath` and `Test` are already loaded there. To run only some of the files, pass parts
of their names: `Pkg.test("SpatialMath"; test_args = ["pose", "twist"])`.
=#
for (root, dirs, files) in walkdir(@__DIR__)
  for file in files
    if isnothing(match(r"^test-.*\.jl$", file))
      continue
    end
    if !isempty(ARGS) && !any(arg -> occursin(arg, file), ARGS)
      continue
    end
    title = titlecase(replace(splitext(file[6:end])[1], "-" => " "))
    sandbox = @eval Main module $(gensym(title))
    using SpatialMath, Test
    end
    @testset "$title" begin
      Base.include(sandbox, joinpath(root, file))
    end
  end
end
