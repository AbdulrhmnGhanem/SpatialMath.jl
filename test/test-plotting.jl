using LinearAlgebra: norm, normalize
using SpatialMath
using SpatialMath.TransformsND: homtrans, skew
using Test

@testset "circle" begin
  p = circle()
  @test size(p) == (2, 50)
  @test p[:, 1] ≈ [1, 0]
  @test all(≈(1), norm.(eachcol(p)))

  p = circle((1, 2), 3; resolution = 4)
  @test p ≈ [4 1 -2 1; 2 5 2 -1]
  @test circle((1, 2), 3; resolution = 4, closed = true) ≈ hcat(p, p[:, 1])

  p = circle((1, 2, 5), 3; resolution = 4)
  @test p ≈ [4 1 -2 1; 2 5 2 -1; 5 5 5 5]

  @test eltype(circle((0.0f0, 0.0f0), 1.0f0)) == Float32
  @test norm(circle((0, 0), big(1.0))[:, 7]) ≈ 1 atol = 1e-70
  @test_throws DimensionMismatch circle((1, 2, 3, 4))
  @test_throws ArgumentError circle(; resolution = 2)
end
