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

@testset "arc" begin
  p = arc((1, 2), 2, 0, π / 2; resolution = 3)
  @test p ≈ [3 1+√2 1; 2 2+√2 4]
  @test arc((1, 2), 2, 0, 90; resolution = 3, unit = :deg) ≈ p
  @test arc((1, 2), 2, π / 2, 0; resolution = 3) ≈ reverse(p; dims = 2)
  @test size(arc((0, 0), 1, 0, 1)) == (2, 50)
  @test_throws ArgumentError arc((0, 0), 1, 0, 1; unit = :grad)
  @test_throws ArgumentError arc((0, 0), 1, 0, 1; resolution = 1)
  @test_throws DimensionMismatch arc((0, 0, 0), 1, 0, 1)
end

@testset "box" begin
  p = [1 4 4 1; 2 2 6 6]
  @test box(; lbrt = (1, 2, 4, 6)) == p
  @test box(; lrbt = (1, 4, 2, 6)) == p
  @test box(; ltrb = (1, 6, 4, 2)) == p
  @test box(; lbwh = (1, 2, 3, 4)) == p
  @test box(; lb = (1, 2), rt = (4, 6)) == p
  @test box(; lt = (1, 6), rb = (4, 2)) == p
  @test box(; lb = (1, 2), wh = (3, 4)) == p
  @test box(; lt = (1, 6), wh = (3, 4)) == p
  @test box(; rb = (4, 2), wh = (3, 4)) == p
  @test box(; rt = (4, 6), wh = (3, 4)) == p
  @test box(; centre = (2.5, 4), wh = (3, 4)) == p
  @test box(; centre = (-2, -3), wh = 1) == [-2.5 -1.5 -1.5 -2.5; -3.5 -3.5 -2.5 -2.5]
  @test box(; lbrt = (1, 2, 4, 6), closed = true) == hcat(p, p[:, 1])
  # zero height is allowed, as in upstream's tests
  @test box(; ltrb = (1, 0, 2, 0)) == [1 2 2 1; 0 0 0 0]

  @test_throws ArgumentError box()
  @test_throws ArgumentError box(; lb = (1, 2))
  @test_throws ArgumentError box(; wh = (1, 2))
  @test_throws DomainError box(; lbrt = (4, 2, 1, 6))
  @test_throws DomainError box(; lbrt = (1, 6, 4, 2))
end
