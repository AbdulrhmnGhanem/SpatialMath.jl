using SpatialMath
using LinearAlgebra: cross, dot, norm, normalize
using StaticArrays: SA, SVector
using Test

@testset "Line3 constructor" begin
  @test_throws DomainError Line3([1, 2, 3, 4, 5, 6])
  L = Line3([1, 2, 3, 4, 5, 6]; check = false)
  @test L.v == [1, 2, 3]
  @test L.w == [4, 5, 6]
  @test vec(L) == 1:6
  @test Line3(L) === L
  @test L isa Line3{Float64}
  @test Line3((0, 1, 0), [1, 0, 0]) isa Line3{Float64}
  @test Line3{BigFloat}(L) isa Line3{BigFloat}
  @test eltype(L) == Float64

  @test_throws DomainError Line3([1, 0, 0], [0, 0, 0])
  @test_throws DimensionMismatch Line3([1, 2, 3])
  @test_throws DimensionMismatch Line3([1, 2], [1, 2, 3])
  # The check is relative, so that rounding never rejects a valid line.
  for s in (1e-8, 1, 1e8)
    @test_throws DomainError Line3(s * [1, 1e-3, 0], s * [0, 1, 0])
    p, w = [0.1, 2000.3, -30.7], s * [1.1, 0.7, 0.3]
    @test Line3(cross(w, p), w) isa Line3
  end
  @test eval(Meta.parse(repr(Line3([0, 1, 0], [1, 0, 0])))) isa Line3
end
