using SpatialMath
using LinearAlgebra
using StaticArrays

const SPATIAL_VECTORS =
  (SpatialVelocity, SpatialAcceleration, SpatialForce, SpatialMomentum)

@testset "construct $V" for V in SPATIAL_VECTORS
  x = V([1, 2, 3, 4, 5, 6])
  @test x isa V{Float64}
  @test x isa SpatialVector{Float64}
  @test x isa (V in (SpatialVelocity, SpatialAcceleration) ? SpatialM6 : SpatialF6)
  @test vec(x) === SA[1.0, 2, 3, 4, 5, 6]
  @test linear(x) === SA[1.0, 2, 3]
  @test angular(x) === SA[4.0, 5, 6]
  @test V((1, 2, 3, 4, 5, 6)) === x
  @test V([1, 2, 3], (4, 5, 6)) === x
  @test V(SA[1.0f0, 2, 3, 4, 5, 6]) isa V{Float32}
  @test V{Float32}(x) isa V{Float32}
  @test V(x) === x
  @test eltype(V(big.(1:6))) == BigFloat
  @test eltype([V{Float32}(x), x]) == V{Float64}
  @test V.(eachcol([1:6 7:12])) isa Vector{V{Float64}}
  @test_throws DimensionMismatch V([1, 2, 3])
  @test_throws DimensionMismatch V([1, 2, 3], [4, 5])
  @test (@inferred V(SA[1, 2, 3], SA[4, 5, 6])) === x
end
