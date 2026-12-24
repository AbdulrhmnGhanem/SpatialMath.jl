using LinearAlgebra
using StaticArrays
using SpatialMath.Transforms3D
using SpatialMath.TransformsND

const RPY1, RPY2 = (0.1, 0.2, 0.3), (-0.4, 0.6, 1.1)

@testset "construct from translation and rotation" begin
  T = SE3(1, 2, 3)
  @test T isa SE3{Float64}
  @test matrix(T) == [1 0 0 1; 0 1 0 2; 0 0 1 3; 0 0 0 1]
  @test T == SE3([1, 2, 3]) == SE3((1, 2, 3)) == SE3(SA[1.0, 2, 3])
  @test T == Trans(SE3, 1, 2, 3) == Trans(SE3, [1, 2, 3])
  @test T == Tx(SE3, 1) * Ty(SE3, 2) * Tz(SE3, 3)
  @test Trans(SE3{Float32}, 1, 2, 3) isa SE3{Float32}
  @test_throws DimensionMismatch SE3([1, 2])
  @test_throws MethodError SE3(1.0, 0.0)

  A = rotx(0.3)
  X = SE3(A, [1, 2, 3])
  @test rotation(X) == A && translation(X) == [1, 2, 3]
  @test X == SE3(SO3(A), (1, 2, 3)) == SE3(SO3(A); t = [1, 2, 3])
  @test SE3(SO3(A)) == SE3(A, [0, 0, 0])
  @test SO3(X) === SO3(A)
  @test_throws DomainError SE3(2A, [1, 2, 3])
  @test matrix(SE3(2A, [1, 2, 3]; check = false))[1:3, 1:3] == 2A
  @test_throws DimensionMismatch SE3(A, [1, 2])
  @test @inferred(SE3(SO3(A), SA[1, 2, 3])) == X
end
