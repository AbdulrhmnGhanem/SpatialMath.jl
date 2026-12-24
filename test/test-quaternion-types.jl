using SpatialMath
using LinearAlgebra
using Random
using StaticArrays
using SpatialMath.Quaternions: qslerp, qconj
using SpatialMath.Transforms3D: rotx, roty, rotz, rpy2r, eul2r, oa2r
using SpatialMath.TransformsND: rt2tr, skew

@testset "construct quaternions" begin
  q = Quaternion(1, 2, 3, 4)
  @test q isa Quaternion{Float64}
  @test vec(q) === SA[1.0, 2.0, 3.0, 4.0]
  for p in (
    Quaternion(1, [2, 3, 4]),
    Quaternion(1, (2, 3, 4)),
    Quaternion([1, 2, 3, 4]),
    Quaternion((1, 2, 3, 4)),
    Quaternion(1:4),
    Quaternion(SA[1, 2, 3, 4]),
    Quaternion(q),
  )
    @test p === q
  end
  @test vec(Quaternion(-2, [0, 0, 0])) == [-2, 0, 0, 0]
  @test vec(Pure(Quaternion, [5, 6, 7])) == [0, 5, 6, 7]
  @test Quaternion(1.0f0, SA[2, 3, 4]) isa Quaternion{Float32}
  @test Quaternion(big"1.0", 2, 3, 4) isa Quaternion{BigFloat}
  @test_throws DimensionMismatch Quaternion([1, 2, 3])
  @test_throws DimensionMismatch Quaternion(1, [2, 3])
  @test_throws DimensionMismatch Pure(Quaternion, [1, 2])
end

@testset "quaternion elements" begin
  q = Quaternion(1, 2, 3, 4)
  @test real(q) == q.s == 1
  @test vec3(q) == q.v == [2, 3, 4]
  @test vec(q; order = :xyzs) == [2, 3, 4, 1]
  @test_throws ArgumentError vec(q; order = :zyxs)
  @test matrix(q) == [1 -2 -3 -4; 2 1 -4 3; 3 4 1 -2; 4 -3 2 1]
end

@testset "construct unit quaternions" begin
  for e in eachcol(Matrix(1.0I, 4, 4))
    @test vec(UnitQuaternion(e)) == e
    @test vec(UnitQuaternion(3 * e)) == e
  end
  @test vec(UnitQuaternion(-2, [0, 0, 0])) == [1, 0, 0, 0]
  u = UnitQuaternion(1, 2, 3, 4)
  @test u isa UnitQuaternion{Float64}
  @test vec(u) ≈ [1, 2, 3, 4] / sqrt(30)
  @test UnitQuaternion([1, 2, 3, 4]) === UnitQuaternion(1, [2, 3, 4]) === u
  @test UnitQuaternion(Quaternion(1, 2, 3, 4)) === u
  @test UnitQuaternion(-1, -2, -3, -4) === u
  @test UnitQuaternion(u) === u
  @test Quaternion(u) isa Quaternion
  @test vec(Quaternion(u)) == vec(u)
  @test UnitQuaternion(1.0f0, 2, 3, 4) isa UnitQuaternion{Float32}
  @test_throws DomainError UnitQuaternion(0, 0, 0, 0)
  @test_throws DimensionMismatch UnitQuaternion([1, 2, 3])
end
