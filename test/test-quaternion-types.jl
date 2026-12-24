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

@testset "quaternion equality" begin
  q1, q2 = Quaternion(1, 2, 3, 4), Quaternion(-2, 1, -4, 3)
  @test q1 == q1
  @test q1 != q2
  @test ([q1, q1, q2, q2] .== q1) == [true, true, false, false]
  @test hash(q1) == hash(Quaternion(1, 2, 3, 4)) != hash(q2)
  @test q1 ≈ Quaternion(1, 2, 3, 4 + 1e-12)
  @test !(q1 ≈ q2)
  @test isapprox(q1, Quaternion(1, 2, 3, 4.1); atol = 0.2)
  # opposite plain quaternions are different
  @test !(q1 ≈ Quaternion(-1, -2, -3, -4))
end

@testset "unit quaternion equality" begin
  a, b = UnitQuaternion(0, 1, 0, 0), UnitQuaternion(0, -1, 0, 0)
  @test a == a
  @test a != b
  @test a ≈ b
  @test !(a ≈ UnitQuaternion(1, 0, 0, 1))
  # equal across both types, with the same hash
  u = UnitQuaternion(1, 2, 3, 4)
  @test u == Quaternion(u) && hash(u) == hash(Quaternion(u))
  @test length(Set([a, b, Quaternion(a), UnitQuaternion(0, 1, 0, 0)])) == 2
  # 0.0 == -0.0, but they have a different hash
  m, z = Quaternion(1, 0, 0, -0.0), Quaternion(1, 0, 0, 0)
  @test m == z && !isequal(m, z)
end

@testset "identity and zero" begin
  @test vec(one(Quaternion)) == vec(one(UnitQuaternion)) == [1, 0, 0, 0]
  @test one(UnitQuaternion) isa UnitQuaternion{Float64}
  @test one(UnitQuaternion{Float32}) isa UnitQuaternion{Float32}
  @test isone(one(Quaternion(1, 2, 3, 4)))
  @test vec(zero(Quaternion)) == zeros(4)
  @test iszero(zero(Quaternion{Float32}))
  @test zero(Quaternion(1.0f0, 2, 3, 4)) isa Quaternion{Float32}
end

@testset "convert and promote quaternions" begin
  q, u = Quaternion(1, 2, 3, 4), UnitQuaternion(1, 2, 3, 4)
  @test Quaternion{Float32}(q) === Quaternion(1.0f0, 2, 3, 4)
  @test Quaternion{Float32}(1, 2, 3, 4) === Quaternion{Float32}([1, 2, 3, 4])
  @test UnitQuaternion{Float32}(u) isa UnitQuaternion{Float32}
  @test UnitQuaternion{Float32}(2, [0, 0, 0]) === one(UnitQuaternion{Float32})
  @test [q, Quaternion{Float32}(q)] isa Vector{Quaternion{Float64}}
  @test [u, UnitQuaternion{Float32}(u)] isa Vector{UnitQuaternion{Float64}}
  @test [u, q] isa Vector{Quaternion{Float64}}
  @test Quaternion[u, q][1] === Quaternion(u)
  @test_throws MethodError convert(UnitQuaternion, q)
end

@testset "add and scale quaternions" begin
  p, q = Quaternion(1, 2, 3, 4), Quaternion(2, 2, 4, 7)
  u = UnitQuaternion(1, 0, 0, 0)
  @test p + q == Quaternion(3, 4, 7, 11)
  @test p - q == Quaternion(-1, 0, -1, -3)
  @test -p == Quaternion(-1, -2, -3, -4)
  @test 5 * p == p * 5 == Quaternion(5, 10, 15, 20)
  @test p / 2 == Quaternion(0.5, 1, 1.5, 2)
  @test sum([p, q, p]) == p + q + p
  # only negation keeps a unit quaternion
  @test -u isa UnitQuaternion
  @test vec(-u) == [-1, 0, 0, 0]
  @test u + u === Quaternion(2, 0, 0, 0)
  @test u - u === Quaternion(0, 0, 0, 0)
  @test u + p === p + u === Quaternion(2, 2, 3, 4)
  @test 2 * u === u * 2 === u / 0.5 === Quaternion(2, 0, 0, 0)
end
