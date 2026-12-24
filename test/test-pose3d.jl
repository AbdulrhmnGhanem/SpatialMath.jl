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

@testset "elementary rotations" begin
  for (f, rot) in ((Rx, rotx), (Ry, roty), (Rz, rotz))
    @test matrix(f(SO3, 0.2)) == rot(0.2)
    @test matrix(f(SE3, 0.2)) == r2t(rot(0.2))
    @test f(SO3, 30; unit = :deg) ≈ f(SO3, π / 6)
    @test f(SE3, 0.2; t = (1, 2, 3)) == SE3(1, 2, 3) * f(SE3, 0.2)
    @test f(SE3{Float32}, 0.2) isa SE3{Float32}
    @test f(SO3{Float32}, 0.2) isa SO3{Float32}
    @test f(SO3, big"0.2") isa SO3{BigFloat}
    @test_throws ArgumentError f(SO3, 0.2; unit = :grad)
    @test @inferred(f(SE3, 0.2)) isa SE3{Float64}
    @test f.(SE3, [0.1, 0.2]) == [f(SE3, 0.1), f(SE3, 0.2)]
  end
  @test Rx(SO3, 90; unit = :deg) * [0, 1, 0] == [0, 0, 1]
  @test Ry(SO3, 90; unit = :deg) * [0, 0, 1] == [1, 0, 0]
  @test Rz(SO3, 90; unit = :deg) * [1, 0, 0] == [0, 1, 0]
  @test Rx(SE3, π / 2) * Ry(SE3, π / 2) * Rx(SE3, -π / 2) ≈ Rz(SE3, π / 2)
  @test Rx(SO3, π / 4)^-2 ≈ Rx(SO3, -π / 2)
end

@testset "from angles and axes" begin
  # golden values from spatialmath-python
  @test matrix(from_euler(SO3, 0.1, 0.2, 0.3)) ≈ [
    0.902113004769273 -0.38355704238148136 0.19767681165408388
    0.38751720202221734 0.9216490856090721 0.019833838076209875
    -0.18979606097868743 0.05871080169382652 0.9800665778412416
  ]
  @test matrix(from_rpy(SO3, 0.1, 0.2, 0.3)) ≈ [
    0.9362933635841992 -0.2750958473182437 0.21835066314633444
    0.28962947762551555 0.9564250858492325 -0.03695701352462508
    -0.19866933079506122 0.09784339500725571 0.975170327201816
  ]
  @test matrix(from_rpy(SO3, 0.1, 0.2, 0.3; order = :xyz)) ≈ [
    0.975170327201816 -0.09784339500725571 0.19866933079506122
    0.1537919979889642 0.9447024859948943 -0.28962947762551555
    -0.15934507930797792 0.31299182578546797 0.9362933635841992
  ]
  @test matrix(from_rpy(SO3, 0.1, 0.2, 0.3; order = :yxz)) ≈ [
    0.9564250858492325 -0.03695701352462508 0.28962947762551555
    0.09784339500725571 0.975170327201816 -0.19866933079506122
    -0.2750958473182437 0.21835066314633444 0.9362933635841992
  ]
  for P in (SO3, SE3), f in (from_rpy, from_euler)
    @test f(P, [10, 20, 30]; unit = :deg) ≈ f(P, deg2rad.((10, 20, 30))...)
    @test f(P, 0.1, 0.2, 0.3) == f(P, (0.1, 0.2, 0.3)) isa P
    @test @inferred(f(P{Float32}, 0.1, 0.2, 0.3)) isa P{Float32}
    @test_throws DimensionMismatch f(P, [1, 2])
    @test_throws ArgumentError f(P, 1, 2, 3; unit = :turn)
  end
  @test_throws ArgumentError from_rpy(SO3, 1, 2, 3; order = :zzz)

  @test matrix(from_oa(SO3, [0, 1, 0], [0, 0, 1])) == I
  @test matrix(from_oa(SE3, [0, 1, 0], [0, 0, 1])) == I
  @test matrix(from_oa(SO3, [0, 1, 1], [1, 0, 1])) ≈ [
    0.5773502691896258 -0.4082482904638631 0.7071067811865475
    0.5773502691896258 0.8164965809277261 0
    -0.5773502691896258 0.4082482904638631 0.7071067811865475
  ]
  @test_throws DomainError from_oa(SO3, [0, 1, 0], [0, 2, 0])
end
