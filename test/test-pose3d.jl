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

@testset "from two axes" begin
  v1, v2, v3 = [1, 73, -42], [0, 0.02, 57], [-2, 3, 9]
  # golden values from spatialmath-python
  Rxy = from_two_vectors(SO3; x = v1, y = v2)
  @test matrix(Rxy) ≈ [
    1.1872834332813964e-02 6.8247619454704289e-03 9.9990622481775415e-01
    8.6671690629541942e-01 4.9861233718599413e-01 -1.3694580958088728e-02
    -4.9865904197818650e-01 8.6679822325054867e-01 4.8051161256465122e-06
  ]
  Ryz = from_two_vectors(SO3; y = v2, z = v3)
  @test matrix(Ryz) ≈ [
    -8.3178049374766094e-01 0 -5.5510468401995816e-01
    -5.5510464984915897e-01 3.5087717138336966e-04 8.3178044254541916e-01
    1.9477356135058212e-04 9.9999993844260349e-01 -2.9185278685807864e-04
  ]
  Rxz = from_two_vectors(SO3; x = v3, z = v1)
  @test matrix(Rxz) ≈ [
    -0.20628424925175867 0.9780510960011991 -0.029374514829891767
    0.309426373877638 0.09368305517252865 0.946297418533136
    0.928279121632914 0.1861170029427569 -0.3219601428065768
  ]
  @test all(R -> isR(matrix(R)), (Rxy, Ryz, Rxz))
  @test matrix(from_two_vectors(SO3; x = "-y", z = :z)) == [0 1 0; -1 0 0; 0 0 1]
  @test from_two_vectors(SE3; x = "+x", y = [1, 1, 0]) == one(SE3)
  @test_throws ArgumentError from_two_vectors(SO3; x = v1)
  @test_throws ArgumentError from_two_vectors(SO3; x = v1, y = v2, z = v3)
  @test_throws ArgumentError from_two_vectors(SO3; x = :w, y = v2)
  @test_throws ArgumentError from_two_vectors(SO3; x = "--x", y = v2)
  @test_throws DomainError from_two_vectors(SO3; x = v1, y = 2 * v1)
end

@testset "rotation between two vectors" begin
  # golden value from spatialmath-python
  @test matrix(from_two_vectors(SO3, [1, 2, 3], [-2, 1, 0.5])) ≈ [
    0.22128138867385327 -0.4326788777615902 -0.8739699856205259
    0.7337448092780186 0.6641956917701375 -0.1430476769876139
    0.6423808075309654 -0.6096171518034573 0.46445002566789173
  ]
  v = [1, 2, 3]
  w = from_euler(SO3, 0.3, 0.4, 0.5) * v
  @test from_two_vectors(SO3, v, w) * v ≈ w
  @test from_two_vectors(SE3, v, 5w) * v ≈ w
  @test from_two_vectors(SO3, v, v) ≈ one(SO3)
  for a in ([1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3], [-3, 1, 2])
    u, p = normalize(a), normalize(cross(a, [0.3, -0.5, 0.7]))
    # opposite, or nearly so
    for δ in (0, 1e-17, 1e-15, 1e-12, 1e-8, 1e-4, 1)
      b = normalize(-u + δ * p)
      R = from_two_vectors(SO3, u, b)
      @test isR(matrix(R))
      @test R * u ≈ b atol = 1e-15
      # the rotation is the smallest one
      @test (tr(matrix(R)) - 1) / 2 ≈ dot(u, b) atol = 1e-14
    end
  end
  @test @inferred(from_two_vectors(SO3, SA[1, 0, 0], SA[0, 1, 0])) ≈ Rz(SO3, π / 2)
  @test_throws DomainError from_two_vectors(SO3, [0, 0, 0], [1, 0, 0])
end

@testset "conversion from a planar pose" begin
  c, s = cos(0.4), sin(0.4)
  X = SE2([c -s 1; s c 2; 0 0 1])
  @test SE3(X) ≈ SE3(1, 2, 0) * Rz(SE3, 0.4)
  @test SE3(X; z = 3) ≈ SE3(1, 2, 3) * Rz(SE3, 0.4)
  @test SE3{Float32}(X) isa SE3{Float32}
  @test SE3{Float32}(Rx(SO3, 0.1)) isa SE3{Float32}
  @test SO3{Float32}(Rx(SE3, 0.1)) isa SO3{Float32}
end

@testset "axis directions" begin
  R = from_rpy(SO3, RPY1...)
  @test hcat(nvec(R), ovec(R), avec(R)) == matrix(R)
  @test nvec(SE3(R, (1, 2, 3))) === nvec(R)
  @test avec(Rx(SO3, 90; unit = :deg)) == [0, -1, 0]
end

@testset "angles" begin
  for P in (SO3, SE3)
    for order in (:zyx, :xyz, :yxz)
      X = from_rpy(P, RPY2...; order)
      @test rpy(X; order) ≈ [RPY2...]
      @test rpy(X; order, unit = :deg) ≈ rad2deg.([RPY2...])
      # gimbal lock
      for pitch in (π / 2, -π / 2)
        Y = from_rpy(P, 0.3, pitch, 0.5; order)
        @test rpy(Y; order)[1] == 0
        @test from_rpy(P, rpy(Y; order); order) ≈ Y
      end
    end
    X = from_euler(P, 0.1, 0.2, 0.3)
    @test euler(X) ≈ [0.1, 0.2, 0.3]
    @test euler(X; unit = :deg) ≈ rad2deg.([0.1, 0.2, 0.3])
    @test euler(X; flip = true)[2] ≈ -0.2
    @test from_euler(P, euler(X; flip = true)) ≈ X
    for θ in (0, π)
      Y = from_euler(P, 0.1, θ, 0.3)
      @test from_euler(P, euler(Y)) ≈ Y
    end
    @test (@allocated rpy(X)) == 0
  end
end

@testset "projection to a plane" begin
  X = SE3(3.3, 0, 0) * Rz(SE3, 1.5)
  Y = yaw_SE2(X)
  @test rotation(Y) ≈ rotation(X)[1:2, 1:2]
  @test translation(Y) == translation(X)[1:2]
  @test SE3(yaw_SE2(SE3(1, 2, 0) * Rz(SE3, 0.4))) ≈ SE3(1, 2, 0) * Rz(SE3, 0.4)

  # golden values from spatialmath-python, with the heading negated for :xyz
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  pose2(x, y, c, s) = [c -s x; s c y; 0 0 1]
  @test matrix(yaw_SE2(T)) ≈ pose2(1, 2, 0.955336489125606, 0.29552020666133955)
  @test matrix(yaw_SE2(T; order = :yxz)) ≈
        pose2(3, 1, 0.9758369641415094, 0.218499930011619)
  @test matrix(yaw_SE2(T; order = :xyz)) ≈
        pose2(3, 2, 0.9992826431093814, -0.03787082228218125)
  # The projection of a planar motion is the same motion in the plane.
  for (order, forward, side, R) in ((:zyx, 1, 2, Rz), (:xyz, 3, 2, Rx), (:yxz, 3, 1, Ry))
    A = R(SE3, 0.7; t = (1, 2, 3))
    @test yaw_SE2(A * A; order) ≈ yaw_SE2(A; order) * yaw_SE2(A; order)
    axis = [i == forward for i = 1:3]
    @test translation(yaw_SE2(A * SE3(axis); order)) ≈ (A*axis)[[forward, side]]
    @test (yaw_SE2(A; order) * [1, 0]) ≈ (A*axis)[[forward, side]]
  end
  @test_throws ArgumentError yaw_SE2(T; order = :zzz)
end

@testset "random poses" begin
  rng = SpatialMath.Random.Xoshiro(32)
  for P in (SO3, SE3)
    @test rand(P) isa P{Float64}
    @test @inferred(rand(rng, P)) isa P{Float64}
    @test rand(rng, P{Float32}) isa P{Float32}
    @test rand(P, 3) isa Vector{P{Float64}}
    @test rand(rng, P, 2, 3) isa Matrix{P{Float64}}
    @test rand(rng, P{Float32}, 2) isa Vector{P{Float32}}
    @test isvalid_pose(P, matrix(rand(rng, P)))
    @test rand(SpatialMath.Random.Xoshiro(1), P) == rand(SpatialMath.Random.Xoshiro(1), P)
    limited = [rotation(rand(rng, P; theta_range = (0.1, 0.7))) for _ = 1:200]
    angles = [acos((tr(R) - 1) / 2) for R in limited]
    @test all(θ -> 0.1 - 1e-9 <= θ <= 0.7 + 1e-9, angles)
    @test rand(P; theta_range = (10, 20), unit = :deg) isa P
    @test_throws DomainError rand(P; theta_range = (1, 4))
  end
  ts = [translation(rand(rng, SE3; xrange = (2, 3), zrange = (-5, -4))) for _ = 1:200]
  @test all(t -> 2 <= t[1] <= 3 && -1 <= t[2] <= 1 && -5 <= t[3] <= -4, ts)
  # the mean of uniformly distributed rotation matrices is zero
  @test norm(sum(matrix, rand(rng, SO3, 20_000)) / 20_000) < 0.03
end

@testset "angle and axis" begin
  # golden values from spatialmath-python
  @test matrix(from_angvec(SO3, 0.7, [1, 2, 3])) ≈ [
    0.781639173907025 -0.4829292842142122 0.3947397981737998
    0.5501172307043584 0.8320301337746346 -0.07139249941787587
    -0.29395787843858057 0.27295633888831433 0.9160150668873173
  ]
  @test matrix(from_eulervec(SO3, [0.42, 0.73, -1.17])) ≈ [
    0.20278582993836225 0.9333592619990458 0.2961729143875347
    -0.6763123963550264 0.35222680776304094 -0.646944988719736
    -0.7081521374060318 -0.06911413700288965 0.7026690446815018
  ]
  θ, v = angvec(from_rpy(SO3, RPY1...))
  @test θ ≈ 0.3655021863566987
  @test v ≈ [0.1885751069483375, 0.5833779794405829, 0.790006051966215]
  for P in (SO3, SE3)
    @test from_angvec(P, 0.2, [1, 0, 0]) ≈ Rx(P, 0.2)
    @test from_angvec(P, 30, [0, 2, 0]; unit = :deg) ≈ Ry(P, π / 6)
    @test angvec(Ry(P, 0.2); unit = :deg)[1] ≈ rad2deg(0.2)
    @test from_angvec(P, 0, [0, 0, 0]) == one(P)
    @test_throws DomainError from_angvec(P, 0.5, [0, 0, 0])
    @test angvec(one(P)) == (0, [0, 0, 0])
    @test eulervec(one(P)) == [0, 0, 0]
    for w in ([0.42, 0.73, -1.17], [1e-9, 0, 2e-9], [0, π, 0], [0, 0, π - 1e-9])
      X = from_eulervec(P, w)
      @test eulervec(X) ≈ w
      @test from_angvec(P, angvec(X)...) ≈ X
    end
    @test @inferred(eulervec(Rx(P, 0.2))) ≈ [0.2, 0, 0]
  end
end

@testset "exponential and logarithm" begin
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  # golden values from spatialmath-python
  @test log(T) ≈ [
    0 -0.2887489392286753 0.21322592695788625 0.9655907771831372
    0.2887489392286753 0 -0.06892461388206564 1.9609459011044328
    -0.21322592695788625 0.06892461388206564 0 3.0370529113067093
    0 0 0 0
  ]
  @test matrix(exp(SE3, [1, 2, 3, 0.1, 0.2, 0.3])) ≈ [
    0.9357548032779188 -0.28316496056507373 0.21019170595074288 1
    0.3029327134026371 0.9505806179060914 -0.06803131640494002 2
    -0.18054007669439776 0.12733457491763028 0.9752903089530457 3
    0 0 0 1
  ]
  @test exp(SE3, log(T)) ≈ T
  @test exp(SE3, vexa(log(T))) ≈ T
  R = SO3(T)
  @test exp(SO3, log(R)) ≈ R
  @test log(R) ≈ log(T)[1:3, 1:3]
  @test vex(log(R)) ≈ eulervec(R)
  @test log(one(SE3)) == zeros(4, 4)
  @test exp(SE3, [1, 2, 3, 0, 0, 0]) == SE3(1, 2, 3)
  @test exp(SE3, log(Rx(SE3, π; t = (1, 2, 3)))) ≈ Rx(SE3, π; t = (1, 2, 3))
  @test exp(SE3{Float32}, zeros(6)) isa SE3{Float32}
  @test_throws DimensionMismatch exp(SE3, [1, 2, 3])
  @test_throws DimensionMismatch exp(SO3, zeros(4, 4))
  @test_throws DomainError exp(SO3, ones(3, 3))
  @test @inferred(log(T)) isa SMatrix{4,4}
  @test (@allocated log(T)) == 0
end

@testset "rotation and translation vectors" begin
  T = from_rtvec(SE3, [0, 1, 0], [2, 3, 4])
  @test T ≈ Ry(SE3, 1; t = (2, 3, 4))
  r, t = rtvec(T)
  @test r ≈ [0, 1, 0]
  @test t == [2, 3, 4]
end

@testset "normalisation" begin
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  D = SE3(matrix(T) + 1e-5 * [1 2 3 0; -1 1 0 0; 2 1 -3 0; 0 0 0 0]; check = false)
  @test !isR(rotation(D))
  N = normalize(D)
  @test isR(rotation(N))
  @test N ≈ T atol = 1e-4
  @test translation(N) == [1, 2, 3]
  @test avec(N) ≈ normalize(avec(D))
  @test isR(matrix(normalize(SO3(D))))
  @test isR(rotation(normalize(D / T)))
end

@testset "differential motion" begin
  d = [0.01, 0.02, 0.03, 0.04, 0.05, 0.06]
  # golden values from spatialmath-python
  @test matrix(from_delta(SE3, d)) ≈ [
    0.9969687111913651 -0.05969587131474962 0.049897814114458525 0.01
    0.06171331878381054 0.997295342162246 -0.039918251291566814 0.02
    -0.047379902808215836 0.04287660725222732 0.9979562822891704 0.03
    0 0 0 1
  ]
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  X = increment(T, d / 10)
  @test delta(T, X)[1:3] ≈ [0.001, 0.002, 0.003]
  @test delta(T, X)[4:6] ≈
        [0.004014905999251668, 0.004987833066112379, 0.006009707052324275]
  @test X ≈ T * exp(SE3, d / 10) atol = 1e-4
  @test isR(rotation(X))
  @test delta(X) == delta(one(SE3), X)
  @test delta(T, T) ≈ zeros(6) atol = 1e-15
  @test increment(T, zeros(6)) ≈ T
  @test_throws DimensionMismatch from_delta(SE3, [1, 2, 3])
end

@testset "adjoints and velocity" begin
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  U = SE3(-1, 0.5, 2) * from_rpy(SE3, RPY2...)
  R, O = rotation(T), zeros(3, 3)
  # golden values from spatialmath-python
  @test Ad(T) ≈ [
    R [
      -1.2662270944666691 -2.673588467533186 2.0612116949775072
      3.007549421547659 -0.9231309369619869 -0.3201183377628126
      -1.582957249542883 1.5066167804857198 -0.473658339817294
    ];
    O R
  ]
  @test Ad(T * U) ≈ Ad(T) * Ad(U)
  @test Ad(inv(T)) ≈ inv(Ad(T))
  @test Ad(SO3(T)) == R
  @test exp(Matrix(ad(T))) ≈ Ad(T)
  @test exp(Matrix(ad(SO3(T)))) ≈ R
  @test jacob(T) == [R O; O R] == velxform(T)
  @test velxform(T; samebody = true) == Ad(T)
  # Ad(T) maps the twist of a motion between frames
  S = [0.1, -0.2, 0.3, 0.4, 0.5, -0.6]
  @test T * exp(SE3, S) * inv(T) ≈ exp(SE3, Ad(T) * S)
  @test @inferred(Ad(T)) isa SMatrix{6,6}
end

@testset "interpolation" begin
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  U = SE3(-1, 0.5, 2) * from_rpy(SE3, RPY2...)
  # golden values from spatialmath-python
  @test matrix(interp(T, U, 0.3)) ≈ [
    0.8197539615294388 -0.5390787469458395 0.1933844542565272 0.4
    0.502546900116951 0.8390175728081326 0.20855724802076087 1.55
    -0.27468173535864127 -0.07378087225327036 0.958700332298843 2.7
    0 0 0 1
  ]
  @test matrix(interp(T, 0.3)) ≈ [
    0.9942079507071864 -0.08579052002080428 0.06473436046781461 0.3
    0.08711188162266043 0.9960382769379931 -0.017868154760732134 0.6
    -0.06294498257030959 0.023403793473577246 0.9977425477648377 0.9
    0 0 0 1
  ]
  for (X, Y) in ((T, U), (SO3(T), SO3(U)))
    @test interp(X, Y, 0) ≈ X
    @test interp(X, Y, 1) ≈ Y
    @test interp(X, 0) ≈ one(X)
    @test interp(X, 1) ≈ X
    @test interp(X, X, 0.5) ≈ X
    @test interp(X, 0.4) ≈ interp(one(X), X, 0.4)
    @test_throws DomainError interp(X, Y, 1.1)
    @test_throws DomainError interp(X, -0.1)
    @test @inferred(interp(X, Y, 0.3)) isa typeof(X)
  end
  @test interp(SO3(T), SO3(U), 0.3) ≈ SO3(interp(T, U, 0.3))
  @test interp(Rx(SO3, -3), Rx(SO3, 3), 0.5) ≈ Rx(SO3, π)
end

# spatialmath-python issue 165
@testset "interpolation has a constant rate" begin
  X = SE3(
    [
      0.2852875203191073 0.9581330588259315 -0.024332536551692617 0.5705748101710814
      0.9582072394229962 -0.28568756930438033 -0.014882844564011068 0.29623210833184527
      -0.021211248608609852 -0.019069722856395098 -0.9995931315303468 0.10764106509086407
      0 0 0 1
    ],
  )
  Y = SE3(
    [
      0.42058255728234184 0.9064420651629983 -0.038380919906699236 0.5150284150005691
      0.9070822373513454 -0.4209501599465646 -0.0016665901233428627 0.25796537207802533
      -0.01766712176680449 -0.0341137119645545 -0.9992617912561634 0.1558725490743694
      0 0 0 1
    ],
  )
  for shortest in (true, false)
    path = interp.(X, Y, range(0, 1, 15); shortest)
    @test all(Z -> isvalid_pose(SE3, matrix(Z)), path)
    steps = [norm(eulervec(path[i] \ path[i+1])) for i = 1:14]
    @test all(≈(steps[1]), steps)
  end
end

@testset "Cartesian trajectory" begin
  X, Y = SE3(1, 2, 3), SE3(4, 5, 9) * Rx(SE3, 1.2)
  path = ctraj(X, Y, 7)
  @test path isa Vector{SE3{Float64}}
  @test length(path) == 7
  @test path[1] ≈ X && path[end] ≈ Y
  @test path[4] ≈ interp(X, Y, 0.5)
  s = [(translation(Z)[1] - 1) / 3 for Z in path]
  @test s ≈ [0, 1, 4, 8, 12, 15, 16] / 16
  @test ctraj(X, Y, [0, 0.3, 1]) == interp.(X, Y, [0, 0.3, 1])
  @test_throws ArgumentError ctraj(X, Y, 1)
  @test_throws DomainError ctraj(X, Y, [0, 2])
end

@testset "angular distance" begin
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  U = SE3(-1, 0.5, 2) * from_rpy(SE3, RPY2...)
  # golden values from spatialmath-python
  golden = (
    0.1628796750914211,
    0.5787988141549685,
    0.5787988141549685,
    0.5787988141549685,
    1.157597628309937,
    1.547202796339136,
    1.1575976283099367,
  )
  for metric = 0:6
    d = golden[metric+1]
    @test angdist(T, U; metric) ≈ d
    @test angdist(U, T; metric) ≈ d
    @test angdist(SO3(T), SO3(U); metric) ≈ d
    @test angdist(T, T; metric) ≈ 0 atol = 1e-15
    @test angdist(Rx(SE3, 0.1), Rx(SE3, 0.1; t = (1, 2, 3)); metric) == 0
    @test angdist(Rx(SO3, 0.1), Rx(SO3, 0.1 + 1e-6); metric) > 0
    @test @inferred(angdist(T, U; metric)) isa Float64
  end
  @test angdist(T, U) == angdist(T, U; metric = 6)
  @test angdist(one(SO3), Rx(SO3, π)) ≈ π
  @test angdist(one(SO3), Rx(SO3, 1e-9)) ≈ 1e-9
  @test_throws ArgumentError angdist(T, U; metric = 7)
  @test_throws MethodError angdist(T, SO3(U))
end

@testset "single-line printing" begin
  T = SE3(1, 2, 3) * from_rpy(SE3, RPY1...)
  @test strline(T) == "t = 1, 2, 3; rpy/zyx = 5.73°, 11.5°, 17.2°"
  @test sprint(printline, T) == strline(T) * "\n"
  @test sprint(io -> printline(io, SO3(T); unit = :rad, label = "R")) ==
        strline(SO3(T); unit = :rad, label = "R") * "\n"
  @test occursin("eul", strline(T; orient = :eul))
end

@testset "mean" begin
  mean = SpatialMath.Statistics.mean
  Rs = [from_rpy(SO3, r...) for r in (RPY1, RPY2, (0.5, -0.2, 0.4))]
  # golden value from spatialmath-python
  @test matrix(mean(Rs)) ≈ [
    0.7872116278202961 -0.6020669547930106 0.13346623157484652
    0.5996683507057975 0.7978371114033707 0.06207908528090806
    -0.14386007850098081 0.031166097185827635 0.989107148998477
  ]
  @test norm(sum(R -> eulervec(mean(Rs) \ R), Rs)) < 1e-14
  for P in (SO3, SE3)
    X = from_rpy(P, RPY1...)
    @test mean(fill(X, 100)) ≈ X
    @test mean(Rz.(P, range(0.3, 0.7, 51))) ≈ Rz(P, 0.5)
    rng = SpatialMath.Random.Xoshiro(0)
    noisy = [from_rpy(P, RPY1 .+ 1e-5 .* Tuple(randn(rng, 3))) for _ = 1:100]
    @test mean(noisy) ≈ X atol = 1e-5
    @test @inferred(mean([X, X])) isa P{Float64}
    @test mean([P{Float32}(X), P{Float32}(Rx(P, 1))]) isa P{Float32}
    @test_throws ArgumentError mean(P{Float64}[])
  end
  @test mean(Tz.(SE3, range(-2, 1, 51))) ≈ Tz(SE3, -0.5)
end

@testset "element types and allocations" begin
  T = SE3{BigFloat}(SE3(1, 2, 3)) * from_rpy(SE3, big.((0.1, 0.2, 0.3)))
  @test T isa SE3{BigFloat}
  @test exp(SE3, log(T)) ≈ T atol = 1e-60
  @test interp(one(T), T, big(0.5))^2 isa SE3{BigFloat}
  @test rpy(T) ≈ big.([0.1, 0.2, 0.3]) atol = 1e-60
  X, Y = SE3(1, 2, 3) * Rx(SE3, 0.3), SE3(3, 2, 1) * Ry(SE3, 0.4)
  f(X, Y) = (interp(X, Y, 0.3), delta(X, Y), angdist(X, Y), normalize(X), Ad(X), yaw_SE2(X))
  g(x) = (from_rpy(SE3, x, x, x), Rx(SE3, x; t = (x, x, x)), from_eulervec(SO3, (x, x, x)))
  f(X, Y), g(0.1)
  @test (@allocated f(X, Y)) == 0
  @test (@allocated g(0.1)) == 0
end
