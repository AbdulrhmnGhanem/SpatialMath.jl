# Cases of test_pose2d.py and test_pose3d.py of spatialmath-python, and SE3Test.m,
# DifferentialMotionTest.m and TransformationsTest.m of spatialmath-matlab, that the other
# files don't have.
module TestUpstreamPoses

using LinearAlgebra: I, det, diagm
using Random: MersenneTwister
using SpatialMath
using SpatialMath.Transforms2D
using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using Test

@testset "rotated basis vectors" begin
  x, y, z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
  for (R, images) in ((Rx, (x, z, -y)), (Ry, (-z, y, x)), (Rz, (y, -x, z)))
    X = R(SO3, π / 2)
    for (v, image) in zip((x, y, z), images)
      @test X * v ≈ image atol = 1e-15
      @test SE3(X) * v ≈ image atol = 1e-15
    end
    @test X * [x y z] ≈ [images[1] images[2] images[3]]
  end
  @test Rx(SO3, π / 2) * Ry(SO3, π / 2) * Rx(SO3, -π / 2) ≈ Rz(SO3, π / 2)
end

@testset "products, quotients and powers of $P" for P in (SO3, SE3)
  rx, ry, rz = Rx(P, π / 2), Ry(P, π / 2), Rz(P, π / 2)
  R = [rx, ry, rz]
  @test R .* rx == [rx * rx, ry * rx, rz * rx]
  @test rx .* R == [rx * rx, rx * ry, rx * rz]
  @test R .* R == [rx * rx, ry * ry, rz * rz]
  @test R ./ rx == [rx / rx, ry / rx, rz / rx]
  @test rx ./ R == [rx / rx, rx / ry, rx / rz]
  @test all(R ./ R .≈ one(P))
  @test rx^2 ≈ Rx(P, π)
  @test Rx(P, π / 4)^-2 ≈ Rx(P, -π / 2)
  @test rx .* [[1, 0, 0], [0, 1, 0]] ≈ [[1, 0, 0], [0, 0, 1]]
end

@testset "products of planar poses" begin
  rng = MersenneTwister(1)
  X, Y = rand(rng, SE2), rand(rng, SE2)
  A, B = matrix(X), matrix(Y)
  @test matrix(X * Y) ≈ A * B
  @test X * one(SE2) == X
  @test matrix.([X, X, Y] .* [Y, X, X]) ≈ [A * B, A * A, B * A]
  for v in ([0, 1], [1 0; 0 1])
    @test X * v ≈ h2e(A * e2h(v))
  end
end

@testset "MATLAB differential motion" begin
  T = SE3(1, 2, 3) * Ry(SE3, π / 2)
  d = [4, 5, 6, 1, 2, 3] * 1e-3
  # MATLAB leaves the result of the first order unnormalised
  D = matrix(from_delta(SE3, d))
  @test delta2tr(d) ≈ rt2tr(I + skew(d[4:6]), d[1:3])
  @test D ≈ delta2tr(d) atol = 2e-5
  @test isrot(D[1:3, 1:3]; check = true)
  @test increment(T, d) ≈ T * from_delta(SE3, d)

  @test tr2delta(transl(0.1, 0.2, 0.3)) ≈ [0.1, 0.2, 0.3, 0, 0, 0]
  @test tr2delta(transl(0.1, 0.2, 0.3), transl(0.2, 0.4, 0.6)) ≈ [0.1, 0.2, 0.3, 0, 0, 0]
  for (k, R) in enumerate((trotx, troty, trotz))
    @test tr2delta(R(0.001)) ≈ 0.001 * I(6)[:, k+3] atol = 1e-9
    @test tr2delta(R(0.001), R(0.002)) ≈ 0.001 * I(6)[:, k+3] atol = 1e-9
  end
  @test_throws DimensionMismatch tr2delta(ones(3, 3))

  O = zeros(3, 3)
  for T in (transl(1, 2, 3), transl(1, 2, 3) * trotx(π / 2) * trotz(π / 2))
    # `tr2jac` maps from the frame B to A, and MATLAB's the other way
    R, t = tr2rt(inv(T))
    @test tr2jac(T) ≈ inv([R O; O R])
    J = tr2jac(T; samebody = true)
    @test J ≈ [R skew(t)*R; O R]
  end
end

@testset "MATLAB chains, scale and normalisation" begin
  @test trchain(:Tx => 0, :Ty => 0, :Tz => 0, :Rx => 0, :Ry => 0, :Rz => 0) == I
  @test trchain(:Tx => 1, :Ty => 2, :Tz => 3) ≈ transl(1, 2, 3)
  @test trchain(:Rx => 0.3, :Ry => 0.4, :Rz => 0.5) ≈ trotx(0.3) * troty(0.4) * trotz(0.5)
  @test trchain2(:Tx => 0, :Ty => 0, :R => 0) == I
  @test trchain2(:Tx => 1, :Ty => 2) ≈ transl2(1, 2)
  @test trchain2(:R => 0.3, :Rz => 0.4) ≈ trot2(0.7)

  @test trscale(1) == I
  @test trscale([1, 2, 3]) == trscale(1, 2, 3) == diagm([1, 2, 3, 1])

  R = [0.9 0.2 0.1; 0 0.6 0.2; 0 0.3 0.4]
  @test det(trnorm(R)) ≈ 1
  T = trnorm(rt2tr(R, [1, 2, 3]))
  @test ishom(T; check = true)
  @test T[1:3, 4] == [1, 2, 3]
end

@testset "MATLAB interpolation" begin
  for (T0, T1, Tm, f) in (
    (transl(1, 2, 3), transl(-1, -2, -3) * trotx(π), trotx(π / 2), trinterp),
    (transl2(1, 2), transl2(-1, -2) * trot2(π), trot2(π / 2), trinterp2),
  )
    @test f(T0, T1, 0) ≈ T0
    @test f(T0, T1, 0.5) ≈ Tm atol = 1e-15
    @test f(T0, T1, 1) ≈ T1
    @test f.(Ref(T0), Ref(T1), [0.5, 0, 1]) ≈ [Tm, T0, T1]
  end
  for s in (-1, 1.7)
    @test_throws DomainError trinterp(transl(1, 2, 3), trotx(π), s)
    @test_throws DomainError interp(SE2(1, 2, 0), SE2(0, 0, π), s)
  end
  for (T1, Tm, f) in (
    (transl(2, 4, 6) * trotx(π), transl(1, 2, 3) * trotx(π / 2), trinterp),
    (transl2(2, 4) * trot2(π), transl2(1, 2) * trot2(π / 2), trinterp2),
  )
    @test f(nothing, T1, 0) ≈ I
    @test f(nothing, T1, 0.5) ≈ Tm
    @test f(nothing, T1, 1) ≈ T1
  end
end

end # module
