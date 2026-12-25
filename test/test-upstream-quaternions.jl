# Cases of test_quaternion.py, test_quaternions.py and test_angvec_nonunit_axis.py of
# spatialmath-python, and QuaternionTest.m and UnitQuaternionTest.m of spatialmath-matlab,
# that the other files don't have.
module TestUpstreamQuaternions

using LinearAlgebra: I, norm, normalize
using SpatialMath
using SpatialMath.Quaternions: q2v, qpositive, qqmul, qrand, v2q, vvmul
using SpatialMath.Transforms3D: angvec2r, rotx, roty, rotz
using SpatialMath.Vectors: isunitvec
using Test

const e = one(UnitQuaternion)
const rx, ry, rz = (R(UnitQuaternion, π / 2) for R in (Rx, Ry, Rz))

@testset "any axis length" begin
  q = from_angvec(UnitQuaternion, 0.5, [1, 2, 3])
  @test norm(q) ≈ 1
  @test angvec(q)[1] ≈ 0.5
  @test angvec(q)[2] ≈ [1, 2, 3] / √14
  @test rotation(q) ≈ angvec2r(0.5, [1, 2, 3])
  @test rotation(from_angvec(UnitQuaternion, 90, [0, 0, 4]; unit = :deg)) ≈ rotz(π / 2)
  @test vec(from_angvec(UnitQuaternion, 0.5, [1, 0, 0])) ≈ [cos(0.25), sin(0.25), 0, 0]
end

@testset "zero axis" begin
  for θ in (0, 1e-20, -1e-20), unit in (:rad, :deg)
    @test from_angvec(UnitQuaternion, θ, [0, 0, 0]; unit) ≈ e
    @test from_angvec(SO3, θ, [0, 0, 0]; unit) ≈ one(SO3)
  end
  for θ in (0.5, 1e-10, -1e-10, 4π)
    @test_throws DomainError from_angvec(UnitQuaternion, θ, [0, 0, 0])
    @test_throws DomainError from_angvec(SO3, θ, [0, 0, 0])
  end
  for θ in (1e-10, -1e-10)
    q = from_angvec(UnitQuaternion, θ, [2, 0, 0])
    @test real(q) ≈ cos(θ / 2)
    @test vec3(q) ≈ [sin(θ / 2), 0, 0]
  end
end

@testset "products as 3-vectors" begin
  p, q = from_rpy(UnitQuaternion, 0.1, 0.2, 0.3), from_rpy(UnitQuaternion, 0.2, 0.3, 0.4)
  @test UnitQuaternion(v2q(vvmul(q2v(vec(p)), q2v(vec(q))))) ≈ p * q
  # unlike `vec3(q)`, `q2v` doesn't depend on the sign
  @test q2v(vec(-p)) == q2v(vec(p)) == vec3(p) == -vec3(-p)
end

@testset "conversion of right angles and half turns" begin
  for R in (rotx, roty, rotz), θ in (0, π / 2, -π / 2, π, -π)
    @test rotation(UnitQuaternion(R(θ))) ≈ R(θ)
  end
  for (k, R) in enumerate((rotx, roty, rotz)), θ in (π, -π)
    @test vec(UnitQuaternion(R(θ))) ≈ I(4)[:, k+1] atol = 1e-15
  end
end

@testset "products and quotients of many unit quaternions" begin
  a, b = [ry, rz, rx], [rx, ry, rz]
  @test e * rx == rx * e == rx / e == rx
  @test a .* b == [ry * rx, rz * ry, rx * rz]
  @test ry .* b == [ry * rx, ry * ry, ry * rz]
  @test b .* ry == [rx * ry, ry * ry, rz * ry]
  @test all(b ./ b .≈ e)
  @test ry ./ b == [ry / rx, ry / ry, ry / rz]
  x, y, z = [1, 0, 0], [0, 1, 0], [0, 0, 1]
  @test rx * y ≈ z
  @test ry * [x y z] ≈ [-z y x]
  @test a .* Ref(y) ≈ [y, -x, z]
end

@testset "conjugate of a negative unit quaternion" begin
  q = -UnitQuaternion([0.5, -0.5, -0.5, -0.5])
  @test vec(q) == [-0.5, 0.5, 0.5, 0.5]
  @test conj(q) isa UnitQuaternion
  @test vec(conj(q)) == [-0.5, -0.5, -0.5, -0.5]
  @test q * conj(q) ≈ e
end

@testset "random quaternions" begin
  @test all(_ -> isunitvec(qrand()), 1:10)
end

@testset "MATLAB quotients and powers" begin
  q1, q2, q3 = Quaternion.(([1, 2, 3, 4], [4, 3, 2, 1], [-1, 2, -3, 4]))
  u = Quaternion([1, 0, 0, 0])
  for q in (q1, q2, q3)
    @test q / u ≈ q
    @test q / q ≈ q * inv(q) ≈ inv(q) * q ≈ u
    @test vec(q / 2) == vec(q) / 2
    @test q^0 ≈ u
    @test q^1 == q
    @test q^-1 ≈ inv(q)
    @test q^2 ≈ q * q
    @test q^-2 ≈ inv(q) * inv(q) # upstream only takes the conjugate
  end
  @test [q1, q2, q3] ./ [q2, q3, q1] == [q1 / q2, q2 / q3, q3 / q1]
  @test q2 ./ [q1, q2, q3] == [q2 / q1, q2 / q2, q2 / q3]
  @test vec(q1 - q2) == [-3, -1, 1, 3]
end

@testset "MATLAB interpolation" begin
  q = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4)
  @test interp(q, 0) ≈ e
  @test interp(q, 1) ≈ q
  @test interp(q, 0.5) * interp(q, 0.5) ≈ q
  @test interp(q, rx, 0) ≈ q
  @test interp(q, rx, 1) ≈ rx
  p, q = Rx(UnitQuaternion, 0.9π), Rx(UnitQuaternion, -0.9π)
  @test interp(p, q, 0.5; shortest = false) ≈ e
  @test interp(p, q, 0.5; shortest = true) ≈ Rx(UnitQuaternion, π)
end

end # module
