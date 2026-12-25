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

const HALFPI = (Rx = [1, 1, 0, 0], Ry = [1, 0, 1, 0], Rz = [1, 0, 0, 1])

@testset "quaternion products" begin
  q1, q2, q3 = Quaternion(1, 2, 3, 4), Quaternion(4, 3, 2, 1), Quaternion(-1, 2, -3, 4)
  e = one(Quaternion)
  @test q1 * e == e * q1 == q1
  @test q1 * q2 == Quaternion(-12, 6, 24, 12)
  @test q1 * q1 == Quaternion(-28, 4, 6, 8)
  @test matrix(q1) * vec(q2) == vec(q1 * q2)
  @test (q1 * q2) * q3 == q1 * (q2 * q3)
  @test q1 .* [q1, q2, q3] == [q1 * q1, q1 * q2, q1 * q3]
  @test prod([q1, q2, q3]) == q1 * q2 * q3
  @test prod(Quaternion{Float64}[]) == e
  @test conj(q1) == Quaternion(1, -2, -3, -4)
  @test conj(q1 * q2) == conj(q2) * conj(q1)
end

@testset "quaternion quotients" begin
  q1, q2 = Quaternion(1, 2, 3, 4), Quaternion(4, 3, 2, 1)
  e = one(Quaternion)
  @test q1 * inv(q1) ≈ inv(q1) * q1 ≈ e
  @test q1 / q1 ≈ q1 \ q1 ≈ e
  @test q1 / e == q1
  @test (q1 / q2) * q2 ≈ q1
  @test q2 * (q2 \ q1) ≈ q1
  @test_throws DomainError inv(zero(Quaternion))
end

@testset "quaternion powers" begin
  q = Quaternion(1, 2, 3, 4)
  @test q^0 == one(Quaternion)
  @test q^1 == q
  @test q^2 == q * q
  @test q^3 == Quaternion(-86, -52, -78, -104)
  @test q^-1 == inv(q)
  @test q^-2 * q^2 ≈ one(Quaternion)
end

@testset "unit quaternion products" begin
  rx, ry, rz = UnitQuaternion.(values(HALFPI))
  e = one(UnitQuaternion)
  @test rx * e == e * rx == rx
  @test ry * rx ≈ UnitQuaternion(1, 1, 1, -1)
  @test ry / ry ≈ e
  @test (ry / rx) * rx ≈ ry
  @test rx * (rx \ ry) ≈ ry
  q = rx * ry * rz
  @test q^0 == e
  @test q^2 ≈ q * q
  @test q^-1 ≈ inv(q)
  @test q^-3 * q^3 ≈ e
  @test prod([rx, ry, rz]) == q
  @test prod(UnitQuaternion{Float64}[]) == e
  # the sign is kept, unlike in the constructor
  m = -UnitQuaternion(1, -1, -1, -1)
  @test vec(conj(m)) == [-0.5, -0.5, -0.5, -0.5]
  @test vec(m * conj(m)) == [1, 0, 0, 0]
  @test vec(rx * m) == -vec(rx * -m)
  @test matrix(rx) * vec(ry) ≈ vec(rx * ry)
end

@testset "types of quaternion products" begin
  q, u = Quaternion(2, 0, 0, 0), one(UnitQuaternion)
  for x in (u * u, u / u, u \ u, u^2, u^-2, conj(u), inv(u), prod([u, u]))
    @test x isa UnitQuaternion{Float64}
  end
  for x in (q * q, q * u, u * q, q / u, u / q, u \ q, q^2, conj(q), inv(q))
    @test x isa Quaternion{Float64}
  end
  @test UnitQuaternion{Float32}(u) * u isa UnitQuaternion{Float64}
  @test_throws MethodError q * [1, 2, 3]
  @test_throws MethodError q * one(SE3)
end

@testset "quaternion norm" begin
  q = Quaternion(1, 2, 3, 4)
  @test norm(q) ≈ sqrt(30)
  @test abs2(q) == 30
  @test q * conj(q) == Quaternion(30, 0, 0, 0)
  @test dot(q, Quaternion(4, 3, 2, 1)) == 20
  rx, ry = UnitQuaternion(HALFPI.Rx), UnitQuaternion(HALFPI.Ry)
  @test dot(rx, ry) ≈ 0.5
  @test norm(rx) ≈ 1
end

@testset "normalize quaternions" begin
  for q in (Quaternion(1, 2, 3, 4), Quaternion(-1, 2, 3, 4), Quaternion(0, -2, 0, 0))
    u = normalize(q)
    @test u isa UnitQuaternion
    @test norm(u) ≈ 1
    @test norm(q) * u ≈ q
  end
  u = -UnitQuaternion(1, 2, 3, 4)
  @test vec(normalize(u)) ≈ vec(u)
  @test_throws DomainError normalize(zero(Quaternion))
end

@testset "rounding errors of long products" begin
  u = UnitQuaternion(1, 0.2, -0.3, 0.1)
  q = foldl(*, Iterators.repeated(u, 100_000))
  @test abs(norm(q) - 1) < 1e-10
  @test abs(norm(normalize(q)) - 1) < 1e-15
end

@testset "quaternion exponential and logarithm" begin
  q1, q2 = Quaternion(4, 3, 2, 1), Quaternion(-1, 2, -3, 4)
  @test exp(log(q1)) ≈ q1
  @test exp(log(q2)) ≈ q2
  # from spatialmath-python
  @test log(Quaternion(1, 2, 3, 4)) ≈ Quaternion(
    1.7005986908310777,
    0.515190292664085,
    0.7727854389961275,
    1.03038058532817,
  )
  @test exp(Quaternion(0.1, 0.2, 0.3, 0.4)) ≈ Quaternion(
    0.9487565951592432,
    0.2105047075571601,
    0.3157570613357401,
    0.4210094151143202,
  )
  @test exp(zero(Quaternion)) == one(Quaternion)
  @test log(one(Quaternion)) == zero(Quaternion)
  @test exp(Quaternion(2, 0, 0, 0)) ≈ Quaternion(exp(2), 0, 0, 0)
  # a negative real quaternion
  @test log(Quaternion(-2, 0, 0, 0)) ≈ Quaternion(log(2), 0, 0, 0)
end

@testset "exponential and logarithm of unit quaternions" begin
  u = UnitQuaternion(1, 2, 3, 4)
  @test log(u) isa Quaternion
  @test real(log(u)) == 0
  @test log(one(UnitQuaternion)) == zero(Quaternion)
  @test UnitQuaternion(exp(log(u))) ≈ u
  @test exp(log(-u)) ≈ Quaternion(-u)
end

@testset "logarithm of small rotations" begin
  axis = SA[1, -2, 3] / sqrt(14)
  for θ in (1e-12, -1e-9, 1e-7, 1e-4, 2.4e-4, 2.5e-4, 0.3), k in (1, 3, 1e-6)
    q = k * Quaternion(cos(θ / 2), sin(θ / 2) * axis)
    l = log(q)
    @test vec3(l) ≈ θ / 2 * axis rtol = 1e-13
    @test real(l) ≈ log(k) atol = 1e-15
    @test vec3(exp(l)) ≈ vec3(q) rtol = 1e-13
    @test exp(l) ≈ q rtol = 1e-13
  end
  # close to the branch cut
  q = Quaternion(-cos(1e-7), sin(1e-7), 0, 0)
  @test vec(log(q)) ≈ [0, π - 1e-7, 0, 0] atol = 1e-15
end

@testset "exponential in high precision" begin
  for x in (big"1e-30", big"1e-20", big"1e-10", big"0.5")
    q = Pure(Quaternion, (x, 0, 0))
    @test vec(exp(q)) ≈ [cos(x), sin(x), 0, 0] rtol = 1e-75
    @test vec(log(exp(q))) ≈ vec(q) atol = 1e-75
    @test vec3(log(exp(q))) ≈ vec3(q) rtol = 1e-75
  end
end

@testset "show quaternions" begin
  q, u = Quaternion(1, 2, 3, 4), UnitQuaternion(1, 0, 0, 0)
  @test string(q) == repr(q) == "Quaternion(1.0, 2.0, 3.0, 4.0)"
  @test repr(u) == "UnitQuaternion(1.0, 0.0, 0.0, 0.0)"
  @test eval(Meta.parse(repr(q))) == q
  @test repr(MIME("text/plain"), q) ==
        "Quaternion{Float64}:  1.0000 <  2.0000,  3.0000,  4.0000 >"
  @test repr(MIME("text/plain"), u) ==
        "UnitQuaternion{Float64}:  1.0000 <<  0.0000,  0.0000,  0.0000 >>"
  @test repr(MIME("text/plain"), Quaternion(1 // 2, 0, 0, 0)) ==
        "Quaternion(1//2, 0//1, 0//1, 0//1)"
end

@testset "unit quaternions from rotation matrices" begin
  for (rot, e) in ((rotx, [1, 0, 0]), (roty, [0, 1, 0]), (rotz, [0, 0, 1]))
    for θ in (-π / 2, 0, 0.3, π / 2, 3, π, -π)
      R = rot(θ)
      # a rotation of -π is the same as one of π
      φ = θ == -π ? π : θ
      u = UnitQuaternion(R)
      @test u isa UnitQuaternion{Float64}
      @test vec(u) ≈ [cos(φ / 2); sin(φ / 2) * e]
      @test rotation(u) ≈ R
      @test UnitQuaternion(Matrix(R)) == UnitQuaternion(SO3(R)) == u
      @test UnitQuaternion(SE3(rt2tr(R, [1, 2, 3]))) == u
      @test UnitQuaternion(rt2tr(R, [1, 2, 3])) == u
    end
  end
  @test UnitQuaternion([0 -1 0; 1 0 0; 0 0 1]) ≈ UnitQuaternion(HALFPI.Rz)
  @test_throws DomainError UnitQuaternion(1.1 * Matrix(I, 3, 3))
  @test_throws DomainError UnitQuaternion(Matrix(Diagonal([1, 1, -1])))
  @test_throws DimensionMismatch UnitQuaternion(zeros(5, 5))
  @test_throws DimensionMismatch UnitQuaternion(zeros(5, 5); check = false)
  # nearly orthogonal matrices still give unit length
  @test norm(UnitQuaternion(rotx(0.3) * (1 + 1e-9))) ≈ 1 atol = 1e-15
  @test norm(UnitQuaternion(rotx(0.3) * 1.1; check = false)) ≈ 1 atol = 1e-15
end

@testset "poses from unit quaternions" begin
  R = rotx(0.3) * rotz(-2)
  u = UnitQuaternion(R)
  @test rotation(u) ≈ rotation(-u) ≈ R
  @test SO3(u) isa SO3{Float64}
  @test SO3(u) ≈ SO3(R)
  @test SE3(u) ≈ SE3(rt2tr(R, [0, 0, 0]))
  @test SE3(u, [1, 2, 3]) ≈ SE3(rt2tr(R, [1, 2, 3]))
  @test UnitQuaternion.([SO3(R), one(SO3)]) == [u, one(UnitQuaternion)]
  v = UnitQuaternion(1, 2, 3, 4)
  @test SO3(u * v) ≈ SO3(u) * SO3(v)
  @test SO3(inv(u)) ≈ inv(SO3(u))
  @test SO3(u / v) ≈ SO3(u) / SO3(v)
end

@testset "unit quaternions about an axis" begin
  for (R, rot) in ((Rx, rotx), (Ry, roty), (Rz, rotz)), θ in (-π / 2, 0, 0.3, π / 2, π, 4.5)
    @test rotation(R(UnitQuaternion, θ)) ≈ rot(θ)
    @test R(UnitQuaternion, rad2deg(θ); unit = :deg) ≈ R(UnitQuaternion, θ)
  end
  for (R, q) in zip((Rx, Ry, Rz), HALFPI)
    @test vec(R(UnitQuaternion, 90; unit = :deg)) ≈ q / sqrt(2)
    @test vec(R(UnitQuaternion, -90; unit = :deg)) ≈ [1, -q[2], -q[3], -q[4]] / sqrt(2)
  end
  @test vec(Rx(UnitQuaternion, 180; unit = :deg)) == [0, 1, 0, 0]
  @test Rx(UnitQuaternion, 1.0f0) isa UnitQuaternion{Float32}
  @test Rx(UnitQuaternion{Float32}, 1.0) isa UnitQuaternion{Float32}
  @test Rx.(UnitQuaternion, [0.1, 0.2]) isa Vector{UnitQuaternion{Float64}}
  @test_throws ArgumentError Rx(UnitQuaternion, 1; unit = :turn)
end

@testset "unit quaternions from rpy, Euler angles and vectors" begin
  # from spatialmath-python
  @test vec(from_rpy(UnitQuaternion, 0.2, 0.3, 0.4)) ≈
        [0.9671841473204752, 0.06720426558332449, 0.165338757994931, 0.18083557991740754]
  @test vec(from_rpy(UnitQuaternion, 0.1, 0.2, 0.3; order = :xyz)) ≈
        [0.981856172866081, 0.1534393020242226, 0.09115754934299071, 0.06407134770607115]
  @test vec(from_rpy(UnitQuaternion, [10, 20, 30]; order = :yxz, unit = :deg)) ≈
        [0.9515485246437887, 0.189307857412, 0.23929833774473033, 0.038134576474850156]
  @test vec(from_euler(UnitQuaternion, 0.1, 0.2, 0.3)) ≈
        [0.975170327201816, 0.009966711079379183, 0.09933466539753062, 0.19767681165408385]
  @test vec(from_oa(UnitQuaternion, [0, 1, 0.2], [0.1, 0, 1])) ≈ [
    0.9987090968915249,
    0.0004955912647578614,
    0.04981123652654819,
    0.009936543217309114,
  ]
  for order in (:zyx, :xyz, :yxz)
    q = from_rpy(UnitQuaternion, 10, 20, 170; unit = :deg, order)
    @test rotation(q) ≈ rpy2r(10, 20, 170; unit = :deg, order)
    @test real(q) >= 0
  end
  @test rotation(from_euler(UnitQuaternion, (10, 20, 30); unit = :deg)) ≈
        eul2r(10, 20, 30; unit = :deg)
  @test from_rpy(UnitQuaternion{Float32}, 1, 2, 3) isa UnitQuaternion{Float32}
  @test_throws ArgumentError from_rpy(UnitQuaternion, 1, 2, 3; order = :abc)
end

@testset "unit quaternions from angle and vector" begin
  v = normalize([1, 2, 3])
  # from spatialmath-python
  @test vec(from_angvec(UnitQuaternion, 0.7, [1, 2, 3])) ≈
        [0.9393727128473789, 0.0916432938695913, 0.1832865877391826, 0.2749298816087739]
  @test vec(from_eulervec(UnitQuaternion, [0.3, -0.2, 0.5])) ≈
        [0.9528748528860296, 0.14763625576652625, -0.09842417051101751, 0.2460604262775438]
  for θ in (0.2, -0.2, 3, 1e-10)
    q = from_angvec(UnitQuaternion, θ, v)
    @test rotation(q) ≈ exp(θ * Matrix(skew(v)))
    @test from_angvec(UnitQuaternion, -θ, -v) ≈ q
    @test from_eulervec(UnitQuaternion, θ * v) ≈ q
    @test vec3(q) ≈ sin(θ / 2) * v rtol = 1e-14
    @test vec3(from_eulervec(UnitQuaternion, θ * v)) ≈ sin(θ / 2) * v rtol = 1e-14
  end
  @test from_angvec(UnitQuaternion, 90, (2, 0, 0); unit = :deg) ≈ UnitQuaternion(HALFPI.Rx)
  @test from_angvec(UnitQuaternion, 0, [1, 2, 3]) == one(UnitQuaternion)
  @test from_angvec(UnitQuaternion, 0, [0, 0, 0]) == one(UnitQuaternion)
  @test from_eulervec(UnitQuaternion, [0, 0, 0]) == one(UnitQuaternion)
  @test_throws DomainError from_angvec(UnitQuaternion, 1, [0, 0, 0])
  @test_throws DimensionMismatch from_eulervec(UnitQuaternion, [1, 2])
end

@testset "rotate points by unit quaternions" begin
  ry = Ry(UnitQuaternion, π / 2)
  @test Rx(UnitQuaternion, π / 2) * [0, 1, 0] ≈ [0, 0, 1]
  @test ry * Matrix(I, 3, 3) ≈ [0 0 1; 0 1 0; -1 0 0]
  q = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4)
  p = [1, 2, 3]
  @test q * p ≈ [1.2571595188850309, 2.012555250117608, 2.892952006048633]
  @test q * p ≈ q * (1, 2, 3) ≈ -q * p ≈ SO3(q) * p
  @test q * SA[1, 2, 3] isa SVector{3,Float64}
  @test q * [p 2p] ≈ [q * p 2 * (q * p)]
  @test Pure(Quaternion, q * p) ≈ q * Pure(Quaternion, p) * inv(q)
  @test [q, q] .* Ref(p) == [q * p, q * p]
  @test_throws DimensionMismatch q * [1, 2]
  @test_throws DimensionMismatch q * [1 2; 3 4]
end

@testset "unit quaternions to rpy and Euler angles" begin
  q = Rx(UnitQuaternion, π / 2) * from_rpy(UnitQuaternion, 0.2, 0.3, 0.4)
  # from spatialmath-python
  @test rpy(q) ≈ [1.646496530781291, -0.38119025263766354, 0.3240118072840386]
  @test euler(q) ≈ [-1.2185756753250339, 1.64105365220508, 1.9529779918821688]
  for order in (:zyx, :xyz, :yxz)
    @test rpy(from_rpy(UnitQuaternion, 0.1, 0.2, 0.3; order); order) ≈ [0.1, 0.2, 0.3]
  end
  @test rpy(from_rpy(UnitQuaternion, 10, 20, 30; unit = :deg); unit = :deg) ≈ [10, 20, 30]
  @test euler(from_euler(UnitQuaternion, 10, 20, 30; unit = :deg); unit = :deg) ≈
        [10, 20, 30]
end

@testset "flipped Euler angles of unit quaternions" begin
  q = from_euler(UnitQuaternion, 0.1, 0.2, 0.3)
  @test euler(q; flip = true)[2] ≈ -0.2
  @test from_euler(UnitQuaternion, euler(q; flip = true)) ≈ q
end

@testset "gimbal lock of unit quaternions" begin
  for s in (-1, 1)
    q = from_rpy(UnitQuaternion, 0.3, s * π / 2, 0.5)
    @test rpy(q)[2] ≈ s * π / 2 atol = 1e-7
    @test from_rpy(UnitQuaternion, rpy(q)) ≈ q
  end
  @test rpy(Ry(UnitQuaternion, 90; unit = :deg))[1] == 0
end

@testset "unit quaternions to angle and vector" begin
  v = normalize(SA[1, 2, 3])
  θ, w = angvec(Rx(UnitQuaternion, π / 2) * from_rpy(UnitQuaternion, 0.2, 0.3, 0.4))
  # from spatialmath-python
  @test θ ≈ 1.7619953578079863
  @test w ≈ [0.9482078762730992, -0.01420569722242282, 0.3173326669917292]
  for θ in (1e-12, 1e-7, 0.2, 3, π - 1e-9)
    q = from_angvec(UnitQuaternion, θ, v)
    for p in (q, -q)
      @test angvec(p)[1] ≈ θ rtol = 1e-14
      @test angvec(p)[2] ≈ v rtol = 1e-14
      @test eulervec(p) ≈ θ * v rtol = 1e-14
    end
    @test angvec(inv(q))[1] ≈ θ rtol = 1e-14
    @test angvec(inv(q))[2] ≈ -v rtol = 1e-14
    @test from_eulervec(UnitQuaternion, eulervec(q)) ≈ q
  end
  # more than half a turn is less than half a turn the other way
  @test eulervec(Rx(UnitQuaternion, 1.5π)) ≈ [-π / 2, 0, 0]
  @test angvec(Rx(UnitQuaternion, 30; unit = :deg); unit = :deg)[1] ≈ 30
  @test angvec(Rx(UnitQuaternion, π))[1] ≈ π
  @test angvec(one(UnitQuaternion)) == (0, [0, 0, 0])
  @test eulervec(one(UnitQuaternion)) == eulervec(-one(UnitQuaternion)) == [0, 0, 0]
end

@testset "distance between unit quaternions" begin
  p, q = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4), Rx(UnitQuaternion, π / 2)
  # from spatialmath-python
  gold = [
    0.2685769388549327,
    0.7503898723818906,
    0.7503898723818906,
    0.7503898723818905,
    1.500779744763781,
  ]
  a, b = Rx(UnitQuaternion, 1.0), Rx(UnitQuaternion, 1.0 + 1e-10)
  for metric in 0:4
    @test angdist(p, q; metric) ≈ gold[metric+1]
    @test angdist(p, q; metric) ≈ angdist(q, p; metric)
    @test angdist(p, p; metric) == 0
    @test angdist(p, -p; metric) == 0
    @test angdist(p, -q; metric) ≈ angdist(p, q; metric)
  end
  @test angdist(p, q) == angdist(p, q; metric = 4)
  @test angdist(p, q) ≈ angvec(p \ q)[1] ≈ angdist(SO3(p), SO3(q))
  @test angdist(a, b; metric = 4) ≈ 1e-10 rtol = 1e-5
  @test angdist(one(q), Rx(UnitQuaternion, π)) ≈ π
  @test_throws ArgumentError angdist(p, q; metric = 5)
end

@testset "interpolate unit quaternions" begin
  q, rx = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4), Rx(UnitQuaternion, π / 2)
  @test interp(q, 0) == one(UnitQuaternion)
  @test interp(q, 1) == q
  @test interp(q, 0.5)^2 ≈ q
  @test interp(q, rx, 0) == q
  @test interp(q, rx, 1) == rx
  # from spatialmath-python
  @test vec(interp(q, rx, 0.3)) ≈
        [0.9426773749640596, 0.28088198840746315, 0.12158097028662287, 0.1329764753003443]
  @test vec(interp(q, 0.3)) ≈
        [0.9970317467770637, 0.02036457932658973, 0.05010179374362612, 0.05479771976277177]
  @test interp.(q, rx, range(0, 1, 11))[[1, 11]] == [q, rx]
  for s in (0.1, 0.6)
    @test angdist(q, interp(q, rx, s)) ≈ s * angdist(q, rx)
    @test interp(-q, rx, s) ≈ interp(q, rx, s)
    @test interp(-q, s) ≈ interp(q, s)
  end
  @test_throws DomainError interp(q, rx, 1.1)
  @test_throws DomainError interp(q, -0.1)
end

@testset "shorter and longer interpolation" begin
  a, b = Rx(UnitQuaternion, 0.9π), Rx(UnitQuaternion, -0.9π)
  @test interp(a, b, 0.5) ≈ Rx(UnitQuaternion, π)
  @test interp(a, b, 0.5; shortest = false) ≈ one(UnitQuaternion)
  # from spatialmath-python
  c = from_rpy(UnitQuaternion, -2.5, 0.3, 0.2)
  @test interp(a, c, 0.3; shortest = false) ≈ UnitQuaternion(
    0.7623823440262859,
    0.588770553339633,
    -0.07040733749974622,
    0.25916250474041386,
  )
  @test interp(a, c, 0.3) ≈ UnitQuaternion(
    0.01962864727521539,
    0.998261319506032,
    0.01457120970249679,
    -0.053635193968391434,
  )
end

@testset "interpolate between equal rotations" begin
  q = Rx(UnitQuaternion, 0.3)
  p, m = Rx(UnitQuaternion, π), Rx(UnitQuaternion, -π)
  for s in (0, 0.4, 1), shortest in (false, true)
    @test interp(q, q, s; shortest) ≈ q
    @test interp(q, Rx(UnitQuaternion, 0.3 + 1e-9), s; shortest) ≈ q
    @test interp(one(q), s; shortest) ≈ one(q)
    @test interp(p, m, s; shortest) ≈ p
  end
end

@testset "rate of change of unit quaternions" begin
  ω = [1, 2, 3]
  @test qdot(one(UnitQuaternion), ω) == qdotb(one(UnitQuaternion), ω)
  @test qdot(one(UnitQuaternion), ω) == Quaternion(0, 0.5, 1, 1.5)
  q = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4)
  # from spatialmath-python
  @test qdot(q, ω) ≈ Quaternion(
    -0.47019426066270453,
    0.4164195165852486,
    0.9775727557367582,
    1.4662413343948537,
  )
  @test qdotb(q, ω) ≈ 0.5 * q * Pure(Quaternion, ω)
  @test qdot(q, ω) ≈ 0.5 * Pure(Quaternion, ω) * q
  h = 1e-6
  dq = from_eulervec(UnitQuaternion, h * ω)
  @test (dq * q - q) / h ≈ qdot(q, ω) atol = 1e-5
  @test (q * dq - q) / h ≈ qdotb(q, ω) atol = 1e-5
end

@testset "increment unit quaternions" for normalize in (false, true)
  q = one(UnitQuaternion)
  @test increment(q, [0, 0, 0]; normalize) == q
  for _ in 1:10
    q = increment(q, [0.1, 0, 0]; normalize)
  end
  @test q ≈ Rx(UnitQuaternion, 1)
  p, ω = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4), [0.02, 0.03, 0.04]
  @test increment(p, ω; normalize) ≈ p * from_eulervec(UnitQuaternion, ω)
end

@testset "random unit quaternions" begin
  rng = Xoshiro(73)
  q = rand(rng, UnitQuaternion)
  @test q isa UnitQuaternion{Float64}
  @test q == rand(Xoshiro(73), UnitQuaternion)
  @test rand(UnitQuaternion) isa UnitQuaternion{Float64}
  @test rand(rng, UnitQuaternion{Float32}) isa UnitQuaternion{Float32}
  @test rand(UnitQuaternion, 2, 3) isa Matrix{UnitQuaternion{Float64}}
  qs = rand(rng, UnitQuaternion, 2000)
  @test qs isa Vector{UnitQuaternion{Float64}}
  @test all(q -> norm(q) ≈ 1 && real(q) >= 0, qs)
  # the mean of uniformly distributed rotation matrices is zero
  @test norm(sum(rotation, qs) / length(qs)) < 0.1
  for _ in 1:100
    @test 0.1 <= angvec(rand(rng, UnitQuaternion; theta_range = (0.1, 0.7)))[1] <= 0.7
  end
  @test 10 <=
        angvec(rand(UnitQuaternion; theta_range = (10, 20), unit = :deg); unit = :deg)[1] <=
        20
end

@testset "quaternion type stability and allocations" begin
  q, u, w = Quaternion(1, 2, 3, 4), UnitQuaternion(1, 2, 3, 4), SA[0.1, 0.2, 0.3]
  ops = (
    () -> Quaternion(1, w),
    () -> UnitQuaternion(q),
    () -> UnitQuaternion(SO3(u)),
    () -> UnitQuaternion(SE3(u, w)),
    () -> UnitQuaternion(rotation(u)),
    () -> q * u,
    () -> u * u,
    () -> u / u,
    () -> u^3,
    () -> inv(q),
    () -> normalize(q),
    () -> exp(q),
    () -> log(u),
    () -> u * w,
    () -> Rx(UnitQuaternion, 0.1),
    () -> from_rpy(UnitQuaternion, 0.1, 0.2, 0.3),
    () -> from_angvec(UnitQuaternion, 0.1, w),
    () -> from_eulervec(UnitQuaternion, w),
    () -> rpy(u),
    () -> euler(u),
    () -> angvec(u),
    () -> eulervec(u),
    () -> interp(u, inv(u), 0.3),
    () -> angdist(u, inv(u)),
    () -> qdot(u, w),
    () -> increment(u, w),
    () -> u ≈ -u,
  )
  alloc(f) = (f(); @allocated f())
  for f in ops
    @test (@inferred f()) isa Any
    @test alloc(f) == 0
  end
end

@testset "unit quaternions from two vectors" begin
  q = from_two_vectors(UnitQuaternion; x = :y, z = [0, 0, 2])
  @test q isa UnitQuaternion{Float64}
  @test q * [1, 0, 0] ≈ [0, 1, 0]
  @test q * [0, 0, 1] ≈ [0, 0, 1]
  @test from_two_vectors(UnitQuaternion, [1, 2, 3], [3, 1, 2]) * [1, 2, 3] ≈ [3, 1, 2]
  @test_throws ArgumentError from_two_vectors(UnitQuaternion; x = :y)
end

@testset "unit quaternions agree with 3D orientations" begin
  p, q = from_rpy(UnitQuaternion, 0.2, 0.3, 0.4), from_rpy(UnitQuaternion, 1, -0.5, 2)
  X, Y = SO3(p), SO3(q)
  @test UnitQuaternion(from_rpy(SO3, 0.2, 0.3, 0.4)) ≈ p
  @test UnitQuaternion(from_angvec(SO3, 2.5, [1, 2, 3])) ≈
        from_angvec(UnitQuaternion, 2.5, [1, 2, 3])
  @test UnitQuaternion(from_eulervec(SE3, [1, 2, 3])) ≈
        from_eulervec(UnitQuaternion, [1, 2, 3])
  @test eulervec(p * q) ≈ eulervec(X * Y)
  @test angvec(p * q)[1] ≈ angvec(X * Y)[1]
  @test angvec(p * q)[2] ≈ angvec(X * Y)[2]
  @test euler(q; flip = true) ≈ euler(Y; flip = true)
  @test UnitQuaternion(interp(X, Y, 0.3)) ≈ interp(p, q, 0.3)
  for metric in 0:4
    @test angdist(p, q; metric) ≈ angdist(X, Y; metric)
  end
  @test UnitQuaternion(rand(Xoshiro(1), SO3)) ≈ rand(Xoshiro(1), UnitQuaternion)
end

@testset "print quaternions on one line" begin
  @test strline(Quaternion(1, 2, 3, 4); fmt = "%g") == "1 < 2, 3, 4 >"
  @test strline(one(UnitQuaternion); fmt = "%g") == "1 << 0, 0, 0 >>"
  @test sprint(printline, one(UnitQuaternion)) ==
        " 1.0000 <<  0.0000,  0.0000,  0.0000 >>\n"
end
