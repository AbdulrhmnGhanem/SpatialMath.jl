using SpatialMath
using LinearAlgebra
using StaticArrays

include("allocations.jl")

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

@testset "linear operations on $V" for V in SPATIAL_VECTORS
  r1, r2 = SVector(1:6...), SVector(7:12...)
  x, y = V(r1), V(r2)
  @test vec(x + y) == r1 + r2
  @test vec(x - y) == r1 - r2
  @test vec(-x) == -r1
  @test 2x == x * 2 == x + x == x / 0.5
  @test sum([x, y]) == x + y
  @test zero(V) + x == x == x + zero(x)
  @test zero(V{Float32}) isa V{Float32}
  @test x == V(r1) != y
  @test hash(x) == hash(V(r1))
  @test x ≈ V(r1 .+ 1e-12) && !(x ≈ y)
  @test isapprox(x, V(r1 .+ 0.01); atol = 0.1)
  @test [x, y] .+ x == [x + x, y + x]
  for W in SPATIAL_VECTORS
    W === V && continue
    @test_throws MethodError x + W(r2)
    @test_throws MethodError x - W(r2)
    @test x != W(r1)
  end
  @test allocs((x, y) -> 2x + y, x, y) == 0
end

@testset "show $V" for V in SPATIAL_VECTORS
  x = V(1:6)
  @test repr(x) == "$V([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])"
  @test eval(Meta.parse(repr(x))) == x
  @test repr(MIME("text/plain"), x) ==
        "$V{Float64}:\n linear:  1.0  2.0  3.0\n angular: 4.0  5.0  6.0"
end

const V1 = SpatialVelocity(1:6)
const S2 = SA[6.0, -5, 4, 3, -2, 1]

@testset "cross products" begin
  # Golden values from spatialmath-python.
  @test V1 × SpatialVelocity(S2) === SpatialAcceleration([58, 28, -58, 17, 14, -23])
  @test V1 × SpatialForce(S2) === SpatialForce([50, 20, -50, 40, 28, -40])
  @test V1 × SpatialMomentum(S2) === SpatialForce([50, 20, -50, 40, 28, -40])
  @test V1 × SpatialAcceleration(S2) === SpatialAcceleration([58, 28, -58, 17, 14, -23])
  @test V1 × V1 == zero(SpatialAcceleration)
  @test_throws MethodError SpatialForce(S2) × V1
  @test_throws MethodError SpatialAcceleration(S2) × V1

  # Both products together keep the scalar product constant: d(f·m) = 0.
  m, f = SpatialVelocity([3, 1, -4, 1, 5, 9]), SpatialForce(S2)
  @test dot(V1 × f, m) + dot(f, V1 × m) == 0
end

@testset "scalar product" begin
  @test dot(SpatialForce(S2), V1) == dot(V1, SpatialForce(S2)) == 16
  @test dot(SpatialMomentum(S2), V1) == 16
  @test_throws MethodError dot(V1, V1)
  @test_throws MethodError dot(SpatialForce(S2), SpatialForce(S2))
end

# SE3(1, 2, 3) * Rx(0.3) * Ry(-0.5)
const T1 = let (s, c) = sincos(0.3), (sb, cb) = sincos(-0.5)
  R = [1 0 0; 0 c -s; 0 s c] * [cb 0 sb; 0 1 0; -sb 0 cb]
  SE3([R [1, 2, 3]; 0 0 0 1])
end

@testset "transform spatial vectors" begin
  # Golden values from spatialmath-python.
  motion = [8.157542137620457, -5.447677786604785, 4.950561451406529]
  append!(motion, [0.633777015936273, 2.653902428326493, 8.339971738261086])
  force = [3.3477932169254245, -6.664135571319181, 4.624021806153868]
  append!(force, [31.393772473332195, 2.8243016835778483, -11.73833764235663])
  @test T1 * V1 ≈ SpatialVelocity(motion)
  @test T1 * SpatialAcceleration(1:6) ≈ SpatialAcceleration(motion)
  @test T1 * SpatialForce(S2) ≈ SpatialForce(force)
  @test T1 * SpatialMomentum(S2) ≈ SpatialMomentum(force)

  # A force along z through the origin of a frame at x = 1 has the moment x × z = -y.
  shift = SE3([1 0 0 1; 0 1 0 0; 0 0 1 0; 0 0 0 1])
  @test shift * SpatialForce([0, 0, 1, 0, 0, 0]) == SpatialForce([0, 0, 1, 0, -1, 0])
  # Turning about the y axis at x = 1 moves the body point at the origin along +z.
  @test shift * SpatialVelocity([0, 0, 0, 0, 1, 0]) == SpatialVelocity([0, 0, 1, 0, 1, 0])

  for V in SPATIAL_VECTORS
    x = V(S2)
    @test inv(T1) * (T1 * x) ≈ x
    @test T1 * (T1 * x) ≈ (T1 * T1) * x
    @test one(SE3) * x == x
    @test (@inferred T1 * x) isa V{Float64}
    @test allocs(*, T1, x) == 0
  end
end

@testset "transforms preserve products" begin
  f, m = SpatialForce(S2), SpatialVelocity([3, 1, -4, 1, 5, 9])
  @test dot(T1 * f, T1 * V1) ≈ dot(f, V1)
  @test T1 * (V1 × m) ≈ (T1 * V1) × (T1 * m)
  @test T1 * (V1 × f) ≈ (T1 * V1) × (T1 * f)
end

const J1 = [4 1 0; 1 5 -1; 0 -1 6]
const I1 = SpatialInertia(2, [1, 2, 3], J1)

@testset "construct SpatialInertia" begin
  # Golden value from spatialmath-python.
  @test matrix(SpatialInertia(2, [1, 2, 3], Diagonal([4, 5, 6]))) == [
    2 0 0 0 6 -4
    0 2 0 -6 0 2
    0 0 2 4 -2 0
    0 -6 4 30 -4 -6
    6 0 -2 -4 25 -12
    -4 2 0 -6 -12 16
  ]
  @test I1 isa SpatialInertia{Float64}
  @test issymmetric(matrix(I1))
  @test SpatialInertia(2, (1, 2, 3)) == SpatialInertia(2, [1, 2, 3], zeros(3, 3))
  @test matrix(SpatialInertia(Matrix(1I, 6, 6))) == I
  @test matrix(zero(SpatialInertia)) == zeros(6, 6)
  @test zero(SpatialInertia{Float32}) isa SpatialInertia{Float32}
  @test SpatialInertia(1.0f0, SA[1.0f0, 2, 3]) isa SpatialInertia{Float32}
  @test eltype(SpatialInertia(big(1), [1, 2, 3])) == BigFloat
  @test SpatialInertia(matrix(I1)) == I1 != zero(I1)
  @test hash(SpatialInertia(matrix(I1))) == hash(I1)
  @test eval(Meta.parse(repr(I1))) == I1
  @test startswith(repr(MIME("text/plain"), I1), "SpatialInertia{Float64}:\n")
  @test_throws DimensionMismatch SpatialInertia(zeros(3, 3))
  @test_throws DimensionMismatch SpatialInertia(1, [1, 2])
  @test_throws DomainError SpatialInertia(1, [1, 2, 3], [1 2 0; 0 1 0; 0 0 1])
  @test_throws DomainError SpatialInertia([zeros(5, 5) ones(5); zeros(1, 6)])
end

@testset "inertia products" begin
  # Golden values from spatialmath-python.
  J = SpatialInertia(2, [1, 2, 3], Diagonal([4, 5, 6]))
  @test J * V1 == SpatialMomentum([8, -8, 12, 64, 37, 12])
  @test J * SpatialAcceleration(S2) == SpatialForce([-4, -26, 24, 138, -46, -12])
  @test_throws MethodError J * SpatialForce(S2)
  @test_throws MethodError J * J
  @test allocs(*, J, V1) == 0

  m1, m2, r = 1.1, 2.2, (1, 2, 3)
  @test SpatialInertia(m1, r) + SpatialInertia(m2, r) ≈ SpatialInertia(m1 + m2, r)
  # Two point masses at x = ±1 have no net first moment, and inertia 2 about y and z.
  @test SpatialInertia(1, [1, 0, 0]) + SpatialInertia(1, [-1, 0, 0]) ==
        SpatialInertia(2, [0, 0, 0], Diagonal([0, 2, 2]))
  @test_throws MethodError J + V1
end

@testset "momentum and energy of an off-centre body" begin
  m, c = 2, SA[1, 2, 3]
  vc = linear(V1) + angular(V1) × c # velocity of the centre of mass
  h = I1 * V1
  @test linear(h) ≈ m * vc
  @test angular(h) ≈ J1 * angular(V1) + c × (m * vc)
  @test dot(h, V1) / 2 ≈ m * dot(vc, vc) / 2 + dot(angular(V1), J1 * angular(V1)) / 2
end

@testset "Newton-Euler for an off-centre body" begin
  m, c, w, α = 2, SA[1, 2, 3], angular(V1), SA[3.0, -2, 1]
  A = SpatialAcceleration([6, -5, 4], α)
  F = I1 * A + V1 × (I1 * V1)
  # ċ = v + ω × c, so c̈ = a + α × c + ω × ċ
  acc = linear(A) + α × c + w × (linear(V1) + w × c)
  @test linear(F) ≈ m * acc
  @test angular(F) ≈ J1 * α + w × (J1 * w) + c × (m * acc)

  # Steady rotation about z with the mass at x = 2: only the centripetal force -m ω² r.
  J, V = SpatialInertia(3, [2, 0, 0], I(3)), SpatialVelocity([0, 0, 0], [0, 0, 5])
  @test V × (J * V) == SpatialForce([-3 * 5^2 * 2, 0, 0], [0, 0, 0])
end

@testset "transform inertia" begin
  J = @inferred T1 * I1
  @test J ≈ SpatialInertia(2, T1 * [1, 2, 3], conjugation(T1, J1))
  @test inv(T1) * J ≈ I1
  @test T1 * (T1 * I1) ≈ (T1 * T1) * I1
  @test allocs(*, T1, I1) == 0

  A = SpatialAcceleration(S2)
  @test J * (T1 * V1) ≈ T1 * (I1 * V1)
  @test J * (T1 * A) ≈ T1 * (I1 * A)
  # Kinetic energy does not depend on the frame.
  @test dot(J * (T1 * V1), T1 * V1) ≈ dot(I1 * V1, V1)
end

@testset "force is the rate of change of momentum" begin
  # Move the body along a path with velocity V1 + A*t at small t, and differentiate the
  # momentum of the transformed inertia numerically.
  A = SpatialAcceleration(S2)
  function momentum(h)
    x = vec(V1) * h + vec(A) * h^2 / 2
    X = [SpatialMath.skew(x[4:6]) x[1:3]; 0 0 0 0]
    T = SE3(exp(Matrix(X)))
    return (T * I1) * SpatialVelocity(vec(V1) + h * vec(A))
  end
  h = 1e-5
  rate = (vec(momentum(h)) - vec(momentum(-h))) / 2h
  @test rate ≈ vec(I1 * A + V1 × (I1 * V1)) rtol = 1e-7
end

@testset "element types of spatial algebra" for T in (Float32, BigFloat)
  X, V, J = SE3{T}(T1), SpatialVelocity{T}(V1), SpatialInertia{T}(I1)
  F = @inferred J * SpatialAcceleration{T}(SpatialAcceleration(S2)) + V × (J * V)
  @test F isa SpatialForce{T}
  @test X * V isa SpatialVelocity{T}
  @test X * J isa SpatialInertia{T}
  @test dot(X * F, X * V) isa T
end

@testset "transform by a twist" begin
  S = Twist3([1, 2, 3, 0.4, -0.5, 0.6])
  T = exp(S)
  for V in SPATIAL_VECTORS
    @test (@inferred S * V(S2)) isa V{Float64}
    @test S * V(S2) == T * V(S2)
  end
  @test S * I1 == T * I1
  @test vec(S * V1) ≈ Ad(S) * vec(V1)
  @test vec(S * SpatialForce(S2)) ≈ inv(Ad(S))' * S2
end
