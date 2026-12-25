# Properties that all types of the object layer should share, and that the different ways
# to represent the same motion agree with each other.
using SpatialMath
using LinearAlgebra
using Printf
using Random
using StaticArrays
using Statistics

@testset "print formats in 2D and 3D" begin
  X = SE2(1.23456, 2, 0.3)
  @test strline(X; fmt = "%.4f") == "t = 1.2346, 2.0000; 17.1887°"
  @test strline(SO2(X); fmt = "%.1f", unit = :rad) == "0.3 rad"
  @test sprint(io -> printline(io, X; fmt = "%.1f")) == "t = 1.2, 2.0; 17.2°\n"
  @test startswith(strline(SE3(X); fmt = "%.4f"), "t = 1.2346, 2.0000, 0.0000; ")
  @test startswith(strline(SE3(X)), "t = 1.23, 2, 0; ") &&
        startswith(strline(X), "t = 1.23, 2; ")
end

@testset "isvalid_pose checks the size" begin
  E(n) = Matrix(1.0I, n, n)
  for (P, n) in ((SO2, 2), (SE2, 3), (SO3, 3), (SE3, 4)), m = 1:5
    @test isvalid_pose(P, E(m)) == (m == n)
  end
  @test !isvalid_pose(SE3, ones(4, 3))
end

# One object of every type, with its elements in the form that its constructor takes.
const _RNG = MersenneTwister(42)
const _X3 = rand(_RNG, SE3)
const OBJECTS = Pair{Any,Any}[
  SO2=>matrix(rand(_RNG, SO2)),
  SE2=>matrix(rand(_RNG, SE2)),
  SO3=>matrix(rand(_RNG, SO3)),
  SE3=>matrix(_X3),
  Quaternion=>randn(_RNG, 4),
  UnitQuaternion=>vec(rand(_RNG, UnitQuaternion)),
  Twist2=>randn(_RNG, 3),
  Twist3=>randn(_RNG, 6),
  Line3=>vec(from_points(Line3, randn(_RNG, 3), randn(_RNG, 3))),
  Plane3=>randn(_RNG, 4),
  SpatialVelocity=>randn(_RNG, 6),
  SpatialAcceleration=>randn(_RNG, 6),
  SpatialForce=>randn(_RNG, 6),
  SpatialMomentum=>randn(_RNG, 6),
  SpatialInertia=>matrix(SpatialInertia(2.0, randn(_RNG, 3), Diagonal([1.0, 2, 3]))),
  DualQuaternion=>randn(_RNG, 8),
  UnitDualQuaternion=>vec(UnitDualQuaternion(_X3)),
]

@testset "equality and hash of $P" for (P, x) in OBJECTS
  X, Y = P(x), P{Float32}(P(x))
  @test X == P(x) && isequal(X, P(x)) && hash(X) == hash(P(x))
  @test P{Float64}(Y) == Y && isequal(P{Float64}(Y), Y) && hash(P{Float64}(Y)) == hash(Y)
  @test isapprox(X, Y; rtol = 1e-5) && isapprox(X, Y; atol = 1e-4, rtol = 0)
  @test !isapprox(X, Y; atol = 0, rtol = 1e-14)
end

@testset "isequal is that of the elements for $P" for (P, a) in (
  SO2 => [1.0 0; 0 1],
  SE2 => [1.0 0 0; 0 1 0; 0 0 1],
  SO3 => [1.0 0 0; 0 1 0; 0 0 1],
  SE3 => Matrix(1.0I, 4, 4),
  Quaternion => [1.0, 0, 0, 0],
  UnitQuaternion => [1.0, 0, 0, 0],
  Twist2 => [1.0, 0, 0],
  Twist3 => [1.0, 0, 0, 0, 0, 0],
  Line3 => [0.0, 0, 0, 1, 0, 0],
  Plane3 => [1.0, 0, 0, 0],
  SpatialVelocity => [1.0, 0, 0, 0, 0, 0],
  SpatialForce => [1.0, 0, 0, 0, 0, 0],
  SpatialInertia => Matrix(1.0I, 6, 6),
  DualQuaternion => [1.0, 0, 0, 0, 0, 0, 0, 0],
  UnitDualQuaternion => [1.0, 0, 0, 0, 0, 0, 0, 0],
)
  X, Y = P(a), P(map(x -> iszero(x) ? -0.0 : x, a))
  @test X == Y && !isequal(X, Y)
  @test length(unique([X, Y, X])) == 2 # so equal hashes for `isequal` objects
end

@testset "isequal with NaN" begin
  for X in (
    SE3([NaN 0 0 0; 0 1 0 0; 0 0 1 0; 0 0 0 1]; check = false),
    SO2([NaN 0; 0 1]; check = false),
    Twist2([NaN, 0, 0]),
    SpatialForce(fill(NaN, 6)),
    DualQuaternion(fill(NaN, 8)),
    Quaternion(fill(NaN, 4)),
  )
    @test X != X && isequal(X, X) && X in Set([X])
  end
end

@testset "$P with an element type" for (P, x) in OBJECTS
  F = P{Float32}
  @test (@inferred F(P(x))) isa F
  @test F(x) isa F && F(x) == F(P(x))
  @test eltype(P(x)) === eltype(P{Float64}) === Float64 && eltype(F) === Float32
  @test convert(F, P(x)) isa F && P(P(x)) === P(x) && convert(P, P(x)) === P(x)
  @test [P(x), F(x)] isa Vector{P{Float64}}
  @test P{BigFloat}(P(x)) == P(x)
  @test_throws Union{MethodError,DimensionMismatch} F("x")
end

@testset "other constructors with an element type" begin
  R, t, q = SO3(_X3), translation(_X3), UnitQuaternion(_X3)
  F = SE3{Float32}
  for args in (
    (1, 2, 3),
    ([1, 2, 3],),
    ((1, 2, 3),),
    (R, t),
    (matrix(R), t),
    (R,),
    (q,),
    (q, t),
    (UnitDualQuaternion(_X3),),
    (Twist3(_X3),),
    (SE2(1, 2, 3),),
  )
    @test F(args...) isa F && F(args...) == F(SE3(args...))
  end
  @test F(R; t) == F(_X3) && F(SE2(1, 2, 3); z = 4) == F(SE3(SE2(1, 2, 3); z = 4))
  @test SE2{Float32}(Twist2(1:3)) isa SE2{Float32}
  @test SO3{Float32}(q) isa SO3{Float32} && SO3{Float32}(_X3) isa SO3{Float32}
  @test UnitDualQuaternion{Float32}(_X3) isa UnitDualQuaternion{Float32}
  @test UnitQuaternion{Float32}(2 * matrix(R); check = false) isa UnitQuaternion{Float32}
  @test Line3{Float32}([0, 0, 1], [1, 0, 0]) isa Line3{Float32}
  @test Plane3{Float32}(1, 2, 3, 4) isa Plane3{Float32}
  @test SpatialForce{Float32}(1:3, 4:6) isa SpatialForce{Float32}
  @test SpatialInertia{Float32}(1, 1:3) isa SpatialInertia{Float32}
end

@testset "lines and planes with an element type" begin
  p, q, r = [1.0, 2, 3], [0.0, 1, 1], [2.0, 0, 5]
  L, F = Line3{Float32}, Plane3{Float32}
  L1, L2 = from_points(Line3, p, q), from_points(Line3, p, r)
  @test from_points(L, p, q) == L(L1) && from_points(L, p, q) isa L
  @test from_point_direction(L, p, q) isa L
  @test from_points(F, p, q, r) == F(from_points(Plane3, p, q, r))
  @test from_point_normal(F, p, q) isa F
  @test from_line_point(F, L1, r) isa F
  @test from_lines(F, L1, L2) isa F
  @test from_planes(L, Plane3(1, 0, 0, 1), Plane3(0, 1, 0, 2)) isa L
end

@testset "copy, broadcasting and show of $P" for (P, x) in OBJECTS
  X, Y = P(x), P{Float32}(x)
  @test copy(X) === X
  @test identity.(X) === X && ([X, Y] .== X) == [true, X == Y]
  @test eval(Meta.parse(repr(X))) ≈ X
  @test eval(Meta.parse(repr(Y))) isa P{Float32}
end

@testset "powers of $(nameof(typeof(X)))" for X in (
  SO2(0.3),
  SE2(1, 2, 0.3),
  SO3(_X3),
  _X3,
  Quaternion(1, 2, 3, 4),
  UnitQuaternion(_X3),
  Twist2([1, 2, 0.3]),
  Twist3(_X3),
  DualQuaternion(1:8),
  UnitDualQuaternion(_X3),
)
  @test X^1 ≈ X && X^0 == one(X) == one(typeof(X)) && X^-1 ≈ inv(X)
  @test X^3 ≈ X * X * X && X^-2 ≈ inv(X * X)
  n = 3
  @test X^n * X^-n ≈ one(X) atol = 1e-10
end

# `interp` takes the shorter way, which can end at the negative of a unit dual quaternion.
_samepose(X, Y) = X ≈ Y
_samepose(X::UnitDualQuaternion, Y::UnitDualQuaternion) = SE3(X) ≈ SE3(Y)

@testset "interp of $(nameof(typeof(X)))" for (X, Y) in (
  (SO2(0.3), SO2(2)),
  (SE2(1, 2, 0.3), SE2(0, 1, 2)),
  (SO3(_X3), one(SO3)),
  (_X3, SE3(1, 2, 3)),
  (UnitQuaternion(_X3), one(UnitQuaternion)),
  (UnitDualQuaternion(_X3), one(UnitDualQuaternion)),
  (-UnitDualQuaternion(Rx(SE3, 0.3)), one(UnitDualQuaternion)),
)
  @test _samepose(interp(X, Y, 0), X) && _samepose(interp(X, Y, 1), Y)
  for shortest in (true, false)
    @test interp(X, 0.4; shortest) ≈ interp(one(X), X, 0.4; shortest)
  end
  @test_throws DomainError interp(X, Y, 1.1)
  @test_throws DomainError interp(X, -0.1)
  @test_throws DomainError interp(X, NaN)
end

@testset "Ad and ad of $(nameof(typeof(X)))" for X in
                                                 (rand(_RNG, SE2), rand(_RNG, SO3), _X3)
  @test exp(Matrix(ad(X))) ≈ Ad(X)
end

@testset "strline of $(nameof(typeof(X)))" for X in (
  SO2(0.3),
  SE2(1, 2, 0.3),
  SO3(_X3),
  _X3,
  Quaternion(1, 2, 3, 4),
  UnitQuaternion(_X3),
  Twist2([1, 2, 0.3]),
  Twist3(_X3),
)
  @test startswith(strline(X; label = "A"), "A: ")
  @test occursin(r"\.\d{6}\b", strline(X; fmt = "%.6f"))
  @test sprint(io -> printline(io, X; fmt = "%.6f")) == strline(X; fmt = "%.6f") * "\n"
end

@testset "mean of unit quaternions" begin
  q = UnitQuaternion(_X3)
  @test (@inferred mean([q, -q])) ≈ q
  qs = [Rx(UnitQuaternion, 0.1) * q, -(Rx(UnitQuaternion, -0.1) * q), q]
  @test mean(qs) ≈ q && SO3(mean(qs)) ≈ mean(SO3.(qs))
end

@testset "routes agree in 3D" begin
  rng = MersenneTwister(1)
  hat, unhat = SpatialMath.TransformsND.skewa, SpatialMath.TransformsND.vexa
  for scale in (1, 1000), _ = 1:20
    X, Y = Trans(SE3, scale * randn(rng, 3)) * rand(rng, SE3), rand(rng, SE3)
    q, d, S = UnitQuaternion(X), UnitDualQuaternion(X), Twist3(X)
    R, t = rotation(X), translation(X)
    A, U = Ad(X), Twist3(randn(rng, 6))

    # conversions
    @test SE3(q, t) ≈ SE3(d) ≈ SE3(S) ≈ exp(SE3, log(X)) ≈ X
    @test exp(Matrix(log(X))) ≈ matrix(X) && log(X) ≈ matrix(S)
    @test from_eulervec(SO3, eulervec(X)) ≈ SO3(X) && eulervec(q) ≈ eulervec(X)
    @test UnitQuaternion(exp(log(q))) ≈ q
    for order in (:zyx, :xyz, :yxz)
      @test rpy(X; order) ≈ rpy(q; order)
      @test from_rpy(SO3, rpy(X; order); order) ≈ SO3(X)
    end
    @test from_euler(SO3, euler(q)) ≈ SO3(X)

    # composition, points
    p = randn(rng, 3)
    @test X * p ≈ d * p ≈ q * p + t
    @test SE3(d * UnitDualQuaternion(Y)) ≈
          S * Y ≈
          X * Twist3(Y) ≈
          exp(S * Twist3(Y)) ≈
          X * Y
    @test SE3(inv(d)) ≈ exp(inv(S)) ≈ inv(X) && rotation(inv(q)) ≈ R'
    @test (X * Y) * X ≈ X * (Y * X)
    @test SE3(d^-3) ≈ exp(S * -3) ≈ exp(S^-3) ≈ X^-3

    # adjoint
    @test hat(A * vec(U)) ≈ matrix(X) * hat(vec(U)) * matrix(inv(X))
    @test exp(Twist3(A * vec(U))) ≈ X * exp(U) * inv(X)
    @test Ad(S) ≈ exp(Matrix(ad(S))) ≈ A && ad(S) ≈ ad(X) && Ad(X * Y) ≈ A * Ad(Y)
    @test hat(ad(S) * vec(U)) ≈ matrix(S) * matrix(U) - matrix(U) * matrix(S)

    # interpolation and distance
    for s in (0, 0.3, 1)
      Z = interp(X, Y, s)
      @test rotation(interp(q, UnitQuaternion(Y), s)) ≈ rotation(Z)
      @test rotation(interp(d, UnitDualQuaternion(Y), s)) ≈ rotation(Z)
    end
    @test angdist(X, Y) ≈ angdist(q, UnitQuaternion(Y); metric = 4) ≈ angvec(X \ Y)[1]
  end
end

@testset "lines, planes and spatial vectors move along" begin
  rng = MersenneTwister(2)
  for _ = 1:20
    X, Y, U = rand(rng, SE3), rand(rng, SE3), Twist3(randn(rng, 6))
    p, r = randn(rng, 3), randn(rng, 3)
    L, π1 = from_points(Line3, p, r), from_point_normal(Plane3, p, r)
    @test X * L ≈ from_points(Line3, X * p, X * r)
    @test X * π1 ≈ from_point_normal(Plane3, X * p, rotation(X) * r)
    @test vec(X * π1) ≈ inv(matrix(X))' * vec(π1)
    @test (X * Y) * L ≈ X * (Y * L) && (X * Y) * π1 ≈ X * (Y * π1)
    @test SO3(X) * L ≈ SE3(SO3(X)) * L && SO3(X) * π1 ≈ SE3(SO3(X)) * π1
    # the axis of a twist moves with the adjoint of the twist
    @test X * line(U) ≈ line(Twist3(Ad(X) * vec(U)))

    V, B = SpatialVelocity(randn(rng, 6)), SpatialAcceleration(randn(rng, 6))
    F, J = SpatialForce(randn(rng, 6)), SpatialInertia(2, p, Diagonal(1:3))
    @test vec(X * V) ≈ Ad(X) * vec(V) && vec(X * F) ≈ inv(Ad(X))' * vec(F)
    for Z in (V, B, F, J)
      @test Twist3(X) * Z ≈ X * Z && (X * Y) * Z ≈ X * (Y * Z)
    end
    @test dot(X * F, X * V) ≈ dot(F, V)
    @test X * (J * V) ≈ (X * J) * (X * V) && X * cross(V, B) ≈ cross(X * V, X * B)
    @test vec(cross(V, B)) ≈ ad(Twist3(vec(V))) * vec(B)
  end
end

@testset "routes agree in 2D, and with 3D" begin
  rng = MersenneTwister(3)
  hat = SpatialMath.TransformsND.skewa
  for _ = 1:20
    X, Y = rand(rng, SE2), rand(rng, SE2)
    S, u = Twist2(X), randn(rng, 3)
    @test exp(S) ≈ exp(SE2, log(X)) ≈ X && exp(Matrix(log(X))) ≈ matrix(X)
    @test hat(Ad(X) * u) ≈ matrix(X) * hat(u) * matrix(inv(X)) && Ad(S) ≈ Ad(X)
    @test exp(S * Twist2(Y)) ≈ S * Y ≈ X * Twist2(Y) ≈ X * Y
    @test X * pole(S) ≈ pole(S)
    @test SE3(X) * SE3(Y) ≈ SE3(X * Y) &&
          SE3(interp(X, Y, 0.3)) ≈ interp(SE3(X), SE3(Y), 0.3)
    @test angdist(X, Y) ≈ angdist(SE3(X), SE3(Y))
  end
end

@testset "mixed element types" begin
  X, Y = _X3, one(SE3{Float32})
  @test X * Y isa SE3{Float64} && X * one(SE3{BigFloat}) isa SE3{BigFloat}
  @test interp(X, Y, 0.5) isa SE3{Float64} && interp(Y, Y, 0.5f0) isa SE3{Float32}
  @test UnitQuaternion(X) * one(UnitQuaternion{Float32}) isa UnitQuaternion{Float64}
  @test Twist3(X) * zero(Twist3{Float32}) isa Twist3{Float64}
  @test Trans(SE3, 1, 2, 3) * Line3(0:5; check = false) isa Line3{Float64}
  @test Y * SpatialForce(1:6) isa SpatialForce{Float64}
end

@testset "names and methods" begin
  # Loaded together, modules must not export different things by the same name.
  S = SpatialMath
  submodules = [
    getfield(S, n) for n in names(S; all = true) if isdefined(S, n) &&
      getfield(S, n) isa Module &&
      getfield(S, n) !== S &&
      parentmodule(getfield(S, n)) === S
  ]
  @test length(submodules) ≥ 8
  ours = [S; submodules]
  others = [Base, LinearAlgebra, Statistics, StaticArrays, Random]
  exporters = Dict{Symbol,Vector{Module}}()
  for m in [ours; others], n in names(m)
    isdefined(m, n) && push!(get!(exporters, n, []), m)
  end
  clashes = [
    n => ms for (n, ms) in exporters if
    !isdisjoint(ms, ours) && any(m -> getfield(m, n) !== getfield(ms[1], n), ms)
  ]
  @test isempty(clashes)

  # Not all of these other packages are free of ambiguities: only consider our methods.
  isours(m) = m.module in ours
  found = detect_ambiguities(ours..., others...)
  @test isempty(filter(p -> any(isours, p), found))
end
