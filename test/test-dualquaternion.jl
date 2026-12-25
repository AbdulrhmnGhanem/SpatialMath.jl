using SpatialMath
using LinearAlgebra
using StaticArrays
using Random: Xoshiro

include("allocations.jl")

quat(::Type{Q}, s, x, y, z) where {Q} = Q{Float64}(s, SA[x, y, z], SpatialMath.unchecked)

# Rotation by θ around the unit vector along `axis`, then a translation.
function pose(θ, axis, t)
  a = normalize(SVector{3,Float64}(axis))
  K = SA[0 -a[3] a[2]; a[3] 0 -a[1]; -a[2] a[1] 0]
  R = I + sin(θ) * K + (1 - cos(θ)) * K * K
  return SE3(vcat(hcat(R, SVector{3}(t)), SA[0 0 0 1.0]))
end
randpose(rng) = pose(2π * rand(rng) - π, randn(rng, 3), 5 * randn(rng, 3))

# the pose used for the values computed with spatialmath-python: Rx(0.3) * Rz(-1.1)
const TREF =
  pose(0, [1, 0, 0], [1, 2, 3]) *
  pose(0.3, [1, 0, 0], zeros(3)) *
  pose(-1.1, [0, 0, 1], zeros(3))
const DQ1 = DualQuaternion(1.0:8.0)
const DQ2 = DualQuaternion([4, 3, 2, 1, 5, 6, 7, 8])

@testset "construct dual quaternions" begin
  r, d = quat(Quaternion, 1, 2, 3, 4), quat(Quaternion, 5, 6, 7, 8)
  dq = DualQuaternion(r, d)
  @test vec(dq) === SVector{8}(1.0:8.0)
  @test (dq.real, dq.dual) === (r, d)
  @test vec(DQ1) == vec(DualQuaternion((1, 2, 3, 4, 5, 6, 7, 8))) == 1:8
  @test vec(DualQuaternion([1, 2, 3])) == [1, 0, 0, 0, 0, 1, 2, 3]
  @test DualQuaternion(1:8) isa DualQuaternion{Float64}
  @test_throws DimensionMismatch DualQuaternion(1:7)
end

@testset "construct unit dual quaternions" begin
  u, d = quat(UnitQuaternion, 1, 0, 0, 0), quat(Quaternion, 0, 1, 2, 3)
  dq = UnitDualQuaternion(u, d)
  @test (dq.real, dq.dual) === (u, d)
  @test vec(UnitDualQuaternion([1, 0, 0, 0, 0, 1, 2, 3])) == vec(dq)
  @test vec(UnitDualQuaternion(DualQuaternion([1, 2, 3]))) == vec(dq)
  @test_throws DomainError UnitDualQuaternion(DQ1)
  @test_throws DomainError UnitDualQuaternion([1, 0, 0, 0, 1, 0, 0, 0])
  @test vec(UnitDualQuaternion(1:8; check = false)) == 1:8
  @test_throws DimensionMismatch UnitDualQuaternion(1:3)
end

@testset "element types and identity" begin
  U = one(UnitDualQuaternion)
  @test U isa UnitDualQuaternion{Float64}
  @test vec(U) == vec(one(DQ1)) == [1, 0, 0, 0, 0, 0, 0, 0]
  @test DualQuaternion{Float32}(DQ1) isa DualQuaternion{Float32}
  @test [one(DualQuaternion{Float32}), DQ1] isa Vector{DualQuaternion{Float64}}
  @test [one(UnitDualQuaternion{Float32}), U] isa Vector{UnitDualQuaternion{Float64}}
  @test [U, DQ1] isa Vector{DualQuaternion{Float64}}
end

@testset "compare" begin
  @test DQ1 == DualQuaternion(1:8) != DQ2
  @test DQ1 ≈ DualQuaternion((1:8) .+ 1e-12) != DQ1
  @test !(DQ1 ≈ DQ2)
  @test isapprox(DQ1, DualQuaternion((1:8) .+ 0.1); atol = 1)
  @test one(UnitDualQuaternion) == one(DualQuaternion)
  @test hash(one(UnitDualQuaternion)) == hash(one(DualQuaternion))
  negzero = DualQuaternion([1, -0.0, -0.0, 0, 0, 0, 0, 0])
  @test negzero == one(DualQuaternion) && hash(negzero) == hash(one(DualQuaternion))
  @test length(Set([DQ1, DualQuaternion(1:8), DQ2])) == 2
end

@testset "show" begin
  U = one(UnitDualQuaternion)
  @test eval(Meta.parse(repr(DQ1))) === DQ1
  @test eval(Meta.parse(repr(U))) === U
  @test repr(MIME("text/plain"), DQ1) ==
        "DualQuaternion{Float64}:\n" *
        " 1.0000 <  2.0000,  3.0000,  4.0000 > + ε  5.0000 <  6.0000,  7.0000,  8.0000 >"
end

@testset "linear operations" begin
  U = one(UnitDualQuaternion)
  @test vec(DQ1 + DQ1) == vec(2 * DQ1) == vec(DQ1 * 2) == 2 * (1:8)
  @test vec(DQ1 - DQ1) == zeros(8)
  @test vec(DQ1 / 2) == (1:8) / 2
  @test vec(-DQ1) == -(1:8)
  @test -U isa UnitDualQuaternion
  @test U + U isa DualQuaternion && 2U isa DualQuaternion
end

@testset "product and matrix form" begin
  U = one(UnitDualQuaternion)
  @test vec(DQ1 * DQ2) == [-12, 6, 24, 12, -80, 42, 86, 52] # spatialmath-python
  @test matrix(DQ1) isa SMatrix{8,8,Float64}
  @test matrix(DQ1) * vec(DQ2) == vec(DQ1 * DQ2)
  @test matrix(DQ1)[1:4, 5:8] == zeros(4, 4)
  @test U * U === U
  # only the product of two unit dual quaternions is one
  @test U * DQ1 isa DualQuaternion && U * DQ1 == DQ1 == DQ1 * U
  @test (DQ1 * DQ2) * DQ1 == DQ1 * (DQ2 * DQ1)
end

@testset "conjugates" begin
  @test vec(conj(DQ1)) == [1, -2, -3, -4, 5, -6, -7, -8]
  @test vec(dualconj(DQ1)) == [1, 2, 3, 4, -5, -6, -7, -8]
  @test conj(DQ1 * DQ2) == conj(DQ2) * conj(DQ1)
  @test dualconj(DQ1 * DQ2) == dualconj(DQ1) * dualconj(DQ2)
  U = UnitDualQuaternion([1, 0, 0, 0, 0, 1, 2, 3])
  @test conj(U) isa UnitDualQuaternion && dualconj(U) isa UnitDualQuaternion
end

@testset "norm" begin
  a, b = norm(DQ1)
  @test a ≈ sqrt(30) && b ≈ 70 / sqrt(30)
  # the square of the norm is the dual number dq * conj(dq)
  @test vec(DQ1 * conj(DQ1)) ≈ [a^2, 0, 0, 0, 2a * b, 0, 0, 0]
  # it is multiplicative
  c, d = norm(DQ2)
  @test collect(norm(DQ1 * DQ2)) ≈ [a * c, a * d + b * c]
  @test norm(DualQuaternion([0, 0, 0, 0, 0, 3, 4, 0])) == (0, 5)
  @test norm(one(UnitDualQuaternion)) == (1, 0)
end

@testset "normalize" begin
  U = normalize(DQ1)
  @test U isa UnitDualQuaternion
  @test collect(norm(U)) ≈ [1, 0] atol = 1e-15
  @test normalize(U) ≈ U
  # norm(dq) * normalize(dq) == dq
  a, b = norm(DQ1)
  @test DualQuaternion([a, 0, 0, 0, b, 0, 0, 0]) * U ≈ DQ1
  @test_throws DomainError normalize(DualQuaternion([0, 0, 0, 0, 1, 0, 0, 0]))
end

@testset "inverse, division and powers" begin
  E = one(DQ1)
  @test DQ1 * inv(DQ1) ≈ E ≈ inv(DQ1) * DQ1
  @test (DQ1 / DQ2) * DQ2 ≈ DQ1 ≈ DQ2 * (DQ2 \ DQ1)
  @test DQ1^3 == DQ1 * DQ1 * DQ1
  @test DQ1^0 == E && DQ1^1 == DQ1
  @test DQ1^-2 ≈ inv(DQ1) * inv(DQ1)
  @test_throws DomainError inv(DualQuaternion([0, 0, 0, 0, 1, 0, 0, 0]))
  U = normalize(DQ1)
  @test inv(U) isa UnitDualQuaternion && U^-1 isa UnitDualQuaternion
  @test U * inv(U) ≈ E
end

@testset "conversion to and from SE3" begin
  dq = UnitDualQuaternion(TREF)
  # spatialmath-python
  @test vec(dq) ≈ [
    0.8429515906436867,
    0.12739967246452027,
    0.07810940335919833,
    -0.5168180147731708,
    0.6334177825682976,
    -0.2125063244901249,
    1.2924601067270525,
    1.176082415180609,
  ]
  @test SE3(dq) ≈ TREF
  @test rotation(dq) ≈ rotation(TREF) && translation(dq) ≈ [1, 2, 3]
  @test SE3(one(UnitDualQuaternion)) == one(SE3)
  rng = Xoshiro(1)
  for θ in (0, 1e-9, π / 4, 2.5, π - 1e-9, π, -π, -2.5)
    T = pose(θ, randn(rng, 3), randn(rng, 3))
    dq = UnitDualQuaternion(T)
    @test SE3(dq) ≈ T
    @test collect(norm(dq)) ≈ [1, 0] atol = 1e-14
  end
end

@testset "a negative scalar part" begin
  # upstream used to get the translation wrong for these
  T = pose(-3, [-1, -2, 0.1], [1, 2, 3])
  dq = UnitDualQuaternion(T)
  dq.real.s < 0 || (dq = -dq)
  @test dq.real.s < 0
  @test SE3(dq) ≈ T
end

@testset "double cover" begin
  dq = UnitDualQuaternion(TREF)
  @test SE3(-dq) == SE3(dq)
  @test -dq != dq && !(-dq ≈ dq)
end

@testset "products match the composition of poses" begin
  rng = Xoshiro(2)
  for _ = 1:20
    A, B = randpose(rng), randpose(rng)
    a, b = UnitDualQuaternion(A), UnitDualQuaternion(B)
    @test SE3(a * b) ≈ A * B
    @test SE3(-a * b) ≈ A * B
    @test SE3(inv(a)) ≈ inv(A)
    @test SE3(a / b) ≈ A / B && SE3(a \ b) ≈ A \ B
  end
end

@testset "transform points" begin
  dq, p = UnitDualQuaternion(TREF), [4, 5, 6]
  # spatialmath-python
  @test dq * p ≈ [7.270421286009487, -1.0120482511254885, 8.348773899582131]
  @test dq * p ≈ TREF * p ≈ -dq * p ≈ dq * (4, 5, 6)
  @test dq * [p 2p] ≈ TREF * [p 2p]
  @test dq * DualQuaternion(p) * dualconj(conj(dq)) ≈ DualQuaternion(dq * p)
  @test_throws DimensionMismatch dq * [1, 2]
end

@testset "interpolate along a screw" begin
  rng = Xoshiro(3)
  for _ = 1:20
    A, B = randpose(rng), randpose(rng)
    a, b = UnitDualQuaternion(A), UnitDualQuaternion(B)
    for shortest in (true, false)
      @test interp(a, b, 0; shortest) ≈ a
      @test SE3(interp(a, b, 1; shortest)) ≈ B
      # constant speed along one screw: the same step takes each value to the next
      step = a \ interp(a, b, 0.25; shortest)
      @test SE3(a * step^2) ≈ SE3(interp(a, b, 0.5; shortest))
      @test SE3(a * step^4) ≈ B
      # it does not depend on the reference frame
      @test SE3(a * interp(one(a), a \ b, 0.3; shortest)) ≈ SE3(interp(a, b, 0.3; shortest))
    end
    @test SE3(interp(a, -b, 0.3)) ≈ SE3(interp(a, b, 0.3)) # double cover
    @test collect(norm(interp(a, b, 0.3))) ≈ [1, 0] atol = 1e-13
  end
end

@testset "interpolate a known screw" begin
  # a quarter turn around the vertical axis through (1, 0), while rising by 2
  T = pose(π / 2, [0, 0, 1], [1, -1, 2])
  dq = UnitDualQuaternion(T)
  c = sqrt(0.5)
  @test SE3(interp(dq, 0.5)) ≈ pose(π / 4, [0, 0, 1], [1 - c, -c, 1])
  long = interp(-dq, 0.5; shortest = false) # three quarters of a turn the other way
  @test SE3(long) ≈ pose(-3π / 4, [0, 0, 1], [1 + c, c, 1])
  @test SE3(interp(-dq, 0.5)) ≈ SE3(interp(dq, 0.5))
end

@testset "interpolate with little or no rotation" begin
  a, t = one(UnitDualQuaternion), [1, 2, 3]
  for θ in (0, 1e-200, 1e-15, 1e-12, 1e-8)
    b = UnitDualQuaternion(pose(θ, [0, 0, 1], t))
    @test SE3(interp(a, b, 0.25)) ≈ pose(θ / 4, [0, 0, 1], t / 4) atol = 1e-7
  end
  @test interp(a, a, 0.5) == a
  @test SE3(interp(a, -a, 0.5; shortest = false)) == one(SE3)
  half = interp(a, UnitDualQuaternion(pose(π, [0, 0, 1], t)), 0.5)
  @test 2 * acos(half.real.s) ≈ π / 2
end

@testset "interpolation arguments" begin
  a = UnitDualQuaternion(TREF)
  @test_throws DomainError interp(a, 1.1)
  @test_throws DomainError interp(a, a, -0.1)
  @test interp(one(UnitDualQuaternion{Float32}), 0.5f0) isa UnitDualQuaternion{Float32}
end

@testset "type stability and allocations" begin
  a = UnitDualQuaternion(TREF)
  b, p, v = inv(a), SA[1.0, 2.0, 3.0], vec(DQ1)
  ops = (
    () -> UnitDualQuaternion(TREF),
    () -> DualQuaternion(v),
    () -> a * b,
    () -> a + b,
    () -> inv(DQ1),
    () -> norm(DQ1),
    () -> normalize(DQ1),
    () -> matrix(a),
    () -> SE3(a),
    () -> a * p,
    () -> interp(a, b, 0.3),
    () -> DQ1^3,
    () -> a == b,
  )
  for f in ops
    @inferred f()
    @test allocs(f) == 0
  end
  big8 = DualQuaternion(big.(1:8))
  @test inv(big8) isa DualQuaternion{BigFloat}
  @test abs(sum(vec(big8 * inv(big8))) - 1) < 1e-70
end
