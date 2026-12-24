using SpatialMath
using SpatialMath.Transforms2D: rot2, transl2, trot2
using SpatialMath.TransformsND: isskewa, skew, skewa
using LinearAlgebra
using Random: Random, Xoshiro
using StaticArrays

# Compares up to rounding, also when a value is zero.
near(A, B) = isapprox(A, B; atol = 1e-12)

@testset "SO2 from an angle" begin
  @test SO2(0) == one(SO2)
  @test SO2(0) isa SO2{Float64}
  @test matrix(SO2(π / 2)) == rot2(π / 2)
  @test SO2(90; unit = :deg) ≈ SO2(π / 2)
  @test SO2(rot2(π)) == SO2(π)
  @test SO2(SO2(0.3)) == SO2(0.3)
  @test SO2{Float32}(0.3) isa SO2{Float32}
  @test SO2(big"0.3") isa SO2{BigFloat}
  @test SO2.([0, 0.3]) == [SO2(0), SO2(0.3)]
  @test SO2(0.3) * SO2(0.4) ≈ SO2(0.7)
  @test_throws ArgumentError SO2(1; unit = :grad)
  @test_throws DomainError SO2([1 0; 0 2])
  @test_throws DimensionMismatch SO2([1 0 0; 0 1 0; 0 0 1])
end

@testset "SE2 from numbers" begin
  A = [1 0 2; 0 1 3; 0 0 1]
  B = [0 -1 2; 1 0 3; 0 0 1]
  @test matrix(SE2(2, 3)) == matrix(SE2([2, 3])) == matrix(SE2((2, 3))) == A
  @test matrix(SE2(2, 3, π / 2)) ≈ matrix(SE2([2, 3, π / 2])) ≈ B
  @test matrix(SE2(2, 3, 90; unit = :deg)) ≈ matrix(SE2((2, 3, 90); unit = :deg)) ≈ B
  @test SE2(transl2(1, 2) * trot2(0.3)) ≈ SE2(1, 2, 0.3)
  @test SE2(SE2(1, 2, 0.3)) == SE2(1, 2, 0.3)
  @test SE2(2, 3) isa SE2{Float64}
  @test SE2{Float32}(1, 2, 0.3) isa SE2{Float32}
  @test SE2{Float32}([1, 2]) isa SE2{Float32}
  @test SE2(1, 2, big"0.3") isa SE2{BigFloat}
  @test SE2.([1, 2], 0, 0.5) == [SE2(1, 0, 0.5), SE2(2, 0, 0.5)]
  @test_throws DimensionMismatch SE2([1])
  @test_throws DimensionMismatch SE2([1, 2, 3, 4])
  @test_throws ArgumentError SE2(1, 2, 3; unit = :grad)
  @test_throws DomainError SE2([1 0 0; 0 1 0; 0 0 2])
end

# The GOLD_ values come from spatialmath-python.
const GOLD_XY = [
  -0.5885011172553457 0.8084964038195902 -1.3063234051361108
  -0.8084964038195902 -0.5885011172553457 0.8661034429666468
  0 0 1
]
@testset "SE2 products against Python" begin
  X, Y = SE2(1.5, -2, 0.7), SE2(-0.3, 4, -2.9)
  @test matrix(X * Y) ≈ GOLD_XY
  @test near(matrix(X * inv(X)), I)
  @test near(matrix(X^-2 * X^2), I)
end

@testset "SO2 to SE2 and back" begin
  R = SO2(0.3)
  @test SE2(R) == Rot(SE2, 0.3)
  @test SE2(R, [1, 2]) == SE2(R, (1, 2)) == SE2(1, 2, 0.3)
  @test SO2(SE2(1, 2, 0.3)) == R
  @test SE2{Float32}(R) isa SE2{Float32}
  @test SO2{Float32}(SE2(1, 2)) isa SO2{Float32}
  @test_throws DimensionMismatch SE2(R, [1, 2, 3])
end

@testset "elementary motions" begin
  @test Rot(SO2, 30; unit = :deg) ≈ SO2(π / 6)
  @test Rot(SE2, 30; unit = :deg) ≈ SE2(0, 0, π / 6)
  @test Tx(SE2, 2) == SE2(2, 0)
  @test Ty(SE2, 2) == SE2(0, 2)
  @test Trans(SE2, 1, 2) == Trans(SE2, [1, 2]) == Trans(SE2, (1, 2)) == SE2(1, 2)
  @test Trans(SE2, 1, 2) * Rot(SE2, 0.3) ≈ SE2(1, 2, 0.3)
  @test Tx.(SE2, 1:3) == [SE2(x, 0) for x in 1:3]
  @test Rot(SE2{Float32}, 1) isa SE2{Float32}
  @test_throws DimensionMismatch Trans(SE2, [1, 2, 3])
end

@testset "angle and xyt" begin
  @test angle(SO2(0.3)) ≈ angle(SE2(1, 2, 0.3)) ≈ 0.3
  @test angle(SO2(-30; unit = :deg); unit = :deg) ≈ -30
  @test angle(SO2(π)) ≈ π
  @test angle(SO2(3π / 2)) ≈ -π / 2
  @test angle(SE2(-0.3, 4, -2.9); unit = :deg) ≈ -166.15776058793872
  @test xyt(SE2(1, 2, 0.3)) ≈ [1, 2, 0.3]
  @test xyt(SE2(1, 2, 30; unit = :deg); unit = :deg) ≈ [1, 2, 30]
  @test SE2(xyt(SE2(1, 2, -3))) ≈ SE2(1, 2, -3)
  @test_throws ArgumentError angle(SO2(1); unit = :grad)
end

const GOLD_EXP = [
  0.8775825618903728 -0.479425538604203 0.46918132476989705
  0.479425538604203 0.8775825618903728 2.1625370306360665
  0 0 1
]
const GOLD_LOG = [
  0 -0.7 0.7382438835189865
  0.7 0 -2.442658511358648
  0 0 0
]
@testset "exp and log" begin
  @test exp(SO2, 0.3) ≈ exp(SO2, skew(0.3)) ≈ exp(SO2, [0.3]) ≈ SO2(0.3)
  @test all(exp.(SO2, [0, 0.3, 1]) .≈ SO2.([0, 0.3, 1]))
  @test exp(SE2, [1, 2, 0]) == exp(SE2, (1, 2, 0)) == SE2(1, 2)
  @test exp(SE2, skewa([1, 2, 0])) == SE2(1, 2)
  @test matrix(exp(SE2, [1, 2, 0.5])) ≈ GOLD_EXP
  @test exp(SE2{Float32}, SA[1, 2, 0.5]) isa SE2{Float32}
  @test log(SO2(0.3)) ≈ skew(0.3)
  @test log(SE2(1.5, -2, 0.7)) ≈ GOLD_LOG
  @test isskewa(log(SE2(1, 2, 0.3)))
  @test iszero(log(one(SE2))) && iszero(log(one(SO2)))
  for θ in (0, 1e-12, 1e-6, 0.3, -2, π - 1e-9, π, -π + 1e-9)
    @test near(matrix(exp(SE2, log(SE2(1, 2, θ)))), matrix(SE2(1, 2, θ)))
    @test near(matrix(exp(SO2, log(SO2(θ)))), matrix(SO2(θ)))
    @test near(matrix(SE2(1, 2, θ)), exp(Matrix(log(SE2(1, 2, θ)))))
  end
  @test_throws DimensionMismatch exp(SO2, [1, 2, 3])
  @test_throws DimensionMismatch exp(SE2, [1, 2])
  @test_throws DomainError exp(SE2, ones(3, 3))
  @test_throws DomainError exp(SO2, ones(2, 2))
end

const GOLD_SHORT = [
  0.06579317499431526 -0.9978332817280487 0.96
  0.9978332817280487 0.06579317499431526 -0.2
  0 0 1
]
const GOLD_LONG = [
  0.9286646355765102 0.37092046941298273 0.96
  -0.37092046941298273 0.9286646355765102 -0.2
  0 0 1
]
const GOLD_FROM_IDENTITY = [
  0.9780309147241483 -0.20845989984609956 0.45
  0.20845989984609956 0.9780309147241483 -0.6
  0 0 1
]
@testset "interp" begin
  X = SE2(2, -4, 0.6)
  @test interp(one(SE2), X, 0) ≈ one(SE2)
  @test interp(one(SE2), X, 1) ≈ X
  @test interp(one(SE2), X, 0.5) ≈ interp(X, 0.5) ≈ SE2(1, -2, 0.3)
  @test interp(X, 0) ≈ one(SE2)
  @test interp(X, 1) ≈ X
  @test all(interp.(X, [0, 0.5, 1]) .≈ [one(SE2), SE2(1, -2, 0.3), X])
  @test interp(SO2(0.6), 0.5) ≈ SO2(0.3)

  A, B = SE2(1.5, -2, 0.7), SE2(-0.3, 4, -2.9)
  @test matrix(interp(A, B, 0.3)) ≈ GOLD_SHORT
  @test matrix(interp(A, B, 0.3; shortest = false)) ≈ GOLD_LONG
  @test matrix(interp(A, 0.3)) ≈ GOLD_FROM_IDENTITY
  @test_throws DomainError interp(A, B, 1.7)
  @test_throws DomainError interp(A, -1)

  R, S = SO2(π - 0.1), SO2(-π + 0.2)
  @test interp(R, S, 0.5) ≈ SO2(-π + 0.05)
  @test interp(R, S, 0.5; shortest = false) ≈ SO2(0.05)
  @test interp(SE2(R), SE2(S), 0.5) ≈ SE2(0, 0, -π + 0.05)
  @test interp(SE2(R), SE2(S), 0.5; shortest = false) ≈ SE2(0, 0, 0.05)
end

@testset "angdist" begin
  @test angdist(SO2(0.3), SO2(-0.2)) ≈ angdist(SO2(-0.2), SO2(0.3)) ≈ 0.5
  @test angdist(SO2(π - 0.1), SO2(-π + 0.2)) ≈ 0.3
  @test angdist(SE2(1, 2, 0.3), SE2(5, 6, 0.3)) ≈ 0 atol = 1e-15
end

const GOLD_AD = [
  0.7648421872844885 -0.644217687237691 -2
  0.644217687237691 0.7648421872844885 -1.5
  0 0 1
]
@testset "Ad and jacob" begin
  X, S = SE2(1.5, -2, 0.7), SA[1, 2, 0.5]
  @test Ad(X) ≈ GOLD_AD
  @test exp(SE2, Ad(X) * S) ≈ X * exp(SE2, S) / X
  @test Ad(X * X) ≈ Ad(X) * Ad(X)
  @test Ad(SO2(0.3)) == [1;;]
  @test jacob(X) ≈ [rot2(0.7) [0, 0]; 0 0 1]
end

const GOLD_NORM = [
  0.7706346113036502 -0.6372772519562204 1.5
  0.6372772519562204 0.7706346113036502 -2
  0 0 1
]
@testset "normalize" begin
  D = [0.01 0.02 0; 0 -0.01 0; 0 0 0]
  X = SE2(matrix(SE2(1.5, -2, 0.7)) + D; check = false)
  @test matrix(normalize(X)) ≈ GOLD_NORM
  @test det(normalize(X)) ≈ 1
  R = normalize(SO2(1.01 * rot2(0.3); check = false))
  @test R ≈ SO2(0.3)
  @test normalize(SE2(1, 2, 0.3)) ≈ SE2(1, 2, 0.3)
end

const GOLD_SE3 = [
  0.7648421872844885 -0.644217687237691 0 1.5
  0.644217687237691 0.7648421872844885 0 -2
  0 0 1 5
  0 0 0 1
]
@testset "SE2 to SE3" begin
  X = SE2(1.5, -2, 0.7)
  @test matrix(SE3(X; z = 5)) ≈ GOLD_SE3
  @test lift3(X) == SE3(X) == SE3(X; z = 0)
  @test SE3(X * X) ≈ SE3(X) * SE3(X)
  @test SE3{Float32}(X) isa SE3{Float32}
  @test SE3(X; z = big"1.0") isa SE3{BigFloat}
  @test SE3(X; z = 5) * [1, 2, 0] ≈ [X * [1, 2]; 5]
end

@testset "rand" begin
  rng = Xoshiro(1)
  @test rand(rng, SO2) isa SO2{Float64}
  @test rand(rng, SE2) isa SE2{Float64}
  @test rand(SE2) isa SE2{Float64}
  @test rand(rng, SE2{Float32}) isa SE2{Float32}
  @test rand(SO2{BigFloat}) isa SO2{BigFloat}
  @test rand(rng, SE2, 3) isa Vector{SE2{Float64}}
  @test rand(SO2, 2, 3) isa Matrix{SO2{Float64}}
  @test rand(rng, SE2{Float32}, 3) isa Vector{SE2{Float32}}
  @test rand(Xoshiro(2), SE2) == rand(Xoshiro(2), SE2)
  @test only(rand(Xoshiro(2), SE2, 1)) == rand(Xoshiro(2), SE2)

  # Each range must reach its own coordinate: upstream mixes them up.
  Xs = [
    rand(rng, SE2; xrange = (10, 11), yrange = (20, 22), arange = (30, 60), unit = :deg)
    for _ in 1:500
  ]
  for (i, (lo, hi)) in enumerate(((10, 11), (20, 22), (30, 60)))
    v = [xyt(X; unit = :deg)[i] for X in Xs]
    @test all(x -> lo - 1e-9 ≤ x ≤ hi + 1e-9, v)
    @test minimum(v) < lo + 0.05 * (hi - lo) && maximum(v) > hi - 0.05 * (hi - lo)
  end
  θ = angle.(rand(rng, SO2, 500))
  @test minimum(θ) < -3 && maximum(θ) > 3
  @test all(X -> SpatialMath.isvalid_pose(SE2, matrix(X)), Xs)
  @test all(X -> 0 ≤ angle(X) ≤ 1, [rand(SO2; arange = (0, 1)) for _ in 1:50])
end

@testset "single-line printing" begin
  X = SE2(1, 2, 0.3)
  @test strline(X) == "t = 1, 2; 17.2°"
  @test strline(X; label = "X", unit = :rad) == "X: t = 1, 2; 0.3 rad"
  @test strline(SO2(0.3)) == "17.2°"
  @test sprint(printline, X) == "t = 1, 2; 17.2°\n"
end

@testset "type stability and allocations" begin
  X, Y, v = SE2(1, 2, 0.3), SE2(3, 4, -0.5), SA[1.0, 2.0, 0.3]
  @test (@inferred SO2(0.3)) isa SO2{Float64}
  @test (@inferred SE2(1, 2, 0.3)) isa SE2{Float64}
  @test (@inferred SE2(v)) isa SE2{Float64}
  @test (@inferred SE2([1.0, 2.0])) isa SE2{Float64}
  @test (@inferred exp(SE2, v)) isa SE2{Float64}
  @test (@inferred log(X)) isa SMatrix{3,3,Float64}
  @test (@inferred interp(X, Y, 0.3)) isa SE2{Float64}
  @test (@inferred interp(X, 0.3)) isa SE2{Float64}
  @test (@inferred normalize(X)) isa SE2{Float64}
  @test (@inferred lift3(X)) isa SE3{Float64}
  @test (@inferred rand(SE2)) isa SE2{Float64}
  allocs(f::F, args...) where {F} = (f(args...); @allocated f(args...))
  @test allocs(SE2, v) == 0
  @test allocs(S -> exp(SE2, S), v) == 0
  @test allocs(log, X) == 0
  @test allocs(interp, X, Y, 0.3) == 0
  @test allocs(normalize, X) == 0
  @test allocs(lift3, X) == 0
  @test allocs(Ad, X) == 0
end

@testset "element types" begin
  X = SE2(1.0f0, 2.0f0, 0.3f0)
  @test exp(SE2, log(X)) isa SE2{Float32}
  @test exp(SE2, log(X)) ≈ X
  @test interp(X, X * X, 0.5f0) isa SE2{Float32}
  B = SE2(big"1.0", big"2.0", big"0.3")
  @test isapprox(exp(SE2, log(B)), B; atol = 1e-60)
  @test xyt(B)[3] ≈ big"0.3" atol = 1e-60
end
