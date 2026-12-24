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
