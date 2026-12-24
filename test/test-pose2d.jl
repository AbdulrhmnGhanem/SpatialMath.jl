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
