using SpatialMath
using StaticArrays

include("allocations.jl")

@testset "construction and validation" begin
  R, T = [0 -1 0; 1 0 0; 0 0 1], [0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1]
  @test SO3(R) isa SO3{Float64}
  @test matrix(SE3(T)) == T
  @test rotation(SE3(T)) == R
  @test translation(SE3(T)) == [1, 2, 3]
  @test_throws DomainError SO3(2R)
  @test_throws DimensionMismatch SO3(T)
  @test matrix(SO3(2R; check = false)) == 2R
  @test isbitstype(SE3{Float64})
end

@testset "precision of the element type" begin
  R = Float32[cos(0.3) -sin(0.3) 0; sin(0.3) cos(0.3) 0; 0 0 1]
  @test SO3(R) isa SO3{Float32}
  @test SO3(R * R * R * R) isa SO3{Float32}
  @test_throws DomainError SO3(1.01f0 * R)
  @test SO3(BigFloat[0 -1 0; 1 0 0; 0 0 1]) isa SO3{BigFloat}
  @test_throws DomainError SO3([1 1e-6 0; 0 1 0; 0 0 1])
end

@testset "allocations are measured" begin
  @test allocs(() -> zeros(8)) > 0
  @test allocs(+, 1.0, 2.0) == 0
end

@testset "validation does not allocate" begin
  @test allocs(A -> SE2(A), one(SMatrix{3,3,Float64})) == 0
  @test allocs(A -> SE3(A), one(SMatrix{4,4,Float64})) == 0
end
