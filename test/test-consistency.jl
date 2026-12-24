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
  @test startswith(strline(SE3(X)), "t = 1.23, 2, 0; ") && startswith(strline(X), "t = 1.23, 2; ")
end

@testset "isvalid_pose checks the size" begin
  E(n) = Matrix(1.0I, n, n)
  for (P, n) in ((SO2, 2), (SE2, 3), (SO3, 3), (SE3, 4)), m in 1:5
    @test isvalid_pose(P, E(m)) == (m == n)
  end
  @test !isvalid_pose(SE3, ones(4, 3))
end
