using SpatialMath
using LinearAlgebra
using StaticArrays

include("allocations.jl")

const POSES = (
  SO2([0 -1; 1 0]),
  SE2([0 -1 3; 1 0 4; 0 0 1]),
  SO3([0 -1 0; 1 0 0; 0 0 1]),
  SE3([0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1]),
)

@testset "group operations on $(nameof(typeof(X)))" for X in POSES
  P = typeof(X)
  @test X * inv(X) == one(X) == one(P)
  @test X / X == one(P) == X \ X
  @test X^0 == one(P)
  @test X^1 == X
  @test X^-1 == inv(X)
  @test X^3 == X * X * X
  @test X^-2 == inv(X) * inv(X)
  @test prod([X, X, X]) == X^3
  @test matrix(X * X) == matrix(X) * matrix(X)
  @test X ≈ X && !(X ≈ X * X)
  @test hash(X) == hash(P(matrix(X)))
  @test hash(inv(inv(X))) == hash(X)
  @test hash(X * inv(X)) == hash(one(X))
  @test det(X) ≈ 1
  @test (@inferred X * X) isa P
  @test allocs(inv, X) == 0
  @test [X, X] .* X == [X * X, X * X]
  @test eval(Meta.parse(repr(X))) == X
  @test startswith(repr(MIME("text/plain"), X), string(P))
end

@testset "transform points" begin
  R, T = POSES[3], POSES[4]
  @test R * [1, 2, 3] == [-2, 1, 3]
  @test T * [1, 0, 0] == [1, 3, 3]
  @test T * (1, 0, 0) == [1, 3, 3]
  @test T * SA[1, 0, 0] isa SVector{3}
  @test T * [1 0; 0 1; 0 0] == [1 0; 3 2; 3 3]
  @test POSES[2] * [1, 0] == [3, 5]
  @test_throws DimensionMismatch T * [1, 2]
  @test_throws DimensionMismatch R * [1 2; 3 4]
end

@testset "element types" begin
  X = POSES[4]
  Y = SE3{Float32}(X)
  @test Y isa SE3{Float32}
  @test X * Y isa SE3{Float64}
  @test [X, Y] isa Vector{SE3{Float64}}
  @test SO3{Float32}([1 0 0; 0 1 0; 0 0 1]) isa SO3{Float32}
  @test_throws DomainError SO3{Float32}([1 0 0; 0 1 0; 0 0 2])
  @test one(SE3) isa SE3{Float64}
end

@testset "conjugation" begin
  @test conjugation(POSES[3], Diagonal([1, 2, 3])) == Diagonal([2, 1, 3])
end
