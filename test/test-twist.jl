using SpatialMath
using LinearAlgebra
using Random
using StaticArrays

@testset "construct twists" begin
  S = Twist3([1, 2, 3, 4, 5, 6])
  @test S isa Twist3{Float64}
  @test linear(S) == [1, 2, 3]
  @test angular(S) == [4, 5, 6]
  @test linear(S) isa SVector{3} && angular(S) isa SVector{3}
  for U in (
    Twist3([1, 2, 3], [4, 5, 6]),
    Twist3((1, 2, 3), SA[4.0, 5.0, 6.0]),
    Twist3((1, 2, 3, 4, 5, 6)),
    Twist3(S),
    Twist3{Float64}([1, 2, 3], [4, 5, 6]),
  )
    @test U isa Twist3{Float64} && U.S == 1:6
  end
  @test Twist3{Float32}(1:6) isa Twist3{Float32}
  @test Twist3(1.0f0:6.0f0) isa Twist3{Float32}
  @test Twist3{BigFloat}(S) isa Twist3{BigFloat}
  @test [S, Twist3{Float32}(S)] isa Vector{Twist3{Float64}}
  @test_throws DimensionMismatch Twist3([1, 2, 3])
  @test_throws DimensionMismatch Twist3([1, 2], [4, 5, 6])
  @test_throws DimensionMismatch Twist3(zeros(3, 3))

  U = Twist2([1, 2, 3])
  @test U isa Twist2{Float64}
  @test linear(U) == [1, 2]
  @test angular(U) === 3.0
  @test Twist2([1, 2], 3).S == Twist2((1, 2), 3.0).S == Twist2(U).S == U.S
  @test Twist2{Float32}([1, 2], 3) isa Twist2{Float32}
  @test_throws DimensionMismatch Twist2(1:6)
  @test_throws DimensionMismatch Twist2([1, 2, 3], 4)
  @test_throws DimensionMismatch Twist2(zeros(4, 4))
end
