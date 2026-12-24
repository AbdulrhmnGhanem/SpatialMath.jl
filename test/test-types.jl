using SpatialMath
using StaticArrays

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
