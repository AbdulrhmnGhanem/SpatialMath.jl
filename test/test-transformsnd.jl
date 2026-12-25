using SpatialMath.TransformsND
using LinearAlgebra
using StaticArrays

@testset "compose and split" begin
  R2, R3 = [0 -1; 1 0], [1 0 0; 0 0 -1; 0 1 0]
  @test rt2tr(R2, [3, 4]) == [0 -1 3; 1 0 4; 0 0 1]
  @test rt2tr(R3, (4, 5, 6)) == [1 0 0 4; 0 0 -1 5; 0 1 0 6; 0 0 0 1]
  @test rt2tr(R3, [4, 5, 6]) isa SMatrix{4,4}
  @test tr2rt(rt2tr(R3, [4, 5, 6])) == (R3, [4, 5, 6])
  @test r2t(R2) == [0 -1 0; 1 0 0; 0 0 1]
  @test t2r(r2t(R3)) == R3
  @test Ab2M(R2, [3, 4]) == [0 -1 3; 1 0 4; 0 0 0]
  @test_throws DimensionMismatch rt2tr(R3, [1, 2])
  @test_throws DimensionMismatch r2t(ones(2, 3))
  @test_throws DomainError r2t([1 1; 0 1]; check = true)
end

@testset "predicates" begin
  @test isR([0 -1; 1 0])
  @test !isR([0 1; 1 0])
  @test isR(Float32[cos(0.3) -sin(0.3); sin(0.3) cos(0.3)])
  @test isskew(skew([1, 2, 3])) && !isskew([1 2; 3 4])
  @test isskewa(skewa(1:6)) && !isskewa(Matrix(1.0I, 4, 4))
  @test iseye(Matrix(1.0I, 3, 3)) && !iseye(ones(3, 3)) && !iseye(ones(2, 3))
end

@testset "skew and vex" begin
  @test skew(2) == [0 -2; 2 0] == skew([2])
  @test skew([1, 2, 3]) == [0 -3 2; 3 0 -1; -2 1 0]
  @test vex(skew([1, 2, 3])) == [1, 2, 3]
  @test vex(skew(3)) == [3]
  @test skewa([1, 2, 3]) == [0 -3 1; 3 0 2; 0 0 0]
  @test vexa(skewa([1, 2, 3])) == [1, 2, 3]
  @test vexa(skewa(1:6)) == 1:6
  @test_throws DomainError vex([1 2; 3 4]; check = true)
  @test_throws DimensionMismatch skewa([1, 2])
end

@testset "homogeneous coordinates" begin
  @test h2e([2, 4, 2]) == [1, 2]
  @test h2e([2 4; 4 8; 2 4]) == [1 1; 2 2]
  @test e2h([1, 2]) == [1, 2, 1]
  @test e2h((1, 2)) == [1, 2, 1]
  @test e2h([1 2; 3 4]) == [1 2; 3 4; 1 1]
  T = rt2tr([0 -1; 1 0], [1, 2])
  @test homtrans(T, [1, 0]) == [1, 3]
  @test homtrans(T, [1 0; 0 1]) == [1 0; 3 2]
  @test_throws DimensionMismatch homtrans(T, [1, 2, 3])
end

@testset "checks of static matrices do not allocate" begin
  allocs(f::F, args...) where {F} = (f(args...); @allocated f(args...))
  @test allocs(isskewa, skewa(SA[1.0, 2.0, 3.0])) == 0
  @test allocs(isskewa, skewa(SA[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])) == 0
end
