# Cases of tests/base/test_transformsNd.py of spatialmath-python and TransformationsTest.m
# of spatialmath-matlab that the other files don't have.
module TestUpstreamTransformsND

using LinearAlgebra: I, det, diagm
using SpatialMath.Transforms2D
using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using Test

@testset "iseye" begin
  @test all(n -> iseye(Matrix(I, n, n)), (1, 2, 3, 5))
  @test !iseye(2 * Matrix(I, 3, 3))
  @test !iseye(-Matrix(I, 3, 3))
  @test !iseye([1 0 0; 0 1 0])
end

@testset "compose and split transforms" begin
  for (R, T, t) in (
    (rotx(0.2), trotx(0.2; t = [3, 4, 5]), [3, 4, 5]),
    (rot2(0.2), trot2(0.2; t = [3, 4]), [3, 4]),
  )
    n = length(t)
    @test r2t(R) == [R zeros(n); zeros(1, n) 1]
    @test rt2tr(R, t) == T == [R t; zeros(1, n) 1]
    @test tr2rt(T) == (R, t)
    @test t2r(T) == R
    @test Ab2M(ones(n, n), t) == [ones(n, n) t; zeros(1, n + 1)]
  end
  wide = Matrix(I, 3, 4)
  for f in (r2t, t2r, tr2rt)
    @test_throws DimensionMismatch f(wide)
  end
  for f in (rt2tr, Ab2M)
    @test_throws DimensionMismatch f(wide, [1, 2, 3, 4])
    @test_throws DimensionMismatch f(Matrix(I, 4, 4), [1, 2, 3, 4])
  end
  @test r2t(ones(3, 3)) == rt2tr(ones(3, 3), [0, 0, 0])
  @test_throws DomainError r2t(ones(3, 3); check = true)
  @test_throws DomainError rt2tr(ones(3, 3), [1, 2, 3]; check = true)
end

@testset "predicates of rotations and transforms" begin
  # shape: 2×2, 3×3 rotation, 3×3 and 4×4 transform; the same with a validity check; isR
  tests(A) = map(
    Bool,
    (
      isrot2(A),
      isrot(A),
      ishom2(A),
      ishom(A),
      isrot2(A; check = true),
      isrot(A; check = true),
      ishom2(A; check = true),
      ishom(A; check = true),
      isR(A),
    ),
  )
  @test tests([1 0 0; 0 1 0; 0 0 1]) == (0, 1, 1, 0, 0, 1, 1, 0, 1)
  @test tests([1 2 0; 0 1 0; 0 0 1]) == (0, 1, 1, 0, 0, 0, 0, 0, 0)
  @test tests([1 0 0 3; 0 1 0 4; 0 0 1 5; 0 0 0 1]) == (0, 0, 0, 1, 0, 0, 0, 1, 0)
  @test tests([1 0 0 3; 0 1 1 4; 0 0 1 5; 0 0 0 1]) == (0, 0, 0, 1, 0, 0, 0, 0, 0)
  @test tests([1 0 0 3; 0 1 1 4; 0 0 1 5; 9 0 0 1]) == (0, 0, 0, 1, 0, 0, 0, 0, 0)
  # MATLAB
  @test isrot(diagm([1, 1, 1]); check = true)
  for d in ([1, 1, -1], [1, 2, 1], [2, 0.5, 1])
    @test isrot(diagm(d))
    @test !isrot(diagm(d); check = true)
    @test ishom(diagm([d; 1]))
    @test !ishom(diagm([d; 1]); check = true)
  end
  @test !ishom(diagm([1, 1, 1, 0]); check = true)
  for A in (zeros(2, 2), zeros(5, 5), zeros(4, 1), zeros(1, 4)), check in (false, true)
    @test !isrot(A; check)
    @test !ishom(A; check)
  end
end

@testset "homogeneous coordinates" begin
  @test e2h([1, 2, 3]) == e2h((1, 2, 3)) == [1, 2, 3, 1]
  @test h2e([2, 4, 6, 2]) == h2e((2, 4, 6, 2)) == [1, 2, 3]
  @test e2h([1 3 5; 2 4 6]) == [1 3 5; 2 4 6; 1 1 1]
  @test h2e([1 3 5; 2 4 6; 1 2 1]) == [1 1.5 5; 2 2 6]
  v = [1 -4; 2 5; 3 0.5]
  @test h2e(e2h(v)) == v
  @test e2h(h2e([2 3; 4 6; 6 9; 2 3])) == [1 1; 2 2; 3 3; 1 1]
  # a row matrix is a list of 1D points
  @test e2h([1 2 3]) == [1 2 3; 1 1 1]
  @test h2e([1 2 4; 1 2 2]) == [1 1 2]
  for p in (ones(1, 3), ones(1, 1), [5], Float64[])
    @test_throws DimensionMismatch h2e(p)
  end

  T = trotx(π / 2; t = [1, 2, 3])
  @test homtrans(T, [10, 12, 14]) ≈ [11, -12, 15]
  @test homtrans(T, [10 -3; 12 -4; 14 -5]) ≈ [11 -2; -12 7; 15 -1]
  @test_throws DimensionMismatch homtrans(T, [10, 12])
  T = trot2(π / 2; t = [1, 2])
  @test homtrans(T, [10, 12]) ≈ [-11, 12]
  @test homtrans(T, [10 -3; 12 -4]) ≈ [-11 5; 12 -1]
end

@testset "skew-symmetric matrices" begin
  @test skew([1, 2, 3]) == [0 -3 2; 3 0 -1; -2 1 0]
  @test skew([1]) == skew(1) == [0 -1; 1 0]
  @test skewa([1, 2, 3, 4, 5, 6]) == [0 -6 5 1; 6 0 -4 2; -5 4 0 3; 0 0 0 0]
  @test skewa([1, 2, 3]) == [0 -3 1; 3 0 2; 0 0 0]
  @test_throws DimensionMismatch skew([1, 2])
  for t in ([3, 4, 5], [3], [-3, 4, -5])
    @test vex(skew(t)) == vex(skew(t); check = true) == t
  end
  for t in (1:6, 1:3)
    @test vexa(skewa(t)) == vexa(skewa(t); check = true) == t
  end
  @test vex(ones(3, 3)) == [0, 0, 0]
  @test_throws DomainError vex(ones(3, 3); check = true)
  @test_throws DimensionMismatch vex(Matrix(I, 4, 4))
  for t in ([3, 4, 5], [3])
    S = Matrix(skew(t))
    @test isskew(S)
    S[1, 1] = 3
    @test !isskew(S)
  end
  for t in (3:8, 3:5), i in (1, lastindex(skewa(t), 1))
    S = Matrix(skewa(t))
    @test isskewa(S)
    S[i, i] = 3
    @test !isskewa(S)
  end
end

end # module
