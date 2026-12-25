using SpatialMath.Numeric
using LinearAlgebra: I
using StaticArrays: SA, SArray, SMatrix, SVector

numeric_rotx(θ) = SA[1 0 0; 0 cos(θ) -sin(θ); 0 sin(θ) cos(θ)]
numeric_roty(θ) = SA[cos(θ) 0 sin(θ); 0 1 0; -sin(θ) 0 cos(θ)]
numeric_rotz(θ) = SA[cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
numeric_rpy2r(x) = numeric_rotz(x[3]) * numeric_roty(x[2]) * numeric_rotx(x[1])

@testset "numjac" begin
  f(x) = SA[x[1]*x[2], sin(x[1]), exp(x[2])]
  J(x) = [x[2] x[1]; cos(x[1]) 0; 0 exp(x[2])]
  x = [0.3, -1.2]
  @test numjac(f, x) ≈ J(x) atol = 1e-9
  @test numjac(f, Tuple(x)) ≈ J(x) atol = 1e-9
  @test numjac(f, x; dx = 1e-4) ≈ J(x) atol = 1e-7
  @test @inferred(numjac(f, SVector{2}(x))) isa SMatrix{3,2,Float64}
  @test numjac(f, [1, 2]) ≈ J([1, 2]) atol = 1e-8
  @test numjac(f, SA[big(0.3), big(-1.2)]) ≈ J(big.(x)) atol = 1e-45

  # the argument is not modified
  @test x == [0.3, -1.2]
  # the step grows with the argument
  @test numjac(x -> x .^ 2, [1e8]) ≈ [2e8;;] rtol = 1e-9

  @test numjac(x -> x, [0.3f0]; dx = 1e-8) ≈ [1;;]
  @test numjac(x -> 2x, [0.3f0]) isa Matrix{Float32}
  @test numjac(x -> (x[1], x[1] * x[2]), [2.0, 3.0]) ≈ [1 0; 3 2]

  # scalar functions, scalar arguments and matrix values
  @test numjac(x -> x[1]^2 + x[2], [3.0, 1.0]) ≈ [6 1]
  @test numjac(sin, 0.5) ≈ [cos(0.5);;]
  @test numjac(numeric_rotx, 0.0) ≈ [0; 0; 0; 0; 0; 1; 0; -1; 0;;]
end

@testset "numjac on SO(n) and SE(n)" begin
  @test numjac(numeric_rotx, 0.0; SO = 3) ≈ [1; 0; 0;;]
  @test numjac(numeric_roty, 2.1; SO = 3) ≈ [0; 1; 0;;]

  r, p, y = x = [0.1, 0.2, 0.3]
  J = [
    cos(p)*cos(y) -sin(y) 0
    cos(p)*sin(y) cos(y) 0
    -sin(p) 0 1
  ]
  @test numjac(numeric_rpy2r, x; SO = 3) ≈ J atol = 1e-9
  @test numjac(numeric_rpy2r, SVector{3}(x); SO = 3) isa SMatrix{3,3,Float64}

  T3(x) = [numeric_rpy2r((x[1], 0, x[2])) [x[1], 2x[2], x[1] * x[2]]; 0 0 0 1]
  J = [1 0; 0 2; 0.2 0.1; cos(0.2) 0; sin(0.2) 0; 0 1]
  @test numjac(T3, [0.1, 0.2]; SE = 3) ≈ J atol = 1e-9

  T2(x) = SA[cos(x[3]) -sin(x[3]) x[1]; sin(x[3]) cos(x[3]) x[2]; 0 0 1]
  @test numjac(T2, [0.1, 0.2, 0.3]; SE = 2) ≈ I atol = 1e-9
  R2(x) = T2((0, 0, x))[SA[1, 2], SA[1, 2]]
  @test numjac(R2, 0.4; SO = 2) ≈ [1;;]

  @test_throws ArgumentError numjac(numeric_rpy2r, x; SO = 4)
  @test_throws ArgumentError numjac(numeric_rpy2r, x; SE = 1)
  @test_throws ArgumentError numjac(numeric_rpy2r, x; SO = 3, SE = 3)
  @test_throws DimensionMismatch numjac(numeric_rpy2r, x; SE = 3)
end

@testset "numhess" begin
  # f(x) = [x₁² x₂, x₁ x₂³]
  J(x) = [2x[1]*x[2] x[1]^2; x[2]^3 3x[1]*x[2]^2]
  x = [0.7, -1.3]
  H = numhess(J, x)
  @test size(H) == (2, 2, 2)
  @test H[1, :, :] ≈ [2x[2] 2x[1]; 0 3x[2]^2] atol = 1e-9
  @test H[2, :, :] ≈ [2x[1] 0; 3x[2]^2 6x[1]*x[2]] atol = 1e-9
  @test size(numhess(x -> ones(3, 2), x)) == (2, 3, 2)

  Js(x) = SA[2x[1]*x[2] x[1]^2; x[2]^3 3x[1]*x[2]^2; x[1] x[2]]
  Hs = @inferred(numhess(Js, SVector{2}(x)))
  @test Hs isa SArray{Tuple{2,3,2},Float64}
  @test Hs ≈ numhess(Js, x)

  # gradient of a scalar function
  @test numhess(x -> [2x[1] * x[2], x[1]^2], x) ≈ [2x[2] 2x[1]; 2x[1] 0] atol = 1e-9
  # with a numerical gradient
  @test numhess(x -> vec(numjac(x -> x[1]^2 * x[2], x)), x; dx = 1e-3) ≈
        [2x[2] 2x[1]; 2x[1] 0] atol = 1e-6
end

@testset "array2str" begin
  @test array2str([1.2345678]) == "[ 1.23 ]"
  @test array2str([1.2345678]; fmt = "%.5f") == "[ 1.23457 ]"
  @test array2str([1, 2, 3]) == "[ 1, 2, 3 ]"
  @test array2str((1, 2, 3)) == "[ 1, 2, 3 ]"
  @test array2str([1, 2, 3]; valuesep = ":") == "[ 1:2:3 ]"
  @test array2str([1, 2, 3]; brackets = ("<< ", " >>")) == "<< 1, 2, 3 >>"
  @test array2str([1, 2e-8, 3]) == "[ 1, 2e-08, 3 ]"
  @test array2str([1, -2e-14, 3]) == "[ 1, 0, 3 ]"
  @test array2str([1, -2e-14, 3]; suppress_small = false) == "[ 1, -2e-14, 3 ]"
  @test array2str([1 2 3; 4 5 6]) == "[ 1, 2, 3 | 4, 5, 6 ]"
  @test array2str([1 2; 3 4]; rowsep = "; ", brackets = nothing) == "1, 2; 3, 4"
  @test array2str([1234567 0.000123456; -2.5 1e-13]) == "[ 1.23e+06, 0.000123 | -2.5, 0 ]"
end

@testset "str2array" begin
  @test str2array("[1 2, 3; 4,5 6e-1]") == [1 2 3; 4 5 0.6]
  @test str2array("1 2 3") == [1 2 3]
  @test str2array(" [ -1 ; 2 ; ] ") == [-1; 2;;]
  @test str2array("[1 2\n 3 4]") == [1 2; 3 4]
  A = [1 -2.5 3; 4e-5 5 6]
  @test str2array(array2str(A)) == A
  @test str2array(array2str(A; rowsep = "; ")) == A
  @test_throws DimensionMismatch str2array("1 2; 3")
  @test_throws ArgumentError str2array("1 foo")
  @test_throws ArgumentError str2array("[]")
  @test_throws ArgumentError str2array(",")
end

@testset "bresenham" begin
  @test bresenham((0, 0), (5, 2)) == ([0, 1, 2, 3, 4, 5], [0, 0, 1, 1, 2, 2])
  @test bresenham((0, 0), (2, 5)) == ([0, 0, 1, 1, 2, 2], [0, 1, 2, 3, 4, 5])
  @test bresenham((0, 0), (4, 2)) == ([0, 1, 2, 3, 4], [0, 0, 1, 2, 2])
  @test bresenham((1, 0), (5, 2)) == ([1, 2, 3, 4, 5], [0, 0, 1, 2, 2])
  @test bresenham((4, 2), (0, 0)) == ([4, 3, 2, 1, 0], [2, 2, 1, 0, 0])
  @test bresenham((3, 3), (3, 3)) == ([3], [3])
  @test bresenham([-1.0, 4.0], [-1, 1]) == ([-1, -1, -1, -1], [4, 3, 2, 1])
  @test bresenham((2, 7), (-5, -1)) ==
        ([2, 1, 0, -1, -2, -2, -3, -4, -5], [7, 6, 5, 4, 3, 2, 1, 0, -1])

  for p1 in ((20, 10), (10, 20), (-30, 5), (-13, -40)), p0 in ((-10, -10), (3, 0))
    x, y = bresenham(p0, p1)
    @test (x[1], y[1]) == p0
    @test (x[end], y[end]) == p1
    @test all(hypot.(diff(x), diff(y)) .<= sqrt(2))
    # the same cells are visited in the other direction
    @test bresenham(p1, p0) == (reverse(x), reverse(y))
  end
  @test_throws InexactError bresenham((0.5, 0), (1, 1))
  @test_throws DimensionMismatch bresenham((0, 0, 0), (1, 1, 1))
end

@testset "mpq_point" begin
  square = [-1 1 1 -1; -1 -1 1 1]
  @test mpq_point(square, 0, 0) == 4
  @test mpq_point(square, 1, 0) == 0
  @test mpq_point(square, 0, 1) == 0

  data = [1.0 2 4 -1; 0 3 5 2]
  orders = ((0, 0), (1, 0), (0, 1), (1, 1), (2, 1), (2, 2))
  @test [mpq_point(data, p, q) for (p, q) in orders] == [4, 6, 10, 24, 94, 440]
  @test mpq_point(zeros(2, 0), 0, 0) == 0
  @test_throws DimensionMismatch mpq_point(data', 1, 1)
end

@testset "gauss1d" begin
  @test gauss1d(2, 0.5, [0, 1, 2, 3.5]) ≈
        [0.01033349267704603, 0.20755374871029736, 0.5641895835477562, 0.0594651446118147]
  @test gauss1d(0, 1, 0) ≈ 1 / sqrt(2π)
  @test gauss1d(0.0f0, 1.0f0, 1.0f0) isa Float32
  @test gauss1d(big(0), big(1), big(0)) ≈ 1 / sqrt(2 * big(π)) rtol = 1e-70
  x = -10:0.02:10
  y = gauss1d(2, 1, x)
  @test x[argmax(y)] ≈ 2
  @test sum(y) * 0.02 ≈ 1
  @test_throws DomainError gauss1d(0, 0, x)
end

@testset "gauss2d" begin
  P = [2 0.5; 0.5 1]
  @test gauss2d([1, -1], P, [0 1; 2 3], [-1 0; 1 -1]) ≈ [
    0.09041010416517478 0.06794114034470018
    0.01628216470064355 0.03836759318252469
  ]
  @test gauss2d((1, -1), P, 1, 0) ≈ 0.06794114034470018

  @test gauss2d([0, 0], big.([1 0; 0 1]), 0, 0) ≈ 1 / (2 * big(π)) rtol = 1e-70

  r = -10:0.1:10
  Z = gauss2d([2, 3], I(2), r', r)
  m = argmax(Z)
  @test r[m[1]] ≈ 3
  @test r[m[2]] ≈ 2
  @test sum(Z) * 0.01 ≈ 1
  @test_throws DomainError gauss2d([0, 0], [1 2; 2 1], 0, 0)
  @test_throws DomainError gauss2d([0, 0], [-1 0; 0 -1], 0, 0)
end
