using SpatialMath
using LinearAlgebra: cross, dot, norm, normalize
using StaticArrays: SA, SVector
using Test

@testset "Line3 constructor" begin
  @test_throws DomainError Line3([1, 2, 3, 4, 5, 6])
  L = Line3([1, 2, 3, 4, 5, 6]; check = false)
  @test L.v == [1, 2, 3]
  @test L.w == [4, 5, 6]
  @test vec(L) == 1:6
  @test Line3(L) === L
  @test L isa Line3{Float64}
  @test Line3((0, 1, 0), [1, 0, 0]) isa Line3{Float64}
  @test Line3{BigFloat}(L) isa Line3{BigFloat}
  @test eltype(L) == Float64

  @test_throws DomainError Line3([1, 0, 0], [0, 0, 0])
  @test_throws DimensionMismatch Line3([1, 2, 3])
  @test_throws DimensionMismatch Line3([1, 2], [1, 2, 3])
  # The check is relative, so that rounding never rejects a valid line.
  for s in (1e-8, 1, 1e8)
    @test_throws DomainError Line3(s * [1, 1e-3, 0], s * [0, 1, 0])
    p, w = [0.1, 2000.3, -30.7], s * [1.1, 0.7, 0.3]
    @test Line3(cross(w, p), w) isa Line3
  end
  @test eval(Meta.parse(repr(Line3([0, 1, 0], [1, 0, 0])))) isa Line3
end

@testset "points on a line" begin
  # Reference values from spatialmath-python.
  L = Line3([-7, 0.5, 2], [0.5, -1, 2])
  @test uw(L) ≈ [0.2182178902359924, -0.4364357804719848, 0.8728715609439696]
  @test pp(L) ≈ [0.5714285714285714, 2.857142857142857, 1.2857142857142858]
  @test ppd(L) ≈ 3.1847852585154217
  @test ppd(L) ≈ norm(pp(L))
  @test point(L, 0) == pp(L)
  @test point(L, 1.5) ≈ [0.89875540678256, 2.20248918643488, 2.59502162713024]
  @test lam(L, [4, 5, 6]) ≈ 3.927922024247863
  for λ in (-2, 0, 3)
    @test lam(L, point(L, λ)) ≈ λ atol = 1e-14
    @test cross(L.w, point(L, λ)) ≈ L.v
  end
  @test length(point.(L, [1, 2, 3])) == 3
  @test_throws DimensionMismatch lam(L, [1, 2])
end

line(p, w) = from_point_direction(Line3, p, w)

@testset "Line3 from points" begin
  # The moment is w × p, not p × w.
  p, w = [1, 2, 3], [4, 5, 7]
  L = from_point_direction(Line3, p, w)
  @test L.w == w
  @test L.v == cross(w, p)
  @test L.v == -cross(p, w)
  @test vec(from_point_direction(Line3, (0, 1, 0), (1, 0, 0))) == [0, 0, 1, 1, 0, 0]

  P, Q = [2, 3, 7], [2, 1, 0]
  L = from_points(Line3, P, Q)
  @test vec(L) == [-7, 14, -4, 0, 2, 7]
  @test L.w == P - Q
  @test L.v == cross(P - Q, Q)
  @test_throws DomainError from_points(Line3, P, P)
  @test_throws DomainError from_point_direction(Line3, P, [0, 0, 0])

  L = from_points(Line3, [-1, 1, 2], [1, 1, 2])
  @test pp(L) ≈ [0, 1, 2]
  @test ppd(L) ≈ sqrt(5)
  @test ppd(from_points(Line3, [0, 0, 0], [1, 0, 0])) == 0
end

@testset "Line3 equality" begin
  w, P = [1, 2, 3], [-2, 4, 3]
  L1 = from_points(Line3, P, P + w)
  L2 = from_points(Line3, P + 2w, P + 5w)
  L3 = from_points(Line3, P + [1, 0, 0], P + w)
  @test issameline(L1, L2)
  @test issameline(L1, L2; directed = true)
  @test !issameline(L1, L3)
  @test L1 != L2
  @test L1 == Line3(vec(L1))
  @test hash(L1) == hash(Line3(vec(L1)))
  @test hash(L1) == hash(Line3{Float32}(L1))
  @test length(Set([L1, Line3(vec(L1)), L2])) == 2
  @test L1 ≈ Line3(vec(L1) .+ 1e-12; check = false)
  @test !(L1 ≈ L2)
  @test !isequal(Line3([0.0, 1, 0], [1, 0, 0]), Line3([-0.0, 1, 0], [1, 0, 0]))

  flipped = line(P, -L1.w)
  @test issameline(L1, flipped)
  @test !issameline(L1, flipped; directed = true)
  @test !issameline(line(P, w), line(P + [0, 0, 1e-7], w))
  for s in (1e-8, 1, 1e8)
    @test issameline(line([100, 200, 300], [1, 1, 3]), line([101, 201, 303], s * [1, 1, 3]))
  end
end

@testset "isparallel" begin
  L1, L2 = line([4, 5, 6], [1, 2, 3]), line([5, 5, 6], [1, 2, 3])
  L3 = line([4, 5, 6], [3, 2, 1])
  @test isparallel(L1, L1)
  @test isparallel(L1, L2)
  @test isparallel(L2, L1)
  @test !isparallel(L1, L3)
  for (s1, s2) in ((1, 1), (1e-8, 1e-8), (-1e-8, 1e-8))
    l = line([0, 0, 0], [s1, 0, 0])
    @test !isparallel(l, line([0, 0, 1], [0, s2, 0]))
    @test isparallel(l, line([0, 0, 1], [s2, 0, 0]))
  end
  l = line([0, 0, 0], [1, 0, 0])
  @test isparallel(l, line([0, 0, 0], [1, 1e-9, 0]); tol = 1e8)
  @test isparallel(l, line([0, 0, 0], [1e8, 0.1, 0]); tol = 1e8)
end

@testset "Line3 distance" begin
  for (p1, w1, p2, w2, d) in (
      ([0, 0, 0], [1, 0, 0], [0, 3, 4], [1, 0, 0], 5),
      ([1, 2, 3], [1, 0, 0], [4, 2, 3], [-1, 0, 0], 0),
      ([1, 2, 3], [2, 0, 0], [1, 2, 3], [0, 5, 0], 0),
      ([0, 0, 0], [1, 0, 0], [0, 0, 2], [0.6, 0.8, 0], 2),
      ([1, 2, 3], [2, 0, 0], [1, 2, 5], [3, 4, 0], 2),
    ),
    (s1, s2) in ((1, 1), (2, 5), (-2, 0.25), (1e-8, 1e-8))

    L1, L2 = line(p1, s1 * w1), line(p2, s2 * w2)
    @test distance(L1, L2) ≈ d atol = 1e-12
    @test distance(L2, L1) ≈ d atol = 1e-12
  end
  L1, L2 = line([0, 0, 0], [1, 0, 0]), line([0, 1, 2], [1, 1e-8, 0])
  @test distance(L1, L2) ≈ 2
  @test distance(L1, L2; tol = 1e8) ≈ sqrt(5)
  @test distance(L1, (7, 3, 4)) == 5
end

@testset "closest points" begin
  P, Q = [2, 3, 7], [2, 1, 0]
  L = from_points(Line3, P, Q)
  for x in (P, Q)
    p, d = closest_to_point(L, x)
    @test p ≈ x
    @test d ≈ 0 atol = 1e-14
  end
  L = from_points(Line3, [-1, 1, 2], [1, 1, 2])
  @test closest_to_point(L, [5, 1, 2]).p ≈ [5, 1, 2]
  @test closest_to_point(L, [0, 0, 0]) == (; p = pp(L), d = ppd(L))
  p, d = closest_to_point(L, [5, 1, 0])
  @test p ≈ [5, 1, 2]
  @test d ≈ 2

  # Reference values from spatialmath-python.
  a, b = line([1, 2, 3], [0.5, -1, 2]), line([-2, 0.5, 1], [1, 3, -0.7])
  p, d = closest_to_point(a, [4, 5, 6])
  @test p ≈ [1.4285714285714286, 1.1428571428571428, 4.714285714285714]
  @test d ≈ 4.810702354423639
  p1, d1 = closest_to_line(a, b)
  p2, d2 = closest_to_line(b, a)
  @test p1 ≈ [0.1752900595798056, 3.649419880840389, -0.29883976168077775]
  @test p2 ≈ [-0.8052681091251174, 4.084195672624647, 0.1636876763875823]
  @test d1 ≈ d2 ≈ norm(p1 - p2) ≈ 1.1680992861489399

  p, d = closest_to_line(L, line([0, 0, 0], [2, 0, 0]))
  @test p ≈ pp(L)
  @test d ≈ sqrt(5)
end

@testset "Line3 contains" begin
  L = from_points(Line3, [2, 3, 7], [2, 1, 0])
  @test contains(L, [2, 3, 7])
  @test contains(L, (2, 1, 0))
  @test !contains(L, [2, 1, 4])
  @test contains(L, pp(L))
  @test all(contains.(L, point.(L, [-1, 0, 1, 1e6])))
  # The tolerance is a distance, whatever the length of the direction vector.
  for s in (1e-8, 1, 1e8)
    l = line([1, 2, 3], s * [4, 5, 6])
    @test contains(l, [1, 2, 3])
    @test !contains(l, [1, 2, 3.000001])
    @test contains(l, [1, 2, 3.000001]; tol = 1e11)
  end
end

@testset "side operator" begin
  # Reference value from spatialmath-python, whose lines have unequal scales here.
  a, b = line([1, 2, 3], [0.5, -1, 2]), line([-2, 0.5, 1], [1, 3, -0.7])
  @test side(a, b) ≈ dot([-3, -1.5, -2], cross(a.w, b.w))
  @test side(a, b) ≈ side(b, a)
  @test dot(uw(a), b.v) + dot(uw(b), a.v) ≈ 4.099719818461771
  @test abs(a * b) ≈ distance(a, b) * norm(cross(uw(a), uw(b)))
  @test line([1, 2, 3], 5a.w) * line([-2, 0.5, 1], 0.1b.w) ≈ a * b

  z = line([0, 0, 0], [0, 0, 1])
  @test side(z, line([1, 0, 0], [0, 1, 0])) == -1  # counterclockwise about z
  @test side(z, line([1, 0, 0], [0, -1, 0])) == 1
  @test side(z, line([1, 0, 0], [1, 0, 0])) == 0
  @test side(z, line([1, 0, 0], [0, 0, 1])) == 0
end

@testset "intersecting lines" begin
  L1, L2 = line([4, 5, 6], [1, 2, 3]), line([5, 5, 6], [1, 2, 3])
  @test !intersects(L1, L2)
  @test !intersects(L1, L1)
  @test intersects(line([4, 5, 6], [0, 0, 1]), line([5, 5, 6], [1, 0, 0]))
  for s in (1, 1e-8, 1e8)
    l = line([0, 0, 0], [s, 0, 0])
    @test intersects(l, line([0, 0, 0], [0, s, 0]))
    @test !intersects(l, line([0, 0, 1e-7], [0, s, 0]))
  end
  @test intersects(line([0, 0, 0], [1e8, 0, 0]), line([0, 0, 1e-8], [0, 1e8, 0]); tol = 1e9)
  # Directions of unequal length, for which the reciprocal product of upstream is nonzero.
  @test intersects(line([1, 2, 3], [1, 0, 0]), line([1, 2, 3], [0, 5, 1]))

  for (p, w1, w2) in (
      ([0, 0, 0], [1, 0, 0], [0, 1, 0]),
      ([1, 2, 3], [1, 0, 0], [1, 1, 0]),
      ([-3, 1, 2], [1, 2, 3], [-2, 1, 1]),
    ),
    (s1, s2) in ((1, 1), (2, 5), (-2, 0.25), (1e-8, 1e-8), (1e-8, 1e8))

    L1, L2 = line(p + 2w1, s1 * w1), line(p - 3w2, s2 * w2)
    @test intersection(L1, L2) ≈ p atol = 1e-12
    @test intersection(L2, L1) ≈ p atol = 1e-12
  end
  x = line([0, 0, 0], [1, 0, 0])
  for (p, w) in (([0, 1, 0], [1, 0, 0]), ([2, 0, 0], [-2, 0, 0]), ([0, 0, 1], [0, 1, 0]))
    L = line(p, w)
    @test intersection(x, L) === nothing
    @test intersection(L, x) === nothing
  end
end

@testset "commonperp" begin
  L1, L2 = line([4, 5, 6], [0, 0, 1]), line([6, 5, 6], [0, 1, 0])
  @test distance(L1, L2) == 2
  L = commonperp(L1, L2)
  @test intersects(L, L1)
  @test intersects(L, L2)
  @test commonperp(L1, L1) === nothing

  for (s1, s2) in ((1, 1), (1e-8, 1e-8), (-1e-8, 1e8))
    l1, l2 = line([1, 2, 3], [s1, 0, 0]), line([0, 2, 4], [s2, s2, 0])
    L = commonperp(l1, l2)
    @test pp(L) ≈ [0, 2, 0] atol = 1e-12
    @test abs(uw(L)[3]) ≈ 1
    @test intersects(L, l1)
    @test intersects(L, l2)
    p, d = closest_to_line(l1, l2)
    @test p ≈ [0, 2, 3] atol = 1e-12
    @test d ≈ 1
  end

  # Reference value from spatialmath-python.
  a, b = line([1, 2, 3], [0.5, -1, 2]), line([-2, 0.5, 1], [1, 3, -0.7])
  @test vec(commonperp(a, b)) ≈ [
    -1.3240413459703093,
    -0.1543744095054159,
    -2.6618557085219647,
    -0.7141812988278554,
    0.3166652928765019,
    0.3368779711452148,
  ]
  @test issameline(commonperp(a, b), commonperp(b, a); tol = 100)
end

@testset "Plücker matrix" begin
  L = line([1, 2, 3], [0.5, -1, 2])
  # Reference value from spatialmath-python.
  S = [0 2 -0.5 0.5; -2 0 -7 -1; 0.5 7 0 2; -0.5 1 -2 0]
  @test skew(L) == S
  P, Q = [2, 3, 7, 1], [2, 1, 0, 1]
  @test skew(from_points(Line3, P[1:3], Q[1:3])) == P * Q' - Q * P'

  A = reshape(1.0:8, 4, 2)
  @test L * A ≈ S * A
  @test A' * L ≈ A' * S
  @test_throws DimensionMismatch L * ones(3, 3)
  @test_throws DimensionMismatch ones(3, 3) * L

  # The image of a line joins the images of its points.
  C = SA[800.0 0 320 10; 0 800 240 20; 0 0 1 5]
  l = SpatialMath.TransformsND.vex(C * L * C')
  for λ in (-1, 0, 2)
    @test normalize(l)' * normalize(C * [point(L, λ); 1]) ≈ 0 atol = 1e-12
  end
end

@testset "Transformed line" begin
  R = SpatialMath.Transforms3D.rpy2r(0.3, -0.8, 2.1)
  X = SE3(SpatialMath.rt2tr(R, [1.5, -2, 0.7]))
  for L in (line([1, 2, 3], [0.5, -1, 2]), line([0, 0, 0], [0, 0, 3]))
    for λ in (-3, 0, 1.7)
      @test contains(X * L, X * point(L, λ))
      @test contains(SO3(R) * L, R * point(L, λ))
    end
    @test (X * L).w ≈ R * L.w
    @test dot((X * L).v, (X * L).w) ≈ 0 atol = 1e-13
    @test inv(X) * (X * L) ≈ L
    @test (X * X) * L ≈ X * (X * L)
    @test one(SE3) * L == L
  end
  a, b = line([1, 2, 3], [0.5, -1, 2]), line([-2, 0.5, 1], [1, 3, -0.7])
  @test distance(X * a, X * b) ≈ distance(a, b)
  @test side(X * a, X * b) ≈ side(a, b)

  # Upstream test_rmul, with its last expected value of the wrong sign corrected: the
  # direction [0, 0, -1] turned by π/2 about x is [0, 1, 0].
  L = from_points(Line3, [1, 2, 0], [1, 2, 10])
  shift(t) = SE3(SpatialMath.rt2tr([1 0 0; 0 1 0; 0 0 1], t))
  @test contains(shift([2, 0, 0]) * L, [3, 2, 0])
  @test contains(shift([0, 2, 0]) * L, [1, 4, 0])
  @test uw(SO3([1 0 0; 0 0 -1; 0 1 0]) * L) ≈ [0, 1, 0]
end

@testset "Line3 from a twist" begin
  twist(v, w) = Twist3{Float64}(SVector{6}([v; w]), SpatialMath.unchecked)
  p, w = [1, 2, 3], [0.5, -1, 2]
  for pitch in (0, 0.7, -3)
    L = Line3(twist(cross(p, w) + pitch * w, w))
    @test L ≈ line(p, w)
    @test contains(L, p)
  end
  @test_throws DomainError Line3(twist([1, 2, 3], [0, 0, 0]))
end

@testset "Plane3" begin
  π1 = Plane3([1, 2, -3, 4])
  @test π1 isa Plane3{Float64}
  @test π1 === Plane3(1, 2, -3, 4) === Plane3(π1)
  @test π1.n == [1, 2, -3]
  @test π1.d == 4
  @test vec(π1) == [1, 2, -3, 4]
  @test hash(π1) == hash(Plane3(1, 2, -3, 4.0f0))
  @test π1 ≈ Plane3(1, 2, -3, 4 + 1e-12)
  @test Plane3{BigFloat}(π1) == π1
  @test repr(π1) == "Plane3(1.0, 2.0, -3.0, 4.0)"
  @test_throws DomainError Plane3(0, 0, 0, 1)
  @test_throws DimensionMismatch Plane3([1, 2, 3])
end

@testset "Plane3 contains" begin
  for s in (1e-8, 1, 1e8)
    π1 = Plane3(s * [1, 2, -3, 4])
    @test contains(π1, [1, 2, 3])
    @test contains(π1, (-4, 0, 0))
    @test !contains(π1, [1, 2, 3.000001])
    @test distance(π1, [0, 0, 0]) ≈ 4 / sqrt(14)
  end
end

@testset "Plane3 constructors" begin
  # Reference values from spatialmath-python.
  @test from_points(Plane3, [1, 2, 3], [0, 1, -1], [2, 2, 5]) == Plane3(-2, -2, 1, 3)
  L = line([1, 2, 3], [0.5, -1, 2])
  @test from_line_point(Plane3, L, [4, 5, 6]) ≈ Plane3(-9, 4.5, 4.5, -13.5)
  M = line([1, 2, 3], [1, 1, 1])
  @test from_lines(Plane3, L, M) ≈ Plane3(-3, 1.5, 1.5, -4.5)

  @test from_point_normal(Plane3, (6, 0, 0), (1, 0, 0)) == Plane3(1, 0, 0, -6)
  onplane(π, L) = contains(π, pp(L)) && contains(π, point(L, 2))
  π1 = from_lines(Plane3, L, M)
  @test onplane(π1, L) && onplane(π1, M)
  N = line([4, 0, 1], -3 * [0.5, -1, 2])  # antiparallel to L
  π1 = from_lines(Plane3, L, N)
  @test onplane(π1, L) && onplane(π1, N)
  K = line([0, 0, 9], [1, 0, 0])  # skew to L
  π1 = from_lines(Plane3, L, K)
  @test onplane(π1, L)
  @test dot(π1.n, K.w) ≈ 0 atol = 1e-15

  @test_throws DomainError from_points(Plane3, [1, 2, 3], [2, 4, 6], [3, 6, 9])
  @test_throws DomainError from_points(Plane3, [1, 2, 3], [1, 2, 3], [3, 1, 9])
  @test_throws DomainError from_line_point(Plane3, L, [1, 2, 3])
  @test_throws DomainError from_lines(Plane3, L, L)
end

@testset "intersecting planes" begin
  xy, xz = Plane3(0, 0, 1, 0), Plane3(0, 1, 0, 0)
  @test vec(from_planes(Line3, xy, xz)) == [0, 0, 0, -1, 0, 0]
  # Reference value from spatialmath-python.
  π1, π2 = Plane3(1, 2, -3, 4), Plane3(0.5, 1, 1, -2)
  L = from_planes(Line3, π1, π2)
  @test vec(L) ≈ [-4, -8, 2, 5, -2.5, 0]
  @test all(contains(π, point(L, λ)) for π in (π1, π2), λ in (-1, 0, 5))
  @test_throws DomainError from_planes(Line3, xy, Plane3(0, 0, -2, 1))

  for p in ([0, 0, 0], [1, 2, 3], [-1.5, 2, 3.25]),
    N in ([1 0 0; 0 1 0; 0 0 1], [1 2 0; 0 1 3; 2 0 1]),
    s in ([1, 1, 1], [-2, 0.5, 3], [1e-8, 1e8, 1])

    planes = [from_point_normal(Plane3, p, s[i] * N[i, :]) for i = 1:3]
    @test intersection(planes...) ≈ p atol = 1e-12
    @test intersection(reverse(planes)...) ≈ p atol = 1e-12
  end
  for d in (0, 1)
    @test intersection(Plane3(1, 0, 0, 0), Plane3(1, 0, 0, d), xz) === nothing
  end
end

@testset "intersect_plane" begin
  L = from_points(Line3, [-1, 2, 3], [1, 2, 3])
  p, λ = intersect_plane(L, Plane3(1, 0, 0, -6))
  @test p ≈ [6, 2, 3]
  @test point(L, λ) ≈ p
  @test intersect_plane(L, Plane3(0, 0, 1, 0)) === nothing
  @test intersect_plane(L, Plane3(0, 0, 1, -3)) === nothing

  # Reference value from spatialmath-python.
  p, λ = intersect_plane(line([1, 2, 3], [0.5, -1, 2]), Plane3(1, 2, -3, 4))
  @test p ≈ [1, 2, 3]
  @test λ ≈ 1.9639610121239315
  for s in (1e-10, 1e10)
    r = intersect_plane(line([1, 2, 3], s * [0.5, -1, 2]), Plane3(s * [1, 2, -3, 4]))
    @test r.p ≈ [1, 2, 3]
  end
  # The Plücker matrix gives the same point.
  L, π1 = line([1, 2, 3], [0.5, -1, 2]), Plane3(1, 0.3, -3, 5)
  h = L * vec(π1)
  @test h[1:3] / h[4] ≈ intersect_plane(L, π1).p
end

@testset "intersect_volume" begin
  # Reference values from spatialmath-python.
  L = line([1, 2, 3], [0.5, -1, 2])
  p, λ = intersect_volume(L, [-5, 5, -6, 6, -7, 7])
  @test p[1] ≈ [-1, 6, -5]
  @test p[2] ≈ [2, 0, 7]
  @test all(λ .≈ (-7.201190377787748, 6.546536707079771))
  @test all(point(L, λ[i]) ≈ p[i] for i = 1:2)

  box = (0, 1, 0, 2, 0, 3)
  @test intersect_volume(line([5, 5, 5], [1, 0, 0]), box) === nothing
  @test intersect_volume(line([5, 0, 1], [1, 1, 0]), box) === nothing
  # Along an edge, within a face, through opposite corners, touching a corner.
  @test intersect_volume(line([0, 0, 9], [0, 0, -1]), box).p == ([0, 0, 3], [0, 0, 0])
  @test intersect_volume(line([0, 1, 1], [0, 1, 0]), box).p == ([0, 0, 1], [0, 2, 1])
  p = intersect_volume(line([-1, -2, -3], [1, 2, 3]), box).p
  @test p[1] ≈ [0, 0, 0] atol = 1e-14
  @test p[2] ≈ [1, 2, 3]
  p = intersect_volume(line([1, 2, 3], [1, -1, 0]), box).p
  @test p[1] ≈ p[2] ≈ [1, 2, 3]
  # A direction that is zero up to rounding does not cut the segment short.
  p = intersect_volume(line([0, 1, 1], [1e-17, 1, 0]), box).p
  @test p[1] ≈ [0, 0, 1] && p[2] ≈ [0, 2, 1]
  # A tiny box far from the principal point.
  p = intersect_volume(line([0, 0, 1], [1, 0, 0]), [1e6, 1e6 + 1, -1, 1, 0, 2]).p
  @test p[1] ≈ [1e6, 0, 1] && p[2] ≈ [1e6 + 1, 0, 1]

  @test_throws DomainError intersect_volume(L, [1, 0, 0, 1, 0, 1])
  @test_throws DomainError intersect_volume(L, [-Inf, 0, 0, 1, 0, 1])
  @test_throws DimensionMismatch intersect_volume(L, [0, 1])
end

@testset "Transformed plane" begin
  R = SpatialMath.Transforms3D.rpy2r(0.3, -0.8, 2.1)
  X = SE3(SpatialMath.rt2tr(R, [1.5, -2, 0.7]))
  π1 = Plane3(1, 2, -3, 4)
  for p in ([1, 2, 3], [-4, 0, 0], [0, -2, 0])
    @test contains(X * π1, X * p)
    @test contains(SO3(R) * π1, R * p)
  end
  @test inv(X) * (X * π1) ≈ π1
  L = line([1, 2, 3], [0.5, -1, 2])
  @test intersect_plane(X * L, X * π1).p ≈ X * intersect_plane(L, π1).p
end

@testset "number types and allocations" begin
  for T in (Float32, Float64, BigFloat)
    p, w, q, z = T.(SA[1, 2, 3]), T.(SA[1, -1, 2]), T.(SA[0, 1, 5]), T.(SA[1, 3, -1])
    a, b = @inferred(line(p, w)), line(q, z)
    X = SE3(SpatialMath.Transforms3D.trotx(T(0.3)))
    π1 = @inferred from_points(Plane3, p, q, z)
    @test eltype(a) == eltype(π1) == T
    @test @inferred(X * a) isa Line3{T}
    @test @inferred(X * π1) isa Plane3{T}
    @test eltype(@inferred(point(a, T(2)))) == T
    @test @inferred(distance(a, b)) isa T
    @test @inferred(closest_to_line(a, b)).d isa T
    @test @inferred(side(a, b)) isa T
    @test @inferred(from_lines(Plane3, a, b)) isa Plane3{T}
    @test @inferred(from_planes(Line3, π1, Plane3{T}(Plane3(1, 0, 0, 0)))) isa Line3{T}
    @test commonperp(a, b) isa Line3{T}
    @test intersect_plane(a, Plane3{T}(Plane3(1, 0, 0, 0))).lam isa T
    @test intersect_volume(a, T.(SA[-5, 5, -5, 5, -5, 5])).lam isa Tuple{T,T}
    @test contains(X * a, X * p)
  end
  a, b = line([1, 2, 3], [0.5, -1, 2]), line([-2, 0.5, 1], [1, 3, -0.7])
  X, bounds, π1 = one(SE3), SA[-5.0, 5, -5, 5, -5, 5], Plane3(1, 2, 3, 4)
  allocs(f::F, args...) where {F} = (f(args...); @allocated f(args...))
  @test allocs(*, X, a) == 0
  @test allocs(distance, a, b) == 0
  @test allocs(commonperp, a, b) == 0
  @test allocs(intersect_plane, a, π1) == 0
  @test allocs(intersect_volume, a, bounds) == 0
  @test allocs(contains, a, SA[1.0, 2, 3]) == 0
end
