using Test
using SpatialMath.Geometry2D

@testset "Line2" begin
  @testset "constructor" begin
    l = Line2([1, 2, 3])
    @test repr(l) == "Line2(1, 2, 3)"

    l = join_points([0, 0], [1, 2])
    @test vec(l) == [-2, 1, 0]

    l = general_line(2, 1)
    @test vec(l) == [2, -1, 1]
  end

  @testset "contains" begin
    l = join_points([0, 0], [1, 2])
    @test Geometry2D.contains(l, [0, 0])
    @test Geometry2D.contains(l, [1, 2])
    @test Geometry2D.contains(l, [2, 4])
    @test !Geometry2D.contains(l, [1, 1])
  end

  @testset "intersection" begin
    l1 = join_points([0, 0], [2, 0])  # x-axis
    l2 = join_points([0, 1], [2, 1])  # y = 1
    @test !Geometry2D.intersect(l1, l2)

    l2 = join_points([2, 1], [2, -1])  # x = 2
    @test Geometry2D.intersect(l1, l2)
  end

  @testset "constructor conversions" begin
    @test Line2(1, 2.0, 3) === Line2(1.0, 2.0, 3.0)
    @test Line2((1, 2, 3)) === Line2(1, 2, 3)
    @test Line2(Line2(1, 2, 3)) === Line2(1, 2, 3)
    @test_throws DimensionMismatch Line2([1, 2])
    @test_throws DimensionMismatch Line2([1])
    @test_throws BoundsError Line2(1, 2, 3)[4]
    @test join_points((0, 0), (1, 2)) === Line2(-2, 1, 0)
    @test join_points([0, 0, 1], (2, 4, 2)) == [-4, 2, 0]
    @test_throws DimensionMismatch join_points([0], [1, 2])
  end

  @testset "general" begin
    @test all(general(general_line(2, 1)) .≈ (2, 1))
    @test all(general(join_points((0, 1), (2, 2))) .≈ (0.5, 1))
    @test isinf(general(join_points((2, 0), (2, 1)))[1])
  end

  @testset "contains within rounding" begin
    # Base.contains is extended, so the name works unqualified.
    @test contains(general_line(0.1, 0.2), (3, 0.1 * 3 + 0.2))
    p1, p2 = (0.1, 0.2), (1000.3, 7.7)
    for k in (1e-9, 1, 1e9)
      l = Line2(k * join_points(p1, p2))
      @test contains(l, p1) && contains(l, p2)
      @test contains(l, (1000.3, 7.7, 1))
      @test !contains(l, (1000.3, 7.7 + 1e-9))
    end
    @test contains(general_line(big"0.1", 0), (3, big"0.3"))
    @test !contains(general_line(big"0.1", 0), (3, 0.3))
    @test !contains(general_line(0.0, 0.0), (1, 1e-3))
    @test contains(general_line(0.0, 0.0), (1, 1e-3); tol = 1e13)
    @test contains("base still works", "still")
  end

  @testset "parallel within rounding" begin
    l = join_points((0.1, 0.2), (0.4, 0.9))
    for k in (1e-9, 1, 1e9)
      @test !Geometry2D.intersects(l, Line2(k * l.a, k * l.b, 5))
      @test Geometry2D.intersects(l, Line2(k * l.a, 1.001k * l.b, 5))
    end
    @test Base.intersect([1, 2], [2, 3]) == [2]
  end

  @testset "distance" begin
    l = join_points((0, 0), (2, 0))
    @test Geometry2D.distance(l, (5, 3)) ≈ 3
    @test Geometry2D.distance(l, (10, -6, 2)) ≈ 3
    @test Geometry2D.distance(general_line(1, 0), (1, 0)) ≈ √2 / 2
    @test Geometry2D.distance(l, join_points((0, 1), (2, 1))) ≈ 1
    @test Geometry2D.distance(l, join_points((2, 1), (0, 1))) ≈ 1
    @test Geometry2D.distance(l, Line2(0, -5, 10)) ≈ 2
    @test Geometry2D.distance(l, general_line(1, 7)) == 0
  end

  @testset "normalize and signed distance" begin
    p1, p2 = (1, 2), (4, 6)
    l = join_points(p1, p2)
    n = Geometry2D.LinearAlgebra.normalize(l)
    @test n isa Line2{Float64}
    @test n ≈ [-0.8, 0.6, -0.4]
    @test hypot(n.a, n.b) ≈ 1
    @test contains(n, p1) && contains(n, p2)

    left, right = (-3, 5), (5, -1)
    @test signed_distance(l, left) ≈ 5
    @test signed_distance(l, right) ≈ -5
    @test signed_distance(l, (-6, 10, 2)) ≈ 5
    @test signed_distance(l, (6, -10, -2)) ≈ 5
    @test signed_distance(join_points(p2, p1), left) ≈ -5
    @test signed_distance(l, p1) ≈ 0 atol = 1e-15
    for p in (left, right)
      @test sum(n .* (p..., 1)) ≈ signed_distance(l, p)
      @test Geometry2D.distance(l, p) ≈ 5
    end
  end

  @testset "line at infinity" begin
    l = Line2(0, 0, 1)
    @test_throws DomainError Geometry2D.LinearAlgebra.normalize(l)
    @test_throws DomainError signed_distance(l, (1, 2))
    @test_throws DomainError Geometry2D.distance(l, (1, 2))
    @test_throws DomainError Geometry2D.distance(l, general_line(1, 2))
    @test_throws DomainError signed_distance(join_points((1, 2), (1, 2)), (3, 4))
  end
end

@testset "Line through close points far from the origin" begin
  for (p, q) in (
    ((527.1896010999657, 889.3246038697026), (526.145097672522, 888.8983970608861)),
    ((593.7182428562712, 324.25981561489675), (593.7182411901226, 324.25981634486794)),
    ((5e5 + 0.1, 4e6 + 0.3), (5e5 + 0.4, 4e6 + 0.7)),
  )
    l = join_points(p, q)
    @test contains(l, p)
    @test contains(l, q)
    @test l ≈ join_points((p..., 1), (q..., 1))
  end
end
