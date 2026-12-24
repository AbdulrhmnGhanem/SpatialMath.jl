using Test
using SpatialMath.Geometry2D

@testset "LineSegment2" begin
  s = LineSegment2((0, 0), (4, 2))

  @testset "constructor" begin
    @test s.p1 == [0, 0] && s.p2 == [4, 2]
    @test LineSegment2([0, 0, 1], (8, 4, 2)) == s
    @test Line2(s) == join_points((0, 0), (4, 2))
    @test repr(s) == "LineSegment2((0.0, 0.0), (4.0, 2.0))"
    @test_throws DimensionMismatch LineSegment2((0, 0), 1)
  end

  @testset "distance and contains" begin
    @test contains(s, (2, 1)) && contains(s, (0, 0)) && contains(s, (4, 2))
    @test !contains(s, (6, 3)) && !contains(s, (2, 1.01))
    @test Geometry2D.distance(s, (7, 6)) ≈ 5
    @test Geometry2D.distance(s, (-3, -4)) ≈ 5
    @test Geometry2D.distance(s, (1, 3)) ≈ √5
    @test Geometry2D.distance(LineSegment2((1, 1), (1, 1)), (4, 5)) ≈ 5
  end

  @testset "with a line" begin
    l = join_points((0, 0), (2, 0))
    @test !intersect_segment(l, (2, 1), (2, 3))
    @test intersect_segment(l, (2, 1), (2, -1))
    @test intersect_segment(l, (2, 0), (2, 3))
    @test intersect_segment(l, (5, 0), (9, 0))
    @test Geometry2D.intersects(LineSegment2((2, 1), (2, -1)), l)
  end

  @testset "with a segment" begin
    hits(a, b) = Geometry2D.intersects(s, LineSegment2(a, b))
    @test hits((0, 2), (4, 0))
    @test hits((2, 1), (2, 5))  # end on the segment
    @test hits((4, 2), (5, 9))  # shared end
    @test hits((2, 1), (8, 4)) && hits((1, 0.5), (2, 1))  # overlapping
    @test !hits((6, 3), (8, 4))  # collinear but apart
    @test !hits((0, 1), (4, 3))  # parallel
    @test !hits((3, 0), (4, 1.9))
  end

  @testset "with a polygon" begin
    p = Polygon2([-1 1 1 -1; -1 -1 1 1])
    hits(a, b) = Geometry2D.intersects(p, LineSegment2(a, b))
    @test hits((0, 0), (0.5, 0.5))
    @test hits((-3, 0), (3, 0)) && hits((0, 0), (3, 0)) && hits((3, 0), (0, 0))
    @test !hits((2, 0), (3, 0))
  end
end
