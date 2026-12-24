using Test
using SpatialMath.Geometry2D
using LinearAlgebra

@testset "Polygon2" begin
  @testset "constructor" begin
    p = Polygon2([(1, 2), (3, 2), (2, 4)])
    @test p isa Polygon2
    @test length(p) == 3
    @test string(p) == "Polygon2 with 4 vertices"
    @test vertices(p) ≈ [1 3 2; 2 2 4]
    @test vertices(p, unique = false) ≈ [1 3 2 1; 2 2 4 2]
  end

  @testset "physical" begin
    p = Polygon2([-1 1 1 -1; -1 -1 1 1])

    @test area(p) ≈ 4
    @test moment(p, 0, 0) ≈ 4
    @test moment(p, 1, 0) ≈ 0
    @test moment(p, 0, 1) ≈ 0
    @test centroid(p) ≈ [0, 0]

    @test radius(p) ≈ √2
    @test bbox(p) ≈ [-1, -1, 1, 1]
  end

  @testset "contains" begin
    p = Polygon2([-1 1 1 -1; -1 -1 1 1])

    @test Geometry2D.contains(p, [0, 0], radius = 1e-6)
    @test Geometry2D.contains(p, [1, 0], radius = 1e-6)
    @test Geometry2D.contains(p, [-1, 0], radius = 1e-6)
    @test Geometry2D.contains(p, [0, 1], radius = 1e-6)
    @test Geometry2D.contains(p, [0, -1], radius = 1e-6)

    @test !Geometry2D.contains(p, [0, 1.1], radius = 1e-6)
    @test !Geometry2D.contains(p, [0, -1.1], radius = 1e-6)
    @test !Geometry2D.contains(p, [1.1, 0], radius = 1e-6)
    @test !Geometry2D.contains(p, [-1.1, 0], radius = 1e-6)
  end

  @testset "edges" begin
    p = Polygon2([(1, 2), (3, 2), (2, 4)])
    e = collect(edges(p))

    @test e[1] == ((1, 2), (3, 2))
    @test e[2] == ((3, 2), (2, 4))
    @test e[3] == ((2, 4), (1, 2))
  end

  @testset "constructor conversions" begin
    p = Polygon2([1 3 2; 2 2 4])
    @test Polygon2(view([1 3 2 9; 2 2 4 9], :, 1:3)) == p
    @test Polygon2(transpose([1 2; 3 2; 2 4])) == p
    @test Polygon2([[1, 2], [3, 2], [2, 4]]) == p
    @test Polygon2([1 3 2 1; 2 2 4 2]; close = false) == p
    @test hash(Polygon2([1.0 3 2; 2 2 4])) == hash(p)
    @test eltype(vertices(Polygon2([(1, 2.5), (3, 2), (2, 4)]))) == Float64
    @test_throws DimensionMismatch Polygon2([1 2; 3 2; 2 4])
    @test_throws DimensionMismatch Polygon2([(1, 2, 3), (3, 2, 1)])
    @test_throws DimensionMismatch Polygon2(zeros(2, 0))
    @test_throws ArgumentError Polygon2([1 3 2; 2 2 4]; close = false)
  end

  @testset "moments" begin
    # Golden values from spatialmath-python.
    p = Polygon2([(1, 2), (3, 2), (2, 4)])
    @test moment(p, 2, 1) ≈ 22.133333333333333
    @test moment(p, 3, 2) ≈ 129.0666666666667
    @test centroid(p) ≈ [2, 8 / 3]
    @test radius(p) ≈ 4 / 3
    @test bbox(p) == [1, 2, 3, 4]
    clockwise = Polygon2([(2, 4), (3, 2), (1, 2)])
    @test moment(clockwise, 0, 0) ≈ -2
    @test area(clockwise) ≈ 2
    @test centroid(clockwise) ≈ centroid(p)
    @test @inferred(moment(p, 2, 1)) isa Float64
    @test moment(Polygon2(BigFloat[0 1 0; 0 0 1]), 1, 1) ≈ big(1) / 24
    @test_throws DomainError moment(p, -1, 0)
  end

  @testset "contains many" begin
    ccw = Polygon2([-1 1 1 -1; -1 -1 1 1])
    cw = Polygon2([-1 1 1 -1; 1 1 -1 -1])
    for p in (ccw, cw)
      @test contains(p, [0 0.95 1.05 3; 0 0 0 0]) == [true, true, false, false]
      @test contains(p, [0 0.95 1.05 3; 0 0 0 0]; radius = 0.1) == [true, true, true, false]
      @test contains(p, [0 0.95 1.05 3; 0 0 0 0]; radius = -0.1) ==
            [true, false, false, false]
      @test contains(p, (0, 0.5)) && !contains(p, (0, 1.5))
    end
    notched = Polygon2([(0, 0), (4, 0), (4, 4), (2, 1), (0, 4)])
    @test !contains(notched, (2, 2)) && contains(notched, (2, 0.5))
  end

  @testset "intersect line" begin
    p = Polygon2([-1 1 1 -1; -1 -1 1 1])
    hit = join_points((-10, 0), (10, 0))
    miss = join_points((-10, 1.1), (10, 1.1))
    @test Geometry2D.intersect_line(p, hit)
    @test !Geometry2D.intersect_line(p, miss)
    @test Geometry2D.intersect(p, hit) && Geometry2D.intersect(hit, p)
    @test Geometry2D.intersect_line(p, join_points((-10, 1), (10, 1)))  # along an edge
    @test Geometry2D.intersect_line(p, join_points((0, 2), (2, 0)))  # through a corner
    @test Geometry2D.intersect(p, [miss, hit])
    @test !Geometry2D.intersect(p, [miss, miss])
  end

  @testset "missing" begin
    "FIXME: Polygon2 missing methods"
    p = Polygon2([(1, 2), (3, 2), (2, 4)])
    @test_broken Geometry2D.transform(p)
    @test_broken Geometry2D.intersect(p)
    @test_broken Geometry2D.intersect_linet(p, Line2([1, 2]))
  end
end
