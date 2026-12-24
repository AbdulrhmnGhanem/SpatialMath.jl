using SpatialMath
using SpatialMath.Geometry2D

@testset "move a polygon by a pose" begin
  p = Polygon2([(0, 0), (2, 0), (0, 1)])
  X = SE2([0 -1 3; 1 0 4; 0 0 1])
  @test vertices(X * p) ≈ [3 3 2; 4 6 4]
  @test vertices(Geometry2D.transform(p, X)) ≈ vertices(X * p)
  @test area(X * p) ≈ area(p)
end
