# Cases of test_plane_contains.py, test_plane_line_point.py, test_geom2d.py and
# test_spatialvector.py of spatialmath-python that the other files don't have.
module TestUpstreamGeometry

using LinearAlgebra: cross, dot, issymmetric
using SpatialMath
using SpatialMath.Geometry2D: Ellipse, area, radii, theta
using Test

@testset "plane contains points" begin
  p, a, b = [2, 3, 4], [1, -1, 0], [0, 1, -1]
  n = cross(a, b)
  for scale in (1, -1, 2.5),
    π in (
      Plane3(scale * [n; -dot(n, p)]),
      from_point_normal(Plane3, p, scale * n),
      from_points(Plane3, p, p + scale * a, p + b),
    )

    @test all(q -> contains(π, q), (p, p + a, p + b))
    @test !contains(π, p + n)
    @test !contains(π, -p)
  end
  π = Plane3([1, 0, 0, -2])
  @test contains(π, [2 + 1e-10, 0, 0]; tol = 1e6)
  @test !contains(π, [2 + 1e-10, 0, 0])
  π = Plane3([0, 0, 1, 0])
  @test contains(π, [2, 3, 0])
  @test !contains(π, [2, 3, 1])
end

@testset "plane of a line and a point" begin
  for (p, w, q) in (
      ([1, 2, 3], [1, 0, 0], [1, 4, 3]),
      ([2, -1, 4], [1, 2, -1], [3, 2, 5]),
      ([0, 0, 0], [0, 0, 1], [2, 3, 4]),
    ),
    scale in (1, -2, 0.25)

    d = scale * w
    π = from_line_point(Plane3, from_point_direction(Line3, p, d), q)
    for x in (q, p, p + d, p - 3d)
      @test dot(π.n, x) + π.d ≈ 0 atol = 1e-12
    end
    @test π.n ≈ cross(d, q - p)
  end
end

@testset "ellipse turned by a right angle" begin
  e = Ellipse((1, 2); theta = π / 2)
  @test e.E ≈ [0.25 0; 0 1]
  @test theta(e) ≈ π / 2
  # upstream returns [2, 1], which with this angle is another ellipse
  @test radii(e) ≈ [1, 2]
  @test Ellipse(radii(e); theta = theta(e)) ≈ e
  @test area(e) ≈ 2π
end

@testset "spatial inertia" begin
  @test issymmetric(matrix(SpatialInertia(1, [1, 2, 3])))
  @test issymmetric(matrix(SpatialInertia(1, [1, 2, 3], ones(3, 3))))
  r = [1, 2, 3]
  @test SpatialInertia(1.1, r) + SpatialInertia(2.2, r) ≈ SpatialInertia(3.3, r)
end

end # module
