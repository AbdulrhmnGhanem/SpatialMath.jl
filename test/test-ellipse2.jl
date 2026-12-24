using Test
using LinearAlgebra
using SpatialMath.Geometry2D

@testset "Ellipse" begin
  @testset "constructor" begin
    E = [1 1; 1 3]
    e = Ellipse(E)
    @test e.E == E && e.centre == [0, 0]
    @test theta(e) ≈ 1.1780972450961724
    @test radii(e) ≈ [0.541196100146197, 1.3065629648763764]
    @test area(e) ≈ 2.221441469079183
    @test Ellipse(E; centre = [3, 4]).centre == [3, 4]

    e = Ellipse((1, 2))
    @test e.E ≈ [1 0; 0 0.25]
    @test radii(e) ≈ [1, 2]
    @test theta(e) == 0

    e = Ellipse((1, 2); theta = π / 2)
    @test e.E ≈ [0.25 0; 0 1]
    @test theta(e) ≈ π / 2
    @test Ellipse([1, 2]; theta = 90, unit = :deg) ≈ e
    @test theta(e; unit = :deg) ≈ 90

    e = Ellipse((1, 2); theta = 0.3, centre = (3, 4))
    @test e.E ≈ [
      0.9345008555911293 0.21174092752313822
      0.21174092752313822 0.3154991444088706
    ]
    @test startswith(repr(e), "Ellipse(radii=(")
  end

  @testset "invalid" begin
    @test_throws DimensionMismatch Ellipse(zeros(3, 3))
    @test_throws DimensionMismatch Ellipse((1, 2, 3))
    @test_throws DomainError Ellipse([1 1; 0 3])
    @test_throws DomainError Ellipse([1 2; 2 1])
    @test_throws DomainError Ellipse([-1 0; 0 -1])
    @test_throws DomainError Ellipse((1, 0))
    @test_throws ArgumentError Ellipse((1, 2); unit = :grad)
  end

  @testset "radii and theta rebuild the ellipse" begin
    for r in ((1, 2), (2, 1), (2, 2), (0.01, 10)), θ in (-π / 2, -1, 0, 0.3, 1.5, 3, 6)
      e = Ellipse(r; theta = θ, centre = (-1, 2))
      @test Ellipse(radii(e); theta = theta(e), centre = e.centre) ≈ e rtol = 1e-6
      @test area(e) ≈ π * r[1] * r[2] rtol = 1e-6
    end
  end

  @testset "polynomial" begin
    e = from_polynomial(Ellipse, [2, 3, 1, 0, 0, -1])
    @test e.E ≈ [2 0.5; 0.5 3]
    @test e.centre ≈ [0, 0]
    e = Ellipse((1, 2); theta = 0.3, centre = (3, 4))
    # Upstream's constant term is 18.54027627141741: it leaves out the -1.
    @test polynomial(e) ≈ [
      0.9345008555911293,
      0.3154991444088706,
      0.42348185504627645,
      -7.300932553731881,
      -3.7944387204097945,
      17.54027627141741,
    ]
    @test from_polynomial(Ellipse, polynomial(e)) ≈ e
    @test from_polynomial(Ellipse, 7 * polynomial(e)) ≈ e
    @test from_polynomial(Ellipse, -polynomial(e)) ≈ e
    @test from_polynomial(Ellipse, polynomial(e)[2:6] / polynomial(e)[1]) ≈ e

    e = from_polynomial(Ellipse, [2, 3, 1, 1, -2, -1]; point = (1, 1))
    @test e.E ≈ [0.359375 0.08984375; 0.08984375 0.5390625]
    @test e.centre ≈ [-0.34782608695652184, 0.3913043478260871]
    @test_throws DimensionMismatch from_polynomial(Ellipse, [1, 2, 3])
    # x² + y² + 1 = 0 has no solution.
    @test_throws DomainError from_polynomial(Ellipse, [1, 1, 0, 0, 0, 1])
  end

  @testset "from perimeter" begin
    for θ in (0, π / 4, 1.2), centre in ((0, 0), (3, 4), (1e4, -1e4))
      e = Ellipse((1, 2); theta = θ, centre)
      @test from_perimeter(Ellipse, points(e)) ≈ e rtol = 1e-6
      @test from_perimeter(Ellipse, points(e; resolution = 5)) ≈ e rtol = 1e-6
    end
    @test_throws DimensionMismatch from_perimeter(Ellipse, zeros(2, 4))
  end

  @testset "from points" begin
    e = from_points(Ellipse, [0 1 2 3 1; 0 2 1 3 1])
    @test e.E ≈ [
      0.6914893617021277 -0.5585106382978723
      -0.5585106382978723 0.6914893617021277
    ]
    @test e.centre ≈ [1.4, 1.4]

    ref = Ellipse((1, 2); theta = π / 2, centre = (3, 4))
    grid = reduce(hcat, [[x, y] for x = 1:0.05:6 for y = 1:0.05:6])
    e = from_points(Ellipse, grid[:, contains(ref, grid)])
    @test radii(e) ≈ radii(ref) rtol = 0.02
    @test e.centre ≈ ref.centre rtol = 0.02
    @test abs(theta(e)) ≈ π / 2 rtol = 0.02
  end

  @testset "contains" begin
    e = Ellipse((1, 2))
    @test all(p -> contains(e, p), ((0, 0), (1, 0), (-1, 0), (0, 2), (0, -2)))
    @test !any(p -> contains(e, p), ((1.1, 0), (-1.1, 0), (0, 2.1), (0, -2.1)))
    @test contains(e, [0 3; 0 3]) == [true, false]
    e = Ellipse((1, 2); centre = (5, 5))
    p = [5.0 0.0; 5.0 0.0]
    @test contains(e, p) == [true, false]
    @test p == [5 0; 5 0]
  end

  @testset "points and polygon" begin
    e = Ellipse((1, 2); theta = 0.3, centre = (3, 4))
    @test points(e; resolution = 5)' ≈ [
      4.08733219254516 3.7176787633024824
      3.0675006741777464 5.731813121775404
      1.9543855183602192 5.3526406081177775
      2.2862740370397656 3.10416474860471
      3.6045075778771074 2.093702758199626
    ]
    @test size(points(e)) == (2, 20)
    @test all(x -> dot(x - e.centre, e.E, x - e.centre) ≈ 1, eachcol(points(e)))
    p = polygon(e; resolution = 5)
    @test string(p) == "Polygon2 with 5 vertices"
    @test vertices(p) ≈ points(e; resolution = 4)
    @test length(polygon(e)) == 9
    @test area(polygon(e; resolution = 1001)) ≈ area(e) rtol = 1e-4
    @test centroid(polygon(e)) ≈ e.centre
  end

  @testset "element types" begin
    e = Ellipse((big"1", 2); theta = big"0.3", centre = (3, 4))
    @test e isa Ellipse{BigFloat}
    @test eltype(points(e)) == BigFloat
    @test Ellipse((1.0f0, 2.0f0); theta = 0.3f0) isa Ellipse{Float32}
    @test @inferred(radii(Ellipse([1 1; 1 3]))) isa AbstractVector{Float64}
  end
end
