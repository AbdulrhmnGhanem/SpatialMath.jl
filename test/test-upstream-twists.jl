# Cases of the test_twist*.py files of spatialmath-python that the other files don't have.
module TestUpstreamTwists

using LinearAlgebra: I, cross, dot, norm
using Random: MersenneTwister
using SpatialMath
using SpatialMath.TransformsND: skew, skewa, vexa
using Test

expm(S, θ = 1) = exp(θ * Matrix(matrix(S)))

@testset "pole does not depend on speed" for speed in (-2, -0.3, 0.3, 1, 2)
  S = Twist2(speed * [-2, -3, 1])
  @test pole(S) ≈ [3, -2]
  @test expm(S, 0.7) * [pole(S); 1] ≈ [3, -2, 1]
  for h in (0, 0.4)
    axis = [1, 2, -2] / 3
    center = [3, -2, 1] - dot([3, -2, 1], axis) * axis
    ω = speed * axis
    S = Twist3(-cross(ω, center) + h * ω, ω)
    @test pole(S) ≈ center
    @test (expm(S, 0.7)*[pole(S); 1])[1:3] ≈ center + 0.7h * ω
    @test pitch(S) ≈ h atol = 1e-14
  end
end

@testset "sequences of twists" for seq in (
  Twist2.([[1, 0, 0], [0, 0, 1], [1, 2, 3]]),
  Twist3.([[1, 0, 0, 0, 0, 0], [0, 0, 0, 0, 0, 1], [1, 2, 3, 0.1, 0.2, 0.3]]),
)
  @test isprismatic.(seq) == [true, false, false]
  # upstream takes the last planar twist as not revolute because its pole isn't the origin
  @test isrevolute.(seq) == [false, true, seq[3] isa Twist2]
  @test vec.(2 .* seq) == vec.(seq .* 2) == 2 .* vec.(seq)
  @test matrix.(exp.(seq)) ≈ expm.(seq)
  for θ in (0, -0.4, [0.2, -0.7, 1.1])
    @test matrix.(exp.(seq, θ)) ≈ expm.(seq, θ)
  end
  @test matrix.(exp.(seq[3], [15, -30]; unit = :deg)) ≈ expm.(seq[3], deg2rad.([15, -30]))
  @test matrix.(exp.(seq[2:3], 30; unit = :deg)) ≈ expm.(seq[2:3], π / 6)
  @test_throws ArgumentError exp.(seq, 30; unit = :deg) # upstream prints a warning
  @test_throws DimensionMismatch exp.(seq, [0.1, 0.2])
end

@testset "twists of poses" begin
  for (X, S) in (
    (one(SE3), zeros(6)),
    (Rx(SE3, π / 2), [0, 0, 0, π / 2, 0, 0]),
    (Ry(SE3, π / 2), [0, 0, 0, 0, π / 2, 0]),
    (Rz(SE3, π / 2), [0, 0, 0, 0, 0, π / 2]),
    (SE3(1, 2, 3), [1, 2, 3, 0, 0, 0]),
    (SE3(1, 2, 3) * Ry(SE3, π / 2), [-π / 2, 2, π, 0, π / 2, 0]),
  )
    @test vec(Twist3(X)) ≈ S atol = 1e-14
    @test exp(Twist3(X)) ≈ X
  end
  for (X, S) in (
    (one(SE2), zeros(3)),
    (SE2(0, 0, π / 2), [0, 0, π / 2]),
    (SE2(1, 2, 0), [1, 2, 0]),
    (SE2(1, 2, π / 2), [3π / 4, π / 4, π / 2]),
  )
    @test vec(Twist2(X)) ≈ S atol = 1e-14
    @test exp(Twist2(X)) ≈ X
  end
end

@testset "exponential of unit twists" begin
  for (a, R) in (([1, 0, 0], Rx), ([0, 1, 0], Ry), ([0, 0, 1], Rz))
    @test exp(unit_revolute(Twist3, a, [0, 0, 0]), π / 2) ≈ R(SE3, π / 2)
  end
  for (q, X) in (
    ([0, 0], SE2(0, 0, π / 2)),
    ([1, 0], SE2(1, -1, π / 2)),
    ([1, 2], SE2(3, 1, π / 2)),
  )
    @test exp(unit_revolute(Twist2, q), π / 2) ≈ X
  end
  @test pitch(unit_revolute(Twist3, [0, 0, 1], [0, 0, 0]; pitch = 3)) == 3
  @test pitch(Twist3([0, 0, 4], [0, 0, 2])) == 2
end

@testset "products of twists" for (X, Y) in (
  (SE3(1, 2, 3) * Rx(SE3, π / 2), SE3(4, 5, -6) * Ry(SE3, -π / 2)),
  (SE2(1, 2, π / 2), SE2(4, 5, -π / 4)),
)
  P = X isa SE3 ? Twist3 : Twist2
  @test exp(P(X) * P(Y)) ≈ X * Y
  @test exp(P(Y) * P(X)) ≈ Y * X
  @test exp(prod([P(X), P(Y)])) ≈ X * Y
end

@testset "adjoints" begin
  R = rotation(Rx(SO3, 0.4))
  O = zeros(3, 3)
  @test Ad(Twist3(Rx(SE3, 0.4))) ≈ [R O; O R]
  @test Ad(Twist3(SE3(1, 2, 3))) ≈ [I(3) skew([1, 2, 3]); O I(3)]
  rng = MersenneTwister(7)
  for (P, n) in ((Twist2, 3), (Twist3, 6))
    a, b = randn(rng, n), randn(rng, n)
    A, B = skewa(a), skewa(b)
    @test ad(P(a)) * b ≈ vexa(A * B - B * A)
    @test ad(P(a)) * a ≈ zeros(n) atol = 1e-14
    @test ad(P(a)) * b ≈ -ad(P(b)) * a
    @test Ad(P(a)) ≈ exp(Matrix(ad(P(a)))) ≈ Ad(exp(P(a)))
  end
  a, X = randn(rng, 3), SE2(1.5, -0.7, 0.9)
  @test Ad(X) * a ≈ vexa(matrix(X) * skewa(a) * matrix(inv(X)))
end

@testset "random twists in a box" begin
  rng = MersenneTwister(0)
  box = (xrange = (0, 1), yrange = (-3, -2), zrange = (5, 6))
  t = [translation(exp(rand(rng, Twist3; box...))) for _ in 1:200]
  @test all(p -> 0 ≤ p[1] ≤ 1 && -3 ≤ p[2] ≤ -2 && 5 ≤ p[3] ≤ 6, t)
end

end # module
