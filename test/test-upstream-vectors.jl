# Cases of tests/base/test_vectors.py and test_velocity.py of spatialmath-python that the
# other files don't have.
module TestUpstreamVectors

using LinearAlgebra: I, cross, dot, norm, normalize
using SpatialMath.Numeric: numhess, numjac
using SpatialMath.Transforms3D
using SpatialMath.Vectors
using Test

@testset "norms and unit vectors" begin
  @test normsq([0, 0, 0]) == 0
  @test normsq([1, 2, 3]) == normsq((1, 2, 3)) == 14
  for v in ([1, 0, 0], (0, 1, 0), [0, 0, 1])
    @test collect(unitvec(v)) == collect(v)
    @test collect(unitvec(9 .* v)) == collect(v)
    @test isunitvec(v)
    @test !isunitvec(9 .* v)
  end
  @test_throws DomainError unitvec([0, 0, 0])
  @test_throws DomainError unitvec([0])
  @test isunitvec([1]) && isunitvec([-1])
  @test !isunitvec([2]) && !isunitvec([-2])
  e = Matrix(I, 3, 3)
  @test all(i -> cross(e[:, i], e[:, mod1(i + 1, 3)]) == e[:, mod1(i + 2, 3)], 1:3)
  @test iszerovec([0]) && iszerovec([0, 0]) && iszerovec([0, 0, 0])
  @test !iszerovec([1]) && !iszerovec([0, 1]) && !iszerovec([0, 1, 0])
end

@testset "projection on vectors of any length" begin
  for k in (1, 2, -3, 1e-200, 1e200)
    @test project([3, 1, 4], [k, k, 0]) ≈ [2, 2, 0]
  end
  @test orthogonalize([3, 1, 4], [2, 2, 0]; normalize = false) ≈ [1, -1, 4]
  @test orthogonalize([3, 1, 4], [2, 2, 0]) ≈ normalize([1, -1, 4])
  @test project([1, 2, 3], [0, 0, 0]) == [0, 0, 0]
end

@testset "unit twists" begin
  for (S, U, n) in (
    ([0, 0, 0, 1, 0, 0], [0, 0, 0, 1, 0, 0], 1),
    ([0, 0, 0, 0, 2, 0], [0, 0, 0, 0, 1, 0], 2),
    ([0, 0, 0, 0, 0, -3], [0, 0, 0, 0, 0, -1], 3),
    ([1, 0, 0, 1, 0, 0], [1, 0, 0, 1, 0, 0], 1),
    ([1, 0, 0, 0, 2, 0], [0.5, 0, 0, 0, 1, 0], 2),
    ([1, 0, 0, 0, 0, -2], [0.5, 0, 0, 0, 0, -1], 2),
    ([1, 0, 0, 0, 0, 0], [1, 0, 0, 0, 0, 0], 1),
    ([0, 2, 0, 0, 0, 0], [0, 1, 0, 0, 0, 0], 2),
    ([0, 0, -2, 0, 0, 0], [0, 0, -1, 0, 0, 0], 2),
  )
    @test unittwist(S) == U
    @test unittwist_norm(S) == (U, n)
    @test isunittwist(S) == (n == 1)
  end
  for (S, U, n) in (
    ([1, 0, 0], [1, 0, 0], 1),
    ([0, 2, 0], [0, 1, 0], 2),
    ([0, 0, -3], [0, 0, -1], 3),
    ([2, 0, -2], [1, 0, -1], 2),
  )
    @test unittwist2(S) == U
    @test unittwist2_norm(S) == (U, n)
    @test isunittwist2(S) == (n == 1)
  end
  @test isunittwist([1, 2, 3, 1, 0, 0]) && !isunittwist([1, 2, 3, 1, 0, 1])
  @test isunittwist2([1, 2, 1]) && !isunittwist2([1, 2, 3])
end

@testset "numerical Jacobians and Hessians" begin
  @test numjac(((x, y),) -> [x, x^2, x * y^2], [2, 3]) ≈ [1 0; 4 0; 9 12] rtol = 1e-7
  for (R, axis, θ) in ((rotx, 1, 0), (rotx, 1, π / 2), (roty, 2, 0), (rotz, 3, 0))
    @test numjac(x -> R(x[1]), [θ]; SO = 3) ≈ I(3)[:, axis] atol = 1e-8
  end
  rate = [2, -3, 4]
  for (representation, Γ) in (
    ("eul", [0.1, 0.2, 0.3]),
    ("rpy/xyz", [0.1, 0.2, 0.3]),
    ("rpy/zyx", [0.1, 0.2, 0.3]),
    ("exp", normalize([0.1, 0.2, 0.3])),
  )
    H = numhess(g -> rotvelxform(g; representation, inverse = true), Γ)
    @test sum(rate .* eachslice(H; dims = 1)) ≈
          rotvelxform_inv_dot(Γ, rate; representation) atol = 1e-4
  end
end

end # module
