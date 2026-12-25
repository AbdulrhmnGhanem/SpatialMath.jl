# Symbolic numbers go through all functions without branches, and exponentials.
using LinearAlgebra, StaticArrays
using Symbolics: Symbolics, @variables, Num, simplify, substitute
using SpatialMath.Transforms3D, SpatialMath.Transforms2D, SpatialMath.TransformsND

_elements(x::Number) = [x]
_elements(x::AbstractArray) = collect(vec(x))
_elements(x::Tuple) = reduce(vcat, map(_elements, collect(x)))
_elements(X::AbstractPose) = collect(vec(matrix(X)))
_elements(x) = collect(vec(x))

@testset "symbolic" begin
  @variables θ φ ψ x y z
  sym = (θ, φ, ψ, x, y, z)
  num = (0.3, -0.5, 0.7, 1.5, -2.0, 0.5)
  value(e) = Float64(Symbolics.value(substitute(Num(e), Dict(sym .=> num))))
  # The symbolic result with numbers put in is the numeric result.
  agrees(f) = value.(_elements(f(sym...))) ≈ _elements(f(num...))
  is(a, b) = all(iszero, simplify.(a .- b; expand = true))

  s, c = sin(θ), cos(θ)
  @test isequal(rotx(θ), [1 0 0; 0 c -s; 0 s c])
  @test isequal(rot2(θ), [c -s; s c])
  @test isequal(transl(x, y, z), [1 0 0 x; 0 1 0 y; 0 0 1 z; 0 0 0 1])
  @test isequal(skew((x, y, z)), [0 -z y; z 0 -x; -y x 0])
  @test isequal(r2t(rotx(θ))[1:3, 1:3], rotx(θ))
  @test isequal(simplify(det(rotx(θ))), 1)
  @test is(matrix(inv(Rx(SE3, θ)) * Rx(SE3, θ)), one(SMatrix{4,4,Int}))

  @test agrees((θ, _...) -> (roty(θ; unit = :deg), trotz(θ), rot2(θ; unit = :deg)))
  for order in (:zyx, :xyz, :yxz)
    @test agrees((θ, φ, ψ, _...) -> (rpy2r(θ, φ, ψ; order), rpy2jac((θ, φ, ψ); order)))
  end
  @test agrees((θ, φ, ψ, _...) -> (eul2tr(θ, φ, ψ), eul2jac((θ, φ, ψ))))
  @test agrees((θ, φ, ψ, x, y, z) -> skewa((x, y, z, θ, φ, ψ)))
  X(θ, φ, ψ, x, y, z) = Trans(SE3, x, y, z) * from_rpy(SE3, θ, φ, ψ)
  for f in (X, inv ∘ X, (v...) -> X(v...)^-2, (v...) -> X(v...) * (1, 2, 3), Ad ∘ X)
    @test agrees(f)
  end
  @test agrees((θ, φ, ψ, x, y, z) -> inv(SE2(x, y, θ)) * SE2(y, x, φ))
  @test agrees((θ, φ, _...) -> SO3(Rx(UnitQuaternion, θ) * Ry(UnitQuaternion, φ)))

  # exponentials
  @test is(trexp([0, 0, 1], θ), rotz(θ))
  @test is(angvec2r(θ, [2, 0, 0]), rotx(θ))
  @test is(trexp([0, 0, 1, 0, 0, 0], θ), transl(0, 0, θ))
  @test is(trexp([2, -1, 0, 0, 0, 1], θ)[1:2, 4], [2s + 1 - c, 2 * (1 - c) - s])
  @test agrees((θ, _...) -> (trexp([1, 2, 3, 0, 0.6, 0.8], θ), trexp2([1, 2, 1], θ)))
  @test agrees((θ, _...) -> exp(unit_revolute(Twist3, (0, 0, 1), (1, 2, 3)), θ))
  @test agrees((θ, _...) -> exp(unit_prismatic(Twist3, (0, 0, 1)), θ))
  @test agrees((θ, _...) -> exp(unit_prismatic(Twist2, (0, 1)), θ))
  @test agrees((θ, φ, ψ, x, y, z) -> exp(Twist3((x, y, z, θ, φ, ψ))))
  @test agrees((θ, φ, ψ, _...) -> from_eulervec(UnitQuaternion, (θ, φ, ψ)))
end
