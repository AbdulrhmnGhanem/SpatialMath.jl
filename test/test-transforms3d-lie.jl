module TestTransforms3DLie

using LinearAlgebra: LinearAlgebra, I, cross, det, dot, norm, normalize
using StaticArrays: SA, SMatrix, SVector
using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using Test

# Rotations built here, independently of the functions under test
Rx(a) = [1 0 0; 0 cos(a) -sin(a); 0 sin(a) cos(a)]
Ry(a) = [cos(a) 0 sin(a); 0 1 0; -sin(a) 0 cos(a)]
Rz(a) = [cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1]
hom(R, t = zeros(3)) = [R t; 0 0 0 1]
rpy(g, order) =
  order === :zyx ? Rz(g[3]) * Ry(g[2]) * Rx(g[1]) :
  order === :xyz ? Rx(g[3]) * Ry(g[2]) * Rz(g[1]) : Ry(g[3]) * Rx(g[2]) * Rz(g[1])
eul(g) = Rz(g[1]) * Ry(g[2]) * Rz(g[3])
maxerr(A, B) = maximum(abs, A - B)

# Minimal forward-mode dual number, to test derivatives without another dependency
struct Dual <: Real
  v::Float64
  d::Float64
end
Dual(x::Real) = Dual(x, 0)
Dual(x::Dual) = x
Base.promote_rule(::Type{Dual}, ::Type{<:Real}) = Dual
Base.float(x::Dual) = x
Base.eps(::Type{Dual}) = eps(Float64)
for op in (:<, :<=, :isless, :(==))
  @eval Base.$op(a::Dual, b::Dual) = $op(a.v, b.v)
end
Base.:+(a::Dual, b::Dual) = Dual(a.v + b.v, a.d + b.d)
Base.:-(a::Dual, b::Dual) = Dual(a.v - b.v, a.d - b.d)
Base.:-(a::Dual) = Dual(-a.v, -a.d)
Base.:*(a::Dual, b::Dual) = Dual(a.v * b.v, a.d * b.v + a.v * b.d)
Base.:/(a::Dual, b::Dual) = Dual(a.v / b.v, (a.d - a.v / b.v * b.d) / b.v)
Base.isfinite(a::Dual) = isfinite(a.v)
Base.abs(a::Dual) = signbit(a.v) ? -a : a
Base.abs2(a::Dual) = a * a
Base.sqrt(a::Dual) = Dual(sqrt(a.v), a.d / (2 * sqrt(a.v)))
Base.sin(a::Dual) = Dual(sin(a.v), cos(a.v) * a.d)
Base.cos(a::Dual) = Dual(cos(a.v), -sin(a.v) * a.d)
Base.cot(a::Dual) = Dual(cot(a.v), -csc(a.v)^2 * a.d)
Base.atan(a::Dual, b::Dual) =
  Dual(atan(a.v, b.v), (a.d * b.v - a.v * b.d) / (a.v^2 + b.v^2))
"Value and derivative of f at x in the direction d"
function jvp(f, x, d)
  y = f(Dual.(float.(x), d))
  return map(e -> Dual(e).v, y), map(e -> Dual(e).d, y)
end

const AXES = [
  SA[1.0, 0, 0], SA[0, 1.0, 0], SA[0, 0, 1.0], SA[-1.0, 0, 0], SA[0, 0, -1.0],
  normalize(SA[1.0, 2, 3]), normalize(SA[-3.0, 0.1, 2]), normalize(SA[1.0, -1, 0]),
  normalize(SA[-1.0, -1, -1]), normalize(SA[1e-5, 1, -1e-3]),
]
const ANGLES = [
  1e-300, 1e-160, 1e-12, 1e-10, 1e-8, 1e-7, 1e-4, 0.01, 0.5, 1, 1.5, π / 2, 1.6, 1.9999, 2,
  2.0001, 2.5, 3, 3.14, π - 1e-4, π - 1e-7, π - 1e-9, π - 1e-12,
]

@testset "rodrigues" begin
  @test rodrigues([0, 0, 0]) == I
  @test rodrigues([0, 0, 0], 0.3) == I
  @test rodrigues((0, 1, 0), 0.3) ≈ Ry(0.3) atol = 1e-15
  @test rodrigues([0.3, 0, 0]) ≈ Rx(0.3) atol = 1e-15
  @test rodrigues(SA[0, 0, -2.5]) ≈ Rz(-2.5) atol = 1e-15
  # still a rotation if w is not a unit vector
  @test rodrigues([2, 0, 0], 0.5) ≈ Rx(1) atol = 1e-15
  @test_throws DimensionMismatch rodrigues([1, 2])
  @test rodrigues([1.0f0, 0, 0]) isa SMatrix{3,3,Float32}

  for u in AXES, θ in ANGLES
    w = u * θ
    R = rodrigues(w)
    @test maxerr(R, exp(Matrix(skew(w)))) < 4e-15
    @test isR(R)
  end
  # first-order term survives at tiny angles
  @test rodrigues([1e-10, 0, 0])[3, 2] == 1e-10
end

"Exponential by Taylor series in BigFloat with scaling and squaring"
function bigexp(A)
  X = big.(Matrix(A)) / 2^10
  E = term = one(X)
  for k in 1:40
    term = term * X / k
    E = E + term
  end
  for _ in 1:10
    E = E * E
  end
  return E
end

@testset "trexp" begin
  @test trexp(skew([0.5, 0, 0])) ≈ Rx(0.5) atol = 1e-15
  @test trexp(skew([0, 0.5, 0])) ≈ Ry(0.5) atol = 1e-15
  @test trexp(skew([0, 0, 0.5])) ≈ Rz(0.5) atol = 1e-15
  @test trexp(zeros(3)) == I
  @test trexp(zeros(6)) == I
  @test trexp(zeros(4, 4)) == I
  @test trexp([1, 2, 3, 0, 0, 0]) == hom(I(3), [1, 2, 3])

  # Python reference
  tw = [1, -2, 3, 0.4, -0.5, 1.6]
  expT = SA[
    -0.08992162219536426 -0.9952036251090564 -0.03852072729773906 1.5890208719146197
    0.8400546397431683 -0.055013100488039424 -0.5397052538383044 -1.4370367755958455
    0.5349974804685812 -0.0808906876252482 0.8409722899999647 3.0286707896476432
    0.0 0.0 0.0 1.0
  ]
  @test trexp(tw) ≈ expT atol = 1e-14
  @test trexp(skewa(tw)) ≈ expT atol = 1e-14
  @test trexp(tw[4:6]) ≈ expT[1:3, 1:3] atol = 1e-14
  expθ = SA[
    0.7909708331417675 -0.3772211664439025 0.48173574987301876 0.8691679446464096
    0.48173574987301876 0.8693567707136047 -0.11022464565011411 1.3464062014336333
    -0.3772211664439025 0.3192538125083465 0.8693567707136047 2.0690098262431613
    0.0 0.0 0.0 1.0
  ]
  S = [1, 2, 3, 1 / 3, 2 / 3, 2 / 3]
  @test trexp(S, 0.7) ≈ expθ atol = 1e-14
  @test trexp(skewa(S), 0.7) ≈ expθ atol = 1e-14
  @test trexp(S[4:6], 0.7) ≈ expθ[1:3, 1:3] atol = 1e-14
  @test trexp([0, 1, 0, 0, 0, 0], 2.5) == hom(I(3), [0, 2.5, 0])
  @test trexp(S, 0) == I

  for u in AXES, θ in [ANGLES; 4; 6; 2π; 10]
    ξ = vcat(SA[1.0, -2, 0.5], u * θ)
    E = bigexp(skewa(ξ))
    @test maxerr(trexp(ξ), E) < 1e-14
    @test maxerr(trexp(ξ), exp(Matrix(skewa(ξ)))) < 5e-14
    @test maxerr(trexp(big.(ξ)), E) < 1e-60
  end

  @test_throws DomainError trexp([2, 0, 0], 0.5)
  @test_throws DomainError trexp([1, 0, 0, 2, 0, 0], 0.5)
  @test_throws DomainError trexp([2, 0, 0, 0, 0, 0], 0.5)
  @test_throws DomainError trexp(ones(3, 3))
  @test_throws DomainError trexp(ones(4, 4))
  @test trexp(skew([0.5, 0, 0]) + 0.1I; check = false) ≈ Rx(0.5) atol = 1e-15
  @test_throws DimensionMismatch trexp(ones(5))
  @test_throws DimensionMismatch trexp(zeros(2, 2))
  @test trexp(skewa(Float32.(tw))) isa SMatrix{4,4,Float32}
  @test (@inferred trexp(SVector{6}(tw))) isa SMatrix{4,4,Float64}

  # derivative at zero is the generator
  for k in 1:6
    d = [Float64(i == k) for i in 1:6]
    @test jvp(trexp, zeros(6), d) == (one(SMatrix{4,4}), skewa(d))
  end
  for ξ in ([1, 2, 3, 1e-9, 0, 2e-9], tw, [1, 2, 3, 2, 1, -1.5]), k in 1:6
    d, h = [Float64(i == k) for i in 1:6], big"1e-20"
    fd = (trexp(big.(ξ) + h * d) - trexp(big.(ξ) - h * d)) / 2h
    @test maxerr(last(jvp(trexp, ξ, d)), fd) < 1e-14
  end
end

end # module
