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

end # module
