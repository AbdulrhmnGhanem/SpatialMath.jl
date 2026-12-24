# Part of module Transforms3D: exponential, logarithm, interpolation, Jacobians, adjoints.

using LinearAlgebra: I, cross, dot, norm, normalize, tr

# Coefficients of the exponential map as functions of x = θ², which keeps them smooth at
# zero, so that automatic differentiation works there:
#
#   A = sin(θ) / θ,  B = (1 - cos(θ)) / θ²,  C = (θ - sin(θ)) / θ³
#   D = (1 - A / 2B) / θ² = E / 2B,  E = (2B - A) / θ²
#
# exp(S) = I + A S + B S²,  V(S) = I + B S + C S²,  V(S)⁻¹ = I - S / 2 + D S²
#
# The closed forms cancel for small θ, so a Taylor series in x is used for x < _XSMALL.
const _XSMALL = 4

_taylor_coeff(::Val{:A}, k) = (-1)^k // factorial(big(2k + 1))
_taylor_coeff(::Val{:B}, k) = (-1)^k // factorial(big(2k + 2))
_taylor_coeff(::Val{:C}, k) = (-1)^k // factorial(big(2k + 3))
_taylor_coeff(::Val{:E}, k) = (-1)^k * (2k + 2) // factorial(big(2k + 4))
# derivatives with respect to x
_taylor_coeff(::Val{:dB}, k) = (k + 1) * _taylor_coeff(Val(:B), k + 1)
_taylor_coeff(::Val{:dE}, k) = (k + 1) * _taylor_coeff(Val(:E), k + 1)

for name in (:A, :B, :C, :E, :dB, :dE)
  coeffs = ntuple(k -> Float64(_taylor_coeff(Val(name), k - 1)), 15)
  @eval _taylor64(::Val{$(QuoteNode(name))}) = $coeffs
end

"Sum the Taylor series `name` at `0 ≤ x < _XSMALL` to the precision of `T`."
@inline function _taylor(name::Val, x::T) where {T<:Real}
  eps(T) < eps(Float64) && return _taylor_wide(name, x)
  return evalpoly(x, map(c -> oftype(x, c), _taylor64(name)))
end

@noinline function _taylor_wide(name::Val, x::T) where {T<:Real}
  coeffs = T[]
  k = 0
  while true
    c = _taylor_coeff(name, k)
    push!(coeffs, oftype(x, c))
    k += 1
    abs(c) * k * _XSMALL^big(k) < eps(T) / 100 && break
  end
  return evalpoly(x, coeffs)
end

"Coefficients `(A, B, C)` of the exponential map at `x = θ²`."
@inline function _expcoeffs(x::Real)
  if x < _XSMALL
    return _taylor(Val(:A), x), _taylor(Val(:B), x), _taylor(Val(:C), x)
  end
  θ = sqrt(x)
  s = sin(θ)
  return s / θ, 2 * sin(θ / 2)^2 / x, (θ - s) / (x * θ)
end

"Coefficient `D` of the inverse of `V` at `x = θ²`."
@inline function _logcoeff(x::Real)
  x < _XSMALL && return _taylor(Val(:E), x) / (2 * _taylor(Val(:B), x))
  h = sqrt(x) / 2
  return (1 - h * cot(h)) / x
end

_lie_eps(::Type{T}) where {T} = max(eps(Float64), eps(T))
# isR and friends measure tolerance in eps(Float64); widen it for low-precision input
_lie_tol(::Type{T}, tol) where {T} = tol * Float64(_lie_eps(T) / eps(Float64))

function _lie_torad(θ, unit::Symbol)
  unit === :rad && return float(θ)
  unit === :deg && return deg2rad(float(θ))
  _badunit(unit)
end

"Convert to an `SVector` of floating-point numbers, checking its length."
_fsvec(n::Val, v) = float.(_svec(n, v))
_throwsize(A) = throw(DimensionMismatch("expected a 3×3 or 4×4 matrix, got $(size(A))"))

"Rotation part and translation of a 4×4 matrix."
@inline function _split4(T::AbstractMatrix)
  A = _smat(Val(4), T)
  return A[SA[1, 2, 3], SA[1, 2, 3]], A[SA[1, 2, 3], 4]
end

export rodrigues

"Rotation matrix `exp([w]×)`."
@inline function _expso3(w::SVector{3})
  A, B, _ = _expcoeffs(dot(w, w))
  S = skew(w)
  return I + A * S + B * (S * S)
end

"""
    rodrigues(w)
    rodrigues(w, θ)

Rotation matrix `exp(skew(w))` or `exp(skew(w) * θ)` by Rodrigues' formula. In the second
form `w` is normally a unit vector: the rotation axis.
"""
rodrigues(w) = _expso3(_fsvec(Val(3), w))
rodrigues(w, θ::Real) = _expso3(_fsvec(Val(3), w) * θ)
