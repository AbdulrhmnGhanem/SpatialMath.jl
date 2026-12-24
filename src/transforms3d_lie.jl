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

export trexp

"Left Jacobian of SO(3), which is also the matrix `V` coupling translation and rotation."
@inline function _leftjac(w::SVector{3})
  _, B, C = _expcoeffs(dot(w, w))
  S = skew(w)
  return I + B * S + C * (S * S)
end

@inline function _expse3(ξ::SVector{6})
  v, w = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  return rt2tr(_expso3(w), _leftjac(w) * v)
end

_isunit(v) = abs(norm(v) - 1) < 20 * _lie_eps(eltype(v))

"""
    trexp(S; check = true)
    trexp(S, θ; check = true)

Matrix exponential of an element of so(3) or se(3). `S` is a 3×3 skew-symmetric matrix or
its 3-vector, giving a rotation matrix, or a 4×4 augmented skew-symmetric matrix or its
6-vector `[v; ω]`, giving a homogeneous transform.

With `θ` the result is `exp(S * θ)`, and `S` must be a unit twist (or zero).
`check` tests that a matrix `S` belongs to the algebra. Inverse of [`trlog`](@ref).
"""
@inline trexp(S, θ::Union{Nothing,Real} = nothing; check::Bool = true) =
  _trexp(_algvec(S, check), θ)

@inline _trexp(w::SVector{3}, ::Nothing) = _expso3(w)
@inline _trexp(ξ::SVector{6}, ::Nothing) = _expse3(ξ)
@inline function _trexp(w::SVector{3}, θ::Real)
  _isunit(w) || iszero(w) || throw(DomainError(w, "S must be a unit vector if θ is given"))
  return _expso3(w * θ)
end
@inline function _trexp(ξ::SVector{6}, θ::Real)
  v, w = ξ[SA[1, 2, 3]], ξ[SA[4, 5, 6]]
  nw = norm(w)
  unit = _isunit(w) || (nw < 20 * _lie_eps(typeof(nw)) && _isunit(v))
  unit || iszero(ξ) || throw(DomainError(ξ, "S must be a unit twist if θ is given"))
  return _expse3(ξ * θ)
end

"Vector form of an element of so(3) or se(3) given as a vector or a matrix."
@inline function _algvec(S, ::Bool)
  length(S) == 3 && return _fsvec(Val(3), S)
  length(S) == 6 && return _fsvec(Val(6), S)
  throw(DimensionMismatch("expected a 3- or 6-vector, got length $(length(S))"))
end
@inline function _algvec(S::AbstractMatrix, check::Bool)
  if size(S) == (3, 3)
    Ω = _smat(Val(3), S)
    check && _checkskew(Ω)
    return float.(vex(Ω))
  elseif size(S) == (4, 4)
    Ω, v = _split4(S)
    if check
      _checkskew(Ω)
      all(j -> iszero(S[4, j]), 1:4) ||
        throw(DomainError(S, "not an augmented skew-symmetric matrix"))
    end
    return float.(vcat(v, vex(Ω)))
  end
  _throwsize(S)
end

_checkskew(Ω) =
  isskew(Ω; tol = _lie_tol(float(eltype(Ω)), 20)) ||
  throw(DomainError(Ω, "not a skew-symmetric matrix"))
