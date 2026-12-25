"""
Functions on vectors: length, direction and projection, and unit twists.

Vectors are any `AbstractVector`; most functions also take tuples.
"""
module Vectors

export unitvec,
  unitvec_norm,
  isunitvec,
  normsq,
  iszerovec,
  isnearzero,
  removesmall,
  project,
  orthogonalize,
  isunittwist,
  isunittwist2,
  unittwist,
  unittwist2,
  unittwist_norm,
  unittwist2_norm

using LinearAlgebra: LinearAlgebra, norm, dot
using StaticArrays: SVector

using ..TransformsND: TransformsND, _svec, _length

# Machine epsilon for the tolerances of the tests below.
_epsof(v) = TransformsND._eps(eltype(v))

"""
    unitvec(v; tol = 20)

Unit vector parallel to `v`. Throws a `DomainError` if the length of `v` is not more than
`tol * eps(Float64)`.
"""
unitvec(v; tol = 20) = first(unitvec_norm(v; tol))

"""
    unitvec_norm(v; tol = 20) -> (u, n)

Unit vector `u` parallel to `v` and the length `n` of `v`, such that `v = u * n`.
"""
function unitvec_norm(v; tol = 20)
  n = norm(v)
  # `=== false` skips the check for symbolic lengths, whose comparison isn't a Bool.
  if (n > tol * eps(Float64)) === false
    throw(DomainError(v, "Zero vector has no direction"))
  end
  return v / n, n
end
unitvec_norm(v::Tuple; tol = 20) = unitvec_norm(_vector(v); tol)

"""
    isunitvec(v; tol = 20)

Test whether `v` has unit length. The tolerance `tol` is in units of the machine epsilon of
the elements of `v`, but at least that of `Float64`; pass `atol`, and optionally `rtol`, to
set the tolerances of `isapprox` directly instead.
"""
isunitvec(v; tol = 20, atol = tol * _epsof(v), rtol = _epsof(v)) =
  isapprox(norm(v), 1; atol, rtol)

"""
    normsq(v)

Squared length of `v`.
"""
normsq(v) = dot(v, v)

"""
    iszerovec(v; tol = 20)

Test whether `v` has zero length. Tolerances are as for [`isunitvec`](@ref).
"""
iszerovec(v; tol = 20, atol = tol * _epsof(v), rtol = _epsof(v)) =
  isapprox(_length(v), 0; atol, rtol)

"""
    isnearzero(x; tol = 20)

Test whether the number `x` is zero. Tolerances are as for [`isunitvec`](@ref).
"""
isnearzero(x::Number; tol = 20) = abs(x) < tol * _epsof(x)

"""
    removesmall(v; tol = 20)

Replace the elements of `v` for which [`isnearzero`](@ref) holds by zero.
"""
removesmall(v; tol = 20) = map(x -> ifelse(isnearzero(x; tol), zero(x), x), v)
removesmall(v::Tuple; tol = 20) = removesmall(_vector(v); tol)

"""
    project(v1, v2)

Projection of `v1` onto the direction of `v2`, which need not be a unit vector. The result
is zero if `v2` is zero.
"""
function project(a, b)
  v1, v2 = _vector(a), _vector(b)
  # Scaling first avoids overflow and underflow of the squared length.
  scale = maximum(abs, v2)
  degenerate = iszero(scale) === true
  u = v2 / (degenerate ? one(scale) : scale)
  d = dot(u, u)
  return (dot(v1, u) / (degenerate ? one(d) : d)) * u
end

"""
    orthogonalize(v1, v2; normalize = true)

Component of `v1` orthogonal to `v2`, scaled to unit length unless `normalize` is false.
Throws a `DomainError` if it has no direction because `v1` is parallel to `v2`, to within 20
units of rounding error.
"""
function orthogonalize(a, b; normalize::Bool = true)
  v1, v2 = _vector(a), _vector(b)
  v = v1 - project(v1, v2)
  normalize || return v
  n = norm(v)
  # The rounding error of the subtraction is relative to the length of v1.
  if (n > 20 * _eps(n) * norm(v1)) === false
    throw(DomainError(v1, "Vector is zero or parallel to the reference vector"))
  end
  return v / n
end

_vector(v::Tuple) = SVector(promote(v...))
_vector(v) = v

_eps(::T) where {T<:AbstractFloat} = eps(T)
_eps(_) = eps(Float64)

"""
    isunittwist(S; tol = 20)

Test whether the 6-vector `S = [v; ω]` is a unit twist: ‖ω‖ = 1, or ω = 0 and ‖v‖ = 1.
"""
function isunittwist(S; tol = 20, atol = tol * _epsof(S), rtol = _epsof(S))
  length(S) == 6 || throw(DomainError(S, "Twist vector must have 6 elements"))
  return _isunittwist(_split3(S)...; atol, rtol)
end

"""
    isunittwist2(S; tol = 20)

Test whether the 3-vector `S = [v; ω]` is a unit twist: |ω| = 1, or ω = 0 and ‖v‖ = 1.
"""
function isunittwist2(S; tol = 20, atol = tol * _epsof(S), rtol = _epsof(S))
  length(S) == 3 || throw(DomainError(S, "Twist vector must have 3 elements"))
  return _isunittwist(_split2(S)...; atol, rtol)
end

_isunittwist(v, w; atol, rtol) =
  isunitvec(w; atol, rtol) || (iszerovec(w; atol, rtol) && isunitvec(v; atol, rtol))

"""
    unittwist(S; tol = 20)

Scale the 6-vector `S = [v; ω]` to a unit twist. Returns `nothing` if `S` is zero.
"""
unittwist(S; kwargs...) = first(unittwist_norm(S; kwargs...))

"""
    unittwist2(S; tol = 20)

Scale the 3-vector `S = [v; ω]` to a unit twist. Returns `nothing` if `S` is zero.
"""
unittwist2(S; kwargs...) = first(unittwist2_norm(S; kwargs...))

"""
    unittwist_norm(S; tol = 20) -> (U, θ)

Unit twist `U` and magnitude `θ` such that `S = U * θ`, for a 6-vector `S = [v; ω]`.
Returns `(nothing, nothing)` if `S` is zero.
"""
function unittwist_norm(S; tol = 20, atol = tol * _epsof(S), rtol = _epsof(S))
  s = _svec(Val(6), S)
  return _unittwist_norm(s, _split3(s)...; atol, rtol)
end

"""
    unittwist2_norm(S; tol = 20) -> (U, θ)

Unit twist `U` and magnitude `θ` such that `S = U * θ`, for a 3-vector `S = [v; ω]`.
Returns `(nothing, nothing)` if `S` is zero.
"""
function unittwist2_norm(S; tol = 20, atol = tol * _epsof(S), rtol = _epsof(S))
  s = _svec(Val(3), S)
  return _unittwist_norm(s, _split2(s)...; atol, rtol)
end

function _unittwist_norm(S, v, w; atol, rtol)
  iszerovec(S; atol, rtol) && return (nothing, nothing)
  θ = iszerovec(w; atol, rtol) ? norm(v) : norm(w)
  return (S / θ, θ)
end

# Translational and rotational parts of a 3D or 2D twist
_split3(S) = SVector(promote(S[1], S[2], S[3])), SVector(promote(S[4], S[5], S[6]))
_split2(S) = SVector(promote(S[1], S[2])), S[3]

end # module
