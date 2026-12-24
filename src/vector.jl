module Vector

export unitvec,
  isunitvec,
  normsq,
  iszerovec,
  isunittwist,
  isunittwist2,
  unittwist,
  unittwist2,
  unittwist_norm,
  unittwist2_norm

using LinearAlgebra: LinearAlgebra, norm, dot
using StaticArrays: SVector

using ..TransformsND: _svec

function unitvec(v)
  norm_v = norm(v)
  if norm_v == 0
    throw(DomainError("Zero vector has no direction"))
  end
  return v / norm_v
end

unitvec(v::Tuple) = unitvec(collect(v))

function isunitvec(v; atol = eps(Float64), rtol = eps(Float64))
  if !isapprox(norm(v), 1; atol, rtol)
    return false
  end
  return true
end

function normsq(v)
  return dot(v, v)
end

iszerovec(v; atol = eps(Float64), rtol = eps(Float64)) = isapprox(norm(v), 0; atol, rtol)

"""
    isunittwist(S; tol = 20)

Test whether the 6-vector `S = [v; ω]` is a unit twist: ‖ω‖ = 1, or ω = 0 and ‖v‖ = 1.
"""
function isunittwist(S; tol = 20, atol = tol * eps(Float64), rtol = tol * eps(Float64))
  length(S) == 6 || throw(DomainError(S, "Twist vector must have 6 elements"))
  return _isunittwist(_split3(S)...; atol, rtol)
end

"""
    isunittwist2(S; tol = 20)

Test whether the 3-vector `S = [v; ω]` is a unit twist: |ω| = 1, or ω = 0 and ‖v‖ = 1.
"""
function isunittwist2(S; tol = 20, atol = tol * eps(Float64), rtol = tol * eps(Float64))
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
function unittwist_norm(S; tol = 20, atol = tol * eps(Float64), rtol = tol * eps(Float64))
  s = _svec(Val(6), S)
  return _unittwist_norm(s, _split3(s)...; atol, rtol)
end

"""
    unittwist2_norm(S; tol = 20) -> (U, θ)

Unit twist `U` and magnitude `θ` such that `S = U * θ`, for a 3-vector `S = [v; ω]`.
Returns `(nothing, nothing)` if `S` is zero.
"""
function unittwist2_norm(S; tol = 20, atol = tol * eps(Float64), rtol = tol * eps(Float64))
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
