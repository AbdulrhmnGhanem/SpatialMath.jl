"""
Dimension-generic helpers for SO(n), SE(n) and their Lie algebras (n = 2, 3).

All functions accept any `AbstractMatrix`/vector/tuple and return `StaticArrays`.
"""
module TransformsND

using LinearAlgebra: LinearAlgebra, I, det, norm
using StaticArrays: SMatrix, SOneTo, SVector, SA, StaticMatrix, StaticVector

export r2t, t2r, tr2rt, rt2tr, Ab2M, isR, isskew, isskewa, iseye
export skew, vex, skewa, vexa, h2e, e2h, homtrans

"Convert a square matrix to an `N`×`N` `SMatrix`, checking its size."
function _smat(::Val{N}, A::AbstractMatrix{T}) where {N,T}
  size(A) == (N, N) || throw(DimensionMismatch("expected a $N×$N matrix, got $(size(A))"))
  return SMatrix{N,N,T}(A)
end

"Convert any indexable collection to an `SVector`, checking its length."
function _svec(::Val{N}, v) where {N}
  length(v) == N ||
    throw(DimensionMismatch("expected a vector of length $N, got $(length(v))"))
  return SVector{N}(promote(ntuple(i -> v[i], Val(N))...))
end

"Machine epsilon for tolerances: never finer than that of `Float64`."
_eps(::Type{T}) where {T<:AbstractFloat} = max(Float64(eps(T)), eps(Float64))
_eps(::Type) = eps(Float64)
_eps(A::AbstractArray) = _eps(eltype(A))

"""
Length of a vector or matrix, for comparisons. For dual numbers `norm` gives NaN at zero,
where only its derivative is undefined, and then every comparison is false.
"""
_length(x) = _length(eltype(x), x)
_length(::Type{<:Union{AbstractFloat,Integer,Rational}}, x) = norm(x)
_length(::Type, x) = sqrt(sum(abs2, x))

_checkR(R) = isR(R) || throw(DomainError(R, "not a valid rotation matrix"))

"""
    r2t(R; check = false)

Homogeneous transform with rotation `R` (2×2 or 3×3) and zero translation.
"""
function r2t(R::AbstractMatrix{T}; check::Bool = false) where {T}
  size(R) == (2, 2) && return rt2tr(R, zero(SVector{2,T}); check)
  size(R) == (3, 3) && return rt2tr(R, zero(SVector{3,T}); check)
  throw(DimensionMismatch("expected a 2×2 or 3×3 matrix, got $(size(R))"))
end

"""
    t2r(T; check = false)

Rotational part of a 3×3 or 4×4 homogeneous transform.
"""
t2r(T::AbstractMatrix; check::Bool = false) = first(tr2rt(T; check))

"""
    tr2rt(T; check = false) -> (R, t)

Split a homogeneous transform into its rotation matrix and translation vector.
"""
function tr2rt(T::AbstractMatrix; check::Bool = false)
  if size(T) == (3, 3)
    A = _smat(Val(3), T)
    R, t = A[SA[1, 2], SA[1, 2]], A[SA[1, 2], 3]
  elseif size(T) == (4, 4)
    A = _smat(Val(4), T)
    R, t = A[SA[1, 2, 3], SA[1, 2, 3]], A[SA[1, 2, 3], 4]
  else
    throw(DimensionMismatch("expected a 3×3 or 4×4 matrix, got $(size(T))"))
  end
  check && _checkR(R)
  return R, t
end

"""
    rt2tr(R, t; check = false)

Homogeneous transform from a rotation matrix `R` and a translation `t`.
"""
function rt2tr(R::AbstractMatrix, t; check::Bool = false)
  check && _checkR(R)
  return _affine(R, t, true)
end

"""
    Ab2M(A, b)

Stack `A` and `b` as `[A b; 0 0]`: like [`rt2tr`](@ref) but with a zero bottom row.
"""
Ab2M(A::AbstractMatrix, b) = _affine(A, b, false)

function _affine(A::AbstractMatrix, b, corner)
  if size(A) == (2, 2)
    R, t = _smat(Val(2), A), _svec(Val(2), b)
    T = promote_type(eltype(R), eltype(t))
    return SMatrix{3,3,T}(R[1, 1], R[2, 1], 0, R[1, 2], R[2, 2], 0, t[1], t[2], corner)
  elseif size(A) == (3, 3)
    R, t = _smat(Val(3), A), _svec(Val(3), b)
    T = promote_type(eltype(R), eltype(t))
    #! format: off
    return SMatrix{4,4,T}(
      R[1, 1], R[2, 1], R[3, 1], 0,
      R[1, 2], R[2, 2], R[3, 2], 0,
      R[1, 3], R[2, 3], R[3, 3], 0,
      t[1], t[2], t[3], corner,
    )
    #! format: on
  end
  throw(DimensionMismatch("expected a 2×2 or 3×3 matrix, got $(size(A))"))
end

"""
    isR(R; tol = 20)

Test whether `R` is a proper rotation matrix: orthogonal with positive determinant.
The tolerance is in units of the element type's machine epsilon.
"""
function isR(R::AbstractMatrix; tol::Real = 20)
  size(R, 1) == size(R, 2) || return false
  return _length(R * R' - I) < tol * _eps(R) && det(R) > 0
end

"""
    isskew(S; tol = 20)

Test whether `S` is skew-symmetric, i.e. an element of so(n).
"""
function isskew(S::AbstractMatrix; tol::Real = 20)
  size(S, 1) == size(S, 2) || return false
  return _length(S + transpose(S)) < tol * _eps(S)
end

"""
    isskewa(S; tol = 20)

Test whether `S` is an augmented skew-symmetric matrix, i.e. an element of se(n).
"""
function isskewa(S::AbstractMatrix; tol::Real = 20)
  n = size(S, 1)
  (n == size(S, 2) && n > 1) || return false
  return isskew(_corner(S); tol) && all(iszero, S[n, :])
end

"All but the last row and column of a square matrix, static if the matrix is."
_corner(S::AbstractMatrix) = S[1:(end-1), 1:(end-1)]
_corner(S::StaticMatrix{N,N}) where {N} = S[SOneTo(N - 1), SOneTo(N - 1)]

"""
    iseye(S; tol = 20)

Test whether `S` is an identity matrix.
"""
function iseye(S::AbstractMatrix; tol::Real = 20)
  size(S, 1) == size(S, 2) || return false
  return sum(abs, S - I) < tol * _eps(S)
end

"""
    skew(v)

Skew-symmetric matrix of a scalar or 1-vector (so(2)) or a 3-vector (so(3)).
Inverse of [`vex`](@ref).
"""
skew(w::Number) = SA[zero(w) -w; w zero(w)]
function skew(v)
  length(v) == 1 && return skew(first(v))
  x, y, z = _svec(Val(3), v)
  o = zero(x)
  return SA[o -z y; z o -x; -y x o]
end

"""
    vex(S; check = false)

Vector of a skew-symmetric matrix: a 1-vector for so(2), a 3-vector for so(3).
Any symmetric component of `S` is ignored unless `check` is set.
"""
function vex(S::AbstractMatrix; check::Bool = false)
  check && !isskew(S) && throw(DomainError(S, "not a skew-symmetric matrix"))
  if size(S) == (3, 3)
    return SA[S[3, 2]-S[2, 3], S[1, 3]-S[3, 1], S[2, 1]-S[1, 2]] / 2
  elseif size(S) == (2, 2)
    return SA[S[2, 1]-S[1, 2]] / 2
  end
  throw(DimensionMismatch("expected a 2×2 or 3×3 matrix, got $(size(S))"))
end

"""
    skewa(v)

Augmented skew-symmetric matrix of a 3-vector (se(2)) or a 6-vector (se(3)), ordered
translation first: `[v; ω]`. Inverse of [`vexa`](@ref).
"""
function skewa(v)
  if length(v) == 3
    return Ab2M(skew(v[3]), (v[1], v[2]))
  elseif length(v) == 6
    return Ab2M(skew((v[4], v[5], v[6])), (v[1], v[2], v[3]))
  end
  throw(DimensionMismatch("expected a 3- or 6-vector, got length $(length(v))"))
end

"""
    vexa(S; check = false)

Twist vector `[v; ω]` of an augmented skew-symmetric matrix.
"""
function vexa(S::AbstractMatrix; check::Bool = false)
  Ω, v = tr2rt(S)
  check && !isskewa(S) && throw(DomainError(S, "not an augmented skew-symmetric matrix"))
  return vcat(v, vex(Ω))
end

"""
    h2e(p)

Homogeneous to Euclidean coordinates. Matrix columns are points.
"""
function h2e(p::AbstractVector)
  length(p) ≥ 2 || throw(DimensionMismatch("need at least 2 elements"))
  return _init(p) / p[end]
end
function h2e(p::AbstractMatrix)
  size(p, 1) ≥ 2 || throw(DimensionMismatch("need at least 2 rows"))
  return p[1:(end-1), :] ./ p[end:end, :]
end
h2e(p::Tuple) = h2e(SVector(promote(p...)))

_init(p::AbstractVector) = p[1:(end-1)]
_init(p::StaticVector{N}) where {N} = SVector(ntuple(i -> p[i], Val(N - 1)))

"""
    e2h(p)

Euclidean to homogeneous coordinates. Matrix columns are points.
"""
e2h(p::AbstractVector{T}) where {T} = vcat(p, one(T))
e2h(p::StaticVector{N,T}) where {N,T} = vcat(p, SVector(one(T)))
e2h(p::AbstractMatrix{T}) where {T} = vcat(p, ones(T, 1, size(p, 2)))
e2h(p::Tuple) = e2h(SVector(promote(p...)))

"""
    homtrans(T, p)

Apply homogeneous transform `T` to a Euclidean point, or to each column of a matrix.
"""
function homtrans(T::AbstractMatrix, p)
  ph = e2h(p)
  size(ph, 1) == size(T, 2) || throw(
    DimensionMismatch("transform is $(size(T)) but points have $(size(ph, 1) - 1) rows"),
  )
  return h2e(T * ph)
end

end # module
