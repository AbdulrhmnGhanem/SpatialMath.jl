"""
Functions on SO(2) and SE(2) matrices, their Lie algebras and 2D point sets.

All functions accept any `AbstractMatrix`/vector/tuple and return `StaticArrays`.
"""
module Transforms2D

using LinearAlgebra: norm
using Printf: Printf
using StaticArrays: SA, SMatrix, SVector
using ..TransformsND
using ..TransformsND: _smat, _svec

export rot2,
  trot2,
  transl2,
  tr2pos2,
  pos2tr2,
  xyt2tr,
  tr2xyt,
  ishom2,
  isrot2,
  trinv2,
  trnorm2,
  trexp2,
  trlog2,
  tr2adjoint2,
  tr2jac2,
  trinterp2,
  tr2str2,
  trprint2,
  points2tr2,
  ICP2d,
  trchain2

# Tolerances are given in units of eps(Float64); widen them for coarser number types.
_tolscale(::Type) = 1
_tolscale(::Type{T}) where {T<:AbstractFloat} = max(1, Float64(eps(T) / eps(Float64)))

# Dual and symbolic numbers cannot be validated by comparison, so only check plain numbers.
_checkable(::Type{T}) where {T} = T <: Union{AbstractFloat,Integer,Rational}

function _checkunit(unit::Symbol)
  unit === :rad ||
    unit === :deg ||
    throw(ArgumentError("unit must be :rad or :deg, got :$unit"))
  return nothing
end

"Convert an angle given in `unit` to radians."
_torad(θ, unit::Symbol) = (_checkunit(unit); unit === :deg ? θ * π / 180 : θ)
"Convert an angle in radians to `unit`."
_fromrad(θ, unit::Symbol) = (_checkunit(unit); unit === :deg ? θ * 180 / π : θ)

_angle(R::AbstractMatrix) = atan(R[2, 1], R[1, 1])

_badsize(T) = throw(DimensionMismatch("expected a 2×2 or 3×3 matrix, got $(size(T))"))

"""
    rot2(θ; unit = :rad)

2×2 rotation matrix for a rotation by `θ`.
"""
function rot2(θ::Real; unit::Symbol = :rad)
  α = _torad(θ, unit)
  s, c = sin(α), cos(α)
  return SA[c -s; s c]
end

"""
    trot2(θ; unit = :rad, t = (0, 0))

3×3 homogeneous transform for a rotation by `θ` and a translation `t`.
"""
trot2(θ::Real; unit::Symbol = :rad, t = (0, 0)) = rt2tr(rot2(θ; unit), t)

"""
    transl2(x, y)
    transl2(t)
    transl2(T)

Homogeneous transform for a pure translation, or the translation vector of the 3×3
transform `T`.
"""
transl2(x::Real, y::Real) = transl2((x, y))
function transl2(t)
  x, y = _svec(Val(2), t)
  o, l = zero(x), one(x)
  return SA[l o x; o l y; o o l]
end
transl2(T::AbstractMatrix) = tr2pos2(T)

"""
    tr2pos2(T)

Translation vector of a 3×3 homogeneous transform.
"""
tr2pos2(T::AbstractMatrix) = _smat(Val(3), T)[SA[1, 2], 3]

"""
    pos2tr2(x, y)
    pos2tr2(t)

Homogeneous transform for a pure translation.
"""
pos2tr2(x::Real, y::Real) = transl2((x, y))
pos2tr2(t) = transl2(_svec(Val(2), t))

"""
    xyt2tr(xyt; unit = :rad)

Homogeneous transform from a configuration vector `(x, y, θ)`. Inverse of [`tr2xyt`](@ref).
"""
function xyt2tr(xyt; unit::Symbol = :rad)
  x, y, θ = _svec(Val(3), xyt)
  return trot2(θ; unit, t = (x, y))
end

"""
    tr2xyt(T; unit = :rad)

Configuration vector `[x, y, θ]` of a homogeneous transform, with `θ` in (-π, π].
"""
function tr2xyt(T::AbstractMatrix; unit::Symbol = :rad)
  x, y = tr2pos2(T)
  return SA[x, y, _fromrad(_angle(T), unit)]
end

"""
    ishom2(T; check = false, tol = 20)

Test whether `T` is a 3×3 matrix and, if `check` is set, a valid SE(2) matrix.
"""
function ishom2(T; check::Bool = false, tol::Real = 20)
  (T isa AbstractMatrix && size(T) == (3, 3)) || return false
  check || return true
  return isrot2(t2r(T); check, tol) && iszero(T[3, 1]) && iszero(T[3, 2]) && isone(T[3, 3])
end

"""
    isrot2(R; check = false, tol = 20)

Test whether `R` is a 2×2 matrix and, if `check` is set, a valid SO(2) matrix.
"""
function isrot2(R; check::Bool = false, tol::Real = 20)
  (R isa AbstractMatrix && size(R) == (2, 2)) || return false
  return !check || isR(R; tol = tol * _tolscale(eltype(R)))
end

"""
    trinv2(T)

Inverse of an SE(2) matrix, computed from its structure.
"""
function trinv2(T::AbstractMatrix)
  size(T) == (3, 3) || throw(DimensionMismatch("expected a 3×3 matrix, got $(size(T))"))
  R, t = tr2rt(T)
  Rt = transpose(R)
  return rt2tr(Rt, -(Rt * t))
end

"""
    trnorm2(T)

Normalise a 2×2 or 3×3 matrix that is close to SO(2) or SE(2) so that its rotation is
orthogonal. The direction of the second column and the translation are kept.
"""
function trnorm2(T::AbstractMatrix)
  if size(T) == (2, 2)
    b = _smat(Val(2), T)[:, 2]
    n = norm(b)
    iszero(n) && throw(DomainError(T, "cannot normalise a zero column"))
    x, y = b / n
    return SA[y x; -x y]
  elseif size(T) == (3, 3)
    R, t = tr2rt(T)
    return rt2tr(trnorm2(R), t)
  end
  _badsize(T)
end

# Series are used while the first dropped term, below (θ/5)^10, is under one eps. This
# avoids 0/0 at θ = 0 and keeps derivatives accurate for small angles.
# Symbolic numbers use the closed forms, as comparing them doesn't give a Bool.
_issmall(θ::T) where {T} = ((θ / 5)^10 < eps(T)) === true || iszero(θ)

"sin(θ)/θ and (1 - cos(θ))/θ"
function _expcoeffs(θ)
  if _issmall(θ)
    x = θ^2
    a = 1 - x / 6 * (1 - x / 20 * (1 - x / 42 * (1 - x / 72)))
    b = θ / 2 * (1 - x / 12 * (1 - x / 30 * (1 - x / 56 * (1 - x / 90))))
    return a, b
  end
  return sin(θ) / θ, 2sin(θ / 2)^2 / θ
end

function _exp2(S)
  vx, vy, w = S
  a, b = _expcoeffs(w)
  return rt2tr(rot2(w), (a * vx - b * vy, b * vx + a * vy))
end

# As `isskewa`, but without allocating for static matrices.
_isse2(S, tol) =
  isskew(t2r(S); tol) && iszero(S[3, 1]) && iszero(S[3, 2]) && iszero(S[3, 3])

function _checkunittwist(S)
  w = S[end]
  atol = 20 * eps(float(eltype(S)))
  isunit(x) = abs(x - 1) < atol
  (isunit(abs(w)) || iszero(S)) && return nothing
  length(S) == 3 && abs(w) < atol && isunit(hypot(S[1], S[2])) && return nothing
  throw(DomainError(S, "must be a unit twist when θ is given"))
end

"""
    trexp2(S; check = true)
    trexp2(S, θ; check = true)

Exponential of an element of so(2) or se(2). `S` is a 2×2 skew-symmetric matrix, a scalar
or a 1-vector for so(2), or a 3×3 augmented skew-symmetric matrix or a twist `[vx, vy, ω]`
for se(2). With `θ`, `S` must be a unit twist (or zero) and the result is the motion by `θ`
along it.
`check` tests that a matrix `S` of plain (not dual or symbolic) numbers has the right
structure.
"""
function trexp2(S::AbstractMatrix, θ::Union{Real,Nothing} = nothing; check::Bool = true)
  tol = 20 * _tolscale(eltype(S))
  check &= _checkable(eltype(S))
  if size(S) == (2, 2)
    check && !isskew(S; tol) && throw(DomainError(S, "not an so(2) matrix"))
    return trexp2(vex(S), θ)
  elseif size(S) == (3, 3)
    check && !_isse2(S, tol) && throw(DomainError(S, "not an se(2) matrix"))
    return trexp2(vexa(S), θ)
  end
  _badsize(S)
end
trexp2(w::Real, θ::Union{Real,Nothing} = nothing; check::Bool = true) =
  trexp2(SA[w], θ; check)
function trexp2(S, θ::Union{Real,Nothing} = nothing; check::Bool = true)
  if length(S) == 1
    w = _svec(Val(1), S)
    θ === nothing && return rot2(w[1])
    _checkunittwist(w)
    return rot2(w[1] * θ)
  elseif length(S) == 3
    tw = float.(_svec(Val(3), S))
    θ === nothing && return _exp2(tw)
    _checkunittwist(tw)
    return _exp2(tw * θ)
  end
  throw(DimensionMismatch("expected a 1- or 3-vector, got length $(length(S))"))
end

"(θ/2) cot(θ/2), which tends to 1 at θ = 0 and to 0 at θ = ±π"
function _halfcot(θ)
  if _issmall(θ)
    x = θ^2
    return 1 - x / 12 * (1 + x / 60 * (1 + x / 42 * (1 + x / 40)))
  end
  return θ / 2 / tan(θ / 2)
end

"""
    trlog2(T; twist = false, check = true, tol = 20)

Logarithm of an SO(2) or SE(2) matrix, with the angle in (-π, π]. Returns the so(2) or
se(2) matrix or, if `twist` is set, the angle `θ` or the twist `[vx, vy, θ]`. `check` tests
that `T` is valid to within `tol`, for plain (not dual or symbolic) numbers.
"""
Base.@constprop :aggressive @inline function trlog2(
  T::AbstractMatrix;
  twist::Bool = false,
  check::Bool = true,
  tol::Real = 20,
)
  S = _log2(T, check, tol)
  return twist ? S : _hat(S)
end

_hat(θ::Real) = skew(θ)
_hat(S::SVector{3}) = skewa(S)

"Angle or twist whose exponential is `T`."
function _log2(T, check, tol)
  check &= _checkable(eltype(T))
  if size(T) == (2, 2)
    check && !isrot2(T; check, tol) && throw(DomainError(T, "not an SO(2) matrix"))
    return _angle(T)
  elseif size(T) == (3, 3)
    check && !ishom2(T; check, tol) && throw(DomainError(T, "not an SE(2) matrix"))
    θ = _angle(T)
    x, y = tr2pos2(T)
    # inv(V) in closed form is [a h; -h a], well conditioned for all θ in [-π, π]
    a, h = _halfcot(θ), θ / 2
    return SA[a*x+h*y, a*y-h*x, θ]
  end
  _badsize(T)
end

"""
    tr2adjoint2(T)

Adjoint matrix of an SO(2) (1×1) or SE(2) (3×3) matrix, for twists ordered `[vx, vy, ω]`.
"""
function tr2adjoint2(T::AbstractMatrix{E}) where {E}
  size(T) == (2, 2) && return SMatrix{1,1,E}(one(E))
  size(T) == (3, 3) || _badsize(T)
  A = _smat(Val(3), T)
  o, l = zero(E), one(E)
  return SA[A[1, 1] A[1, 2] A[2, 3]; A[2, 1] A[2, 2] -A[1, 3]; o o l]
end

"""
    tr2jac2(T)

3×3 Jacobian that maps a spatial velocity `[vx, vy, ω]` from frame {B} to frame {A}, where
`T` is the pose of {B} relative to {A}.
"""
function tr2jac2(T::AbstractMatrix)
  size(T) == (3, 3) || throw(DimensionMismatch("expected a 3×3 matrix, got $(size(T))"))
  return r2t(t2r(T))
end

"""
    trinterp2(start, stop, s; shortest = true)
    trinterp2(stop, s)

Interpolate between two SO(2) or SE(2) matrices: `start` at `s = 0`, `stop` at `s = 1`.
The angle and the translation are each interpolated linearly. `start` may be omitted or
`nothing`, meaning the identity. With `shortest` the rotation is at most half a turn,
otherwise it goes directly between the two angles in (-π, π].
"""
function trinterp2(
  start::AbstractMatrix,
  stop::AbstractMatrix,
  s::Real;
  shortest::Bool = true,
)
  size(start) == size(stop) ||
    throw(DimensionMismatch("sizes differ: $(size(start)) and $(size(stop))"))
  if size(stop) == (2, 2)
    R0, R1 = _smat(Val(2), start), _smat(Val(2), stop)
    θ0 = _angle(R0)
    Δ = shortest ? _angle(transpose(R0) * R1) : _angle(R1) - θ0
    return rot2(θ0 + s * Δ)
  elseif size(stop) == (3, 3)
    (R0, t0), (R1, t1) = tr2rt(start), tr2rt(stop)
    return rt2tr(trinterp2(R0, R1, s; shortest), (1 - s) * t0 + s * t1)
  end
  _badsize(stop)
end
function trinterp2(stop::AbstractMatrix, s::Real)
  size(stop) == (2, 2) && return rot2(s * _angle(stop))
  size(stop) == (3, 3) || _badsize(stop)
  R, t = tr2rt(stop)
  return rt2tr(trinterp2(R, s), s * t)
end
trinterp2(::Nothing, stop::AbstractMatrix, s::Real; shortest::Bool = true) =
  trinterp2(stop, s)

"""
    tr2str2(T; label = "", fmt = "%.3g", unit = :deg)

Compact single-line string for an SO(2) or SE(2) matrix, such as `"t = 1, 2; 17.2°"`.
`fmt` is the `Printf` format of each number.
"""
function tr2str2(
  T::AbstractMatrix;
  label::AbstractString = "",
  fmt::AbstractString = "%.3g",
  unit::Symbol = :deg,
)
  ishom2(T) || isrot2(T) || _badsize(T)
  f = Printf.Format(fmt)
  str(x) = _num2str(f, x)
  prefix = isempty(label) ? "" : "$label: "
  pos = ishom2(T) ? "t = $(join(map(str, tr2pos2(T)), ", ")); " : ""
  θ = str(_fromrad(_angle(T), unit))
  return string(prefix, pos, θ, unit === :deg ? "°" : " rad")
end

# Dual and symbolic numbers are printed in full.
_num2str(f, x::Real) = string(x)
function _num2str(f, x::Union{AbstractFloat,Integer,Rational})
  y = float(x)
  return Printf.format(f, abs(y) ≤ 20 * eps(Float64) ? zero(y) : y)
end

"""
    trprint2([io = stdout], T; label = "", fmt = "%.3g", unit = :deg)

Print the string made by [`tr2str2`](@ref) and a newline.
"""
trprint2(io::IO, T::AbstractMatrix; kwargs...) = println(io, tr2str2(T; kwargs...))
trprint2(T::AbstractMatrix; kwargs...) = trprint2(stdout, T; kwargs...)

# Columns of a 2×N matrix as floating point 2-vectors.
function _points(p::AbstractMatrix)
  size(p, 1) == 2 && size(p, 2) ≥ 1 ||
    throw(DimensionMismatch("expected a 2×N matrix of points, got $(size(p))"))
  return [float.(SA[p[1, j], p[2, j]]) for j in axes(p, 2)]
end

"""
    points2tr2(p1, p2)

SE(2) matrix that best maps the points `p1` to `p2` in the least-squares sense. Both are
2×N matrices and equal columns correspond.
"""
function points2tr2(p1::AbstractMatrix, p2::AbstractMatrix)
  size(p1) == size(p2) ||
    throw(DimensionMismatch("sizes differ: $(size(p1)) and $(size(p2))"))
  return _fit(_points(p1), _points(p2))
end

function _fit(p, q)
  cp, cq = sum(p) / length(p), sum(q) / length(q)
  # In 2D the optimal rotation has a closed form, so no SVD is needed.
  c = sum(((a, b),) -> (a - cp)' * (b - cq), zip(p, q))
  s = sum(zip(p, q)) do (a, b)
    u, v = a - cp, b - cq
    return u[1] * v[2] - u[2] * v[1]
  end
  R = rot2(atan(s, c))
  return rt2tr(R, cq - R * cp)
end

"""
    ICP2d(reference, source; T = I, max_iter = 20, min_delta_err = 1e-4)

Iterative closest point in 2D: the SE(2) matrix that maps the points `source` onto
`reference`, starting from the estimate `T`. Points are the columns of 2×N matrices, which
may differ in N and need no known correspondence.

Each source point is matched to its nearest reference point, and each reference point
keeps only its closest match. Iteration stops after `max_iter` steps, or once the mean
squared distance changes by no more than `min_delta_err`, which is absolute and should
suit the scale of the data. Only a local optimum is found, so `T` should be close.
"""
function ICP2d(
  reference::AbstractMatrix,
  source::AbstractMatrix;
  T::AbstractMatrix = SA[1 0 0; 0 1 0; 0 0 1],
  max_iter::Integer = 20,
  min_delta_err::Real = 1e-4,
)
  ref, src = _points(reference), _points(source)
  E = promote_type(eltype(eltype(ref)), eltype(eltype(src)), eltype(T))
  X = trnorm2(E.(_smat(Val(3), T)))
  err = Inf
  for _ = 1:max_iter
    R, t = tr2rt(X)
    moved = [R * p + t for p in src]
    p, q = _correspondences(ref, moved)
    # The step is found in the reference frame, so it composes on the left.
    step = _fit(p, q)
    X = trnorm2(step * X)
    Rs, ts = tr2rt(step)
    new_err = sum(((a, b),) -> sum(abs2, Rs * a + ts - b), zip(p, q)) / length(p)
    abs(err - new_err) ≤ min_delta_err && break
    err = new_err
  end
  return X
end

# Pair each source point with its nearest reference point, then keep only the closest
# source point for each reference point. Returns the matched source and reference points.
function _correspondences(ref, src)
  best = zeros(Int, length(ref))
  nearest = [findmin(q -> sum(abs2, p - q), ref) for p in src]
  for (i, (d, j)) in pairs(nearest)
    if best[j] == 0 || d < first(nearest[best[j]])
      best[j] = i
    end
  end
  matched = findall(!iszero, best)
  return src[best[matched]], ref[matched]
end

"""
    trchain2(ops...; unit = :rad)

Product of elementary SE(2) transforms given as pairs, for example
`trchain2(:R => 0.3, :Tx => 1, :Ty => 2)`. The operations are `:R` (or `:Rz`), `:Tx` and
`:Ty`. `unit` applies to the rotations.
"""
trchain2(ops::Pair{Symbol,<:Real}...; unit::Symbol = :rad) =
  mapreduce(op -> _elementary(op.first, op.second, unit), *, ops; init = transl2(0, 0))

function _elementary(op::Symbol, x::Real, unit::Symbol)
  (op === :R || op === :Rz) && return trot2(x; unit)
  op === :Tx && return transl2(x, zero(x))
  op === :Ty && return transl2(zero(x), x)
  throw(ArgumentError("unknown operation :$op, expected :R, :Rz, :Tx or :Ty"))
end

end # module
