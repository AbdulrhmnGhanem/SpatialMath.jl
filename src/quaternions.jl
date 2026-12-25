"""
Functions on quaternions stored as 4-element `SVector`s, scalar first: `[s, x, y, z]`.

Inputs can be any 4-element vector or tuple. Tolerances `tol` are in units of `eps` of the
element type.
"""
module Quaternions

using LinearAlgebra: dot, norm
using Printf: Printf
using Random: Random, AbstractRNG
using StaticArrays: SA, SVector

using ..TransformsND: _length, _smat, _svec, isR

export qeye, qpure, qpositive, qnorm, qunit, qisunit, qisequal

_quat(q) = _svec(Val(4), q)
_atol(::Type{T}, tol) where {T} = tol * eps(float(T))

"""
    qeye(T = Float64)

Identity quaternion.
"""
qeye(::Type{T} = Float64) where {T<:Real} = SVector{4,T}(1, 0, 0, 0)

"""
    qpure(v)

Pure quaternion: zero scalar part and vector part `v`.
"""
function qpure(v)
  x, y, z = _svec(Val(3), v)
  return SA[zero(x), x, y, z]
end

"""
    qpositive(q)

`q` or `-q`, whichever has a non-negative scalar part. For a unit quaternion both are the
same rotation. If the scalar part is zero, `q` is returned unchanged.
"""
function qpositive(q)
  p = _quat(q)
  return p[1] < 0 ? -p : p
end

"""
    qnorm(q)

Norm (length) of a quaternion.
"""
qnorm(q) = norm(_quat(q))

"""
    qunit(q; tol = 20)

Unit quaternion along `q`, with a non-negative scalar part.
Throws a `DomainError` if the norm of `q` is (nearly) zero.
"""
function qunit(q; tol::Real = 20)
  p = _quat(q)
  n = norm(p)
  n < _atol(eltype(p), tol) &&
    throw(DomainError(q, "cannot normalize a (near) zero length quaternion"))
  return qpositive(p / n)
end

"""
    qisunit(q; tol = 20)

Test whether `q` has unit length.
"""
function qisunit(q; tol::Real = 20)
  p = _quat(q)
  return abs(norm(p) - 1) < _atol(eltype(p), tol)
end

"""
    qisequal(q1, q2; tol = 20, unitq = false)

Test whether two quaternions are equal. With `unitq = true` they are compared as rotations,
so `q` equals `-q`.
"""
function qisequal(q1, q2; tol::Real = 20, unitq::Bool = false)
  a, b = promote(_quat(q1), _quat(q2))
  atol = _atol(eltype(a), tol)
  return sum(abs, a - b) < atol || (unitq && sum(abs, a + b) < atol)
end

export qqmul, qinner, qconj, qinv, qmatrix

"""
    qqmul(q1, q2)

Hamilton product of two quaternions.
"""
function qqmul(q1, q2)
  s1, x1, y1, z1 = _quat(q1)
  s2, x2, y2, z2 = _quat(q2)
  return SA[
    s1*s2-x1*x2-y1*y2-z1*z2,
    s1*x2+x1*s2+y1*z2-z1*y2,
    s1*y2-x1*z2+y1*s2+z1*x2,
    s1*z2+x1*y2-y1*x2+z1*s2,
  ]
end

"""
    qinner(q1, q2)

Inner (dot) product of two quaternions.
"""
qinner(q1, q2) = dot(_quat(q1), _quat(q2))

"""
    qconj(q)

Conjugate of a quaternion.
"""
function qconj(q)
  s, x, y, z = _quat(q)
  return SA[s, -x, -y, -z]
end

"""
    qinv(q)

Inverse of a quaternion, `qconj(q) / qnorm(q)^2`, so that `qqmul(q, qinv(q))` is the
identity. Throws a `DomainError` if `q` is zero.
"""
function qinv(q)
  p = _quat(q)
  n2 = dot(p, p)
  iszero(n2) && throw(DomainError(q, "a zero quaternion has no inverse"))
  return qconj(p) / n2
end

"""
    qmatrix(q)

4×4 matrix such that `qmatrix(q1) * q2 == qqmul(q1, q2)`.
"""
function qmatrix(q)
  s, x, y, z = _quat(q)
  return SA[
    s -x -y -z
    x s -z y
    y z s -x
    z -y x s
  ]
end

export qpow

"""
    qpow(q, n)

Quaternion `q`, not necessarily of unit length, raised to the integer power `n`. A negative
power is a power of the inverse, see [`qinv`](@ref). The result is always floating point.
"""
function qpow(q, n::Integer)
  p = float(_quat(q))
  n < 0 && (p = qinv(p))
  r = qeye(eltype(p))
  m = unsigned(abs(n))
  while m > 0
    isodd(m) && (r = qqmul(r, p))
    m >>= 1
    m > 0 && (p = qqmul(p, p))
  end
  return r
end

export qvmul

"""
    qvmul(q, v)

Rotate the 3-vector `v` by the unit quaternion `q`.
"""
function qvmul(q, v)
  s, x, y, z = _quat(q)
  vx, vy, vz = _svec(Val(3), v)
  tx = 2 * (y * vz - z * vy)
  ty = 2 * (z * vx - x * vz)
  tz = 2 * (x * vy - y * vx)
  return SA[
    vx+s*tx+(y*tz-z*ty),
    vy+s*ty+(z*tx-x*tz),
    vz+s*tz+(x*ty-y*tx),
  ]
end

export q2v, v2q, vvmul

"""
    q2v(q)

Unique 3-vector representing the unit quaternion `q`: the vector part of `q` or `-q`,
whichever has a non-negative scalar part. Inverse of [`v2q`](@ref).
"""
function q2v(q)
  _, x, y, z = qpositive(q)
  return SA[x, y, z]
end

"""
    v2q(v)

Unit quaternion with vector part `v` and a non-negative scalar part.
Throws a `DomainError` if `v` is longer than 1.
"""
function v2q(v)
  x, y, z = _svec(Val(3), v)
  return SA[_scalarpart(x, y, z), x, y, z]
end

# Rounding can push the squared norm of a unit vector part just above 1.
function _scalarpart(x, y, z)
  c = 1 - (x^2 + y^2 + z^2)
  c < 0 && -c < _atol(typeof(c), 20) && return sqrt(zero(c))
  return sqrt(c)
end

"""
    vvmul(v1, v2)

Product of two unit quaternions given only by their vector parts, see [`q2v`](@ref).
The result is again the vector part for a non-negative scalar part, so
`v2q(vvmul(v1, v2))` is always the same rotation as `qqmul(v2q(v1), v2q(v2))`.
"""
vvmul(v1, v2) = q2v(qqmul(v2q(v1), v2q(v2)))

export q2r

_checkorder(order) =
  order in (:sxyz, :xyzs) ||
  throw(ArgumentError("order must be :sxyz or :xyzs, got $(repr(order))"))

"""
    q2r(q; order = :sxyz)

Rotation matrix of the unit quaternion `q`, whose elements are stored in the given `order`:
`:sxyz` or `:xyzs`.
"""
function q2r(q; order::Symbol = :sxyz)
  _checkorder(order)
  p = _quat(q)
  s, x, y, z = order === :sxyz ? p : p[SA[4, 1, 2, 3]]
  return SA[
    1-2*(y^2+z^2) 2*(x*y-s*z) 2*(x*z+s*y)
    2*(x*y+s*z) 1-2*(x^2+z^2) 2*(y*z-s*x)
    2*(x*z-s*y) 2*(y*z+s*x) 1-2*(x^2+y^2)
  ]
end

export r2q

"""
    r2q(R; check = false, tol = 20, order = :sxyz, shortest = false)

Unit quaternion of the rotation matrix `R`, with its elements in the given `order`: `:sxyz`
or `:xyzs`.

The element of largest magnitude is positive, so the scalar part can be negative for
rotations of more than 120°. Set `shortest` to make the scalar part non-negative.
With `check`, throw a `DomainError` if `R` is not a rotation matrix.
"""
function r2q(
  R::AbstractMatrix;
  check::Bool = false,
  tol::Real = 20,
  order::Symbol = :sxyz,
  shortest::Bool = false,
)
  _checkorder(order)
  A = _smat(Val(3), R)
  check && !isR(A; tol) && throw(DomainError(R, "not a valid rotation matrix"))
  q = _shepperd(A)
  shortest && (q = qpositive(q))
  return order === :sxyz ? q : q[SA[2, 3, 4, 1]]
end

# Shepperd's method: solve for the largest element first. It is at least 1/2, so the square
# root and the divisions are well conditioned for every rotation.
function _shepperd(R)
  a, b, c = R[1, 1], R[2, 2], R[3, 3]
  t = a + b + c
  if t >= max(a, b, c)
    w = 2 * sqrt(1 + t)
    return SA[w/4, (R[3, 2]-R[2, 3])/w, (R[1, 3]-R[3, 1])/w, (R[2, 1]-R[1, 2])/w]
  elseif a >= max(b, c)
    w = 2 * sqrt(1 + a - b - c)
    return SA[(R[3, 2]-R[2, 3])/w, w/4, (R[2, 1]+R[1, 2])/w, (R[1, 3]+R[3, 1])/w]
  elseif b >= c
    w = 2 * sqrt(1 - a + b - c)
    return SA[(R[1, 3]-R[3, 1])/w, (R[2, 1]+R[1, 2])/w, w/4, (R[3, 2]+R[2, 3])/w]
  else
    w = 2 * sqrt(1 - a - b + c)
    return SA[(R[2, 1]-R[1, 2])/w, (R[1, 3]+R[3, 1])/w, (R[3, 2]+R[2, 3])/w, w/4]
  end
end

export qslerp

"""
    qslerp(q0, q1, s; shortest = false, tol = 20)

Spherical linear interpolation between unit quaternions, from `q0` at `s = 0` to `q1` at
`s = 1`. With `shortest`, take the shorter way around, which negates `q0` for `0 < s < 1` if
needed.

If `q0` and `q1` are the same rotation, up to a tolerance of `tol`, so is every
interpolated value.
"""
function qslerp(q0, q1, s::Real; shortest::Bool = false, tol::Real = 20)
  0 <= s <= 1 || throw(DomainError(s, "s must be in the interval [0, 1]"))
  T = float(promote_type(eltype(_quat(q0)), eltype(_quat(q1)), typeof(s)))
  a, b = SVector{4,T}(_quat(q0)), SVector{4,T}(_quat(q1))
  s == 0 && return a
  s == 1 && return b
  c = dot(a, b)
  if shortest && c < 0
    a, c = -a, -c
  end
  # u is the unit quaternion orthogonal to a on the great circle through a and b. Unlike the
  # sin((1-s)θ)/sin(θ) weights, this form does not blow up as θ approaches π.
  d = b - c * a
  sinθ = _length(d)
  # The same rotation. The first-order term keeps the derivatives, unless b is -a and the
  # way is undefined.
  sinθ > _atol(T, tol) || return c > 0 ? a + s * d : a
  u = d / sinθ
  # Near θ = π the rounding error of c leaves part of a in u, so remove it once more.
  u -= dot(a, u) * a
  u /= norm(u)
  sinsθ, cossθ = sincos(s * atan(sinθ, c))
  return cossθ * a + sinsθ * u
end

export qrand

"""
    qrand([rng], [T = Float64]; theta_range = nothing, unit = :rad)

Random unit quaternion of element type `T`, uniformly distributed over all rotations.

With `theta_range = (min, max)` the rotation angle is limited to that range, which must be
within [0, π], and the scalar part is non-negative. The distribution is uniform over the
rotations in the range.
"""
function qrand(
  rng::AbstractRNG,
  ::Type{T} = Float64;
  theta_range = nothing,
  unit::Symbol = :rad,
) where {T<:AbstractFloat}
  if theta_range === nothing
    # Shoemake's method
    u = rand(rng, T)
    s1, c1 = sincospi(2 * rand(rng, T))
    s2, c2 = sincospi(2 * rand(rng, T))
    r1, r2 = sqrt(1 - u), sqrt(u)
    return SA[r1*s1, r1*c1, r2*s2, r2*c2]
  end
  lo, hi = _thetarange(T, theta_range, unit)
  mlo, mhi = _xmsinx(lo), _xmsinx(hi)
  θ = clamp(_invxmsinx(mlo + rand(rng, T) * (mhi - mlo)), lo, hi)
  sh, ch = sincos(θ / 2)
  # uniformly distributed axis
  z = 2 * rand(rng, T) - 1
  sφ, cφ = sincospi(2 * rand(rng, T))
  r = sqrt(1 - z^2)
  return SA[ch, sh*r*cφ, sh*r*sφ, sh*z]
end
qrand(::Type{T} = Float64; kw...) where {T<:AbstractFloat} =
  qrand(Random.default_rng(), T; kw...)

function _thetarange(::Type{T}, range, unit) where {T}
  unit in (:rad, :deg) ||
    throw(ArgumentError("unit must be :rad or :deg, got $(repr(unit))"))
  length(range) == 2 || throw(DimensionMismatch("theta_range must have 2 elements"))
  lo, hi = T(range[1]), T(range[2])
  top = unit === :deg ? T(180) : T(π)
  0 <= lo <= hi <= top ||
    throw(DomainError(range, "theta_range must be increasing and within [0, π]"))
  return unit === :deg ? (T(π) * (lo / 180), T(π) * (hi / 180)) : (lo, hi)
end

# The density of the rotation angle θ of a uniform random rotation is proportional to
# sin²(θ/2), so its CDF is (θ - sin θ) / π.

"`x - sin(x)`, using the Taylor series where the subtraction would cancel."
function _xmsinx(x::T) where {T<:AbstractFloat}
  x > T(0.5) && return x - sin(x)
  y = x^2
  p = 1 - y / 110 * (1 - y / 156 * (1 - y / 210))
  return x * y / 6 * (1 - y / 20 * (1 - y / 42 * (1 - y / 72 * p)))
end

"Solve `θ - sin(θ) = m` for θ in [0, π]."
function _invxmsinx(m::T) where {T<:AbstractFloat}
  θ = cbrt(6 * m) # exact as m → 0, at most 16% low at π
  iszero(θ) && return θ
  # Newton's method converges to machine precision in 4 steps from there
  for _ in 1:5
    θ -= (_xmsinx(θ) - m) / (2 * sin(θ / 2)^2)
  end
  return θ
end

export qdot, qdotb

"""
    qdot(q, ω)

Rate of change of the unit quaternion `q` for an angular velocity `ω` in the world frame.
"""
function qdot(q, ω)
  return qqmul(qpure(ω), q) / 2
end

"""
    qdotb(q, ω)

Rate of change of the unit quaternion `q` for an angular velocity `ω` in the body frame.
"""
function qdotb(q, ω)
  return qqmul(q, qpure(ω)) / 2
end

export qangle

"""
    qangle(q1, q2)

Smallest rotation angle, in [0, π], between the orientations of two unit quaternions.
"""
function qangle(q1, q2)
  a, b = _quat(q1), _quat(q2)
  # q and -q are the same rotation
  lo, hi = minmax(_length(a - b), _length(a + b))
  return 4 * atan(lo, hi)
end

# `1 - abs(dot(q1, q2))` for unit quaternions, accurate and smooth for small angles.
_chorddist(q1, q2) = min(sum(abs2, q1 - q2), sum(abs2, q1 + q2)) / 2

export q2str, qprint

"""
    q2str(q; delim = ("<", ">"), fmt = "% .4f")

Compact string form of a quaternion, `s < x, y, z >`. `fmt` is a printf format for one
element.
"""
function q2str(q; delim = ("<", ">"), fmt = "% .4f")
  f = fmt isa Printf.Format ? fmt : Printf.Format(fmt)
  s, x, y, z = map(e -> Printf.format(f, e), _quat(q))
  return "$s $(delim[1]) $x, $y, $z $(delim[2])"
end

"""
    qprint([io = stdout], q; delim = ("<", ">"), fmt = "% .4f")

Print a quaternion on one line, see [`q2str`](@ref).
"""
qprint(io::IO, q; kw...) = println(io, q2str(q; kw...))
qprint(q; kw...) = qprint(stdout, q; kw...)

end # module
