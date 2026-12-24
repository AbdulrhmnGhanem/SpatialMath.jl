"""
Functions on quaternions stored as 4-element `SVector`s, scalar first: `[s, x, y, z]`.

Inputs can be any 4-element vector or tuple. Tolerances `tol` are in units of `eps` of the
element type.
"""
module Quaternions

using LinearAlgebra: dot, norm
using Random: Random, AbstractRNG
using StaticArrays: SA, SVector

using ..TransformsND: _smat, _svec, isR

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

end # module
