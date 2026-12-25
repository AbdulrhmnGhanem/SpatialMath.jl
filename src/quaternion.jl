# Quaternions and unit quaternions, wrapping the functions of the Quaternions module.
#
# Every operation unwraps to a 4-vector with `vec(q)`, scalar part first, calls the
# functional layer and wraps the result with the constructors that take `unchecked`.

using .Quaternions: qunit

"Four numbers, scalar part first."
const _Vec4 = Union{AbstractVector{<:Real},NTuple{4,Real}}

for Q in (:Quaternion, :UnitQuaternion)
  @eval function $Q(p::StaticVector{4,T}, ::Unchecked) where {T<:Real}
    return $Q{_elt(T)}(p[1], SA[p[2], p[3], p[4]], unchecked)
  end
end

"""
    Quaternion(s, v)
    Quaternion(s, x, y, z)
    Quaternion(q)

Quaternion with scalar part `s` and vector part `v = (x, y, z)`. `q` holds all four
elements, scalar part first, or is any other quaternion.

`Quaternion(q::UnitQuaternion)` forgets that `q` has unit length.
"""
Quaternion(s::Real, v) = Quaternion(vcat(SA[s], Quaternions._svec(Val(3), v)), unchecked)
Quaternion(s::Real, x::Real, y::Real, z::Real) = Quaternion((s, x, y, z))
Quaternion(q::_Vec4) = Quaternion(Quaternions._quat(q), unchecked)
Quaternion(q::AbstractQuaternion) = Quaternion(vec(q), unchecked)

"""
    UnitQuaternion(s, v)
    UnitQuaternion(s, x, y, z)
    UnitQuaternion(q)

Unit quaternion along the given quaternion, see [`Quaternion`](@ref) for the arguments.

The elements are normalised and, as `q` and `-q` are the same rotation, negated if needed to
make the scalar part non-negative. Use `normalize(Quaternion(...))` to keep the sign. Throws
a `DomainError` if the length is (nearly) zero.
"""
UnitQuaternion(s::Real, v) = UnitQuaternion(Quaternion(s, v))
UnitQuaternion(s::Real, x::Real, y::Real, z::Real) = UnitQuaternion((s, x, y, z))
UnitQuaternion(q::_Vec4) = UnitQuaternion(qunit(q), unchecked)
UnitQuaternion(q::Quaternion) = UnitQuaternion(vec(q))
UnitQuaternion(q::UnitQuaternion) = q

export Pure

"""
    Pure(Quaternion, v)

Pure quaternion: zero scalar part and vector part `v`.
"""
Pure(::Type{Q}, v) where {Q<:Quaternion} = Q(Quaternion(Quaternions.qpure(v), unchecked))

"""
    vec(q; order = :sxyz)

Elements of a quaternion as a static 4-vector, scalar part first, or last if `order` is
`:xyzs`.
"""
function Base.vec(q::AbstractQuaternion; order::Symbol = :sxyz)
  Quaternions._checkorder(order)
  s, (x, y, z) = q.s, q.v
  return order === :sxyz ? SA[s, x, y, z] : SA[x, y, z, s]
end

"""
    real(q)

Scalar part of a quaternion. The vector part is [`vec3`](@ref).
"""
Base.real(q::AbstractQuaternion) = q.s

"""
    matrix(q)

4×4 matrix form of a quaternion, such that `matrix(q1) * vec(q2) == vec(q1 * q2)`. The
rotation matrix of a unit quaternion is [`rotation`](@ref).
"""
matrix(q::AbstractQuaternion) = Quaternions.qmatrix(vec(q))

# Comparison. `==` and `hash` go by the elements, so they agree for both types.

"""
    q1 == q2

Test whether all elements are exactly equal. The unit quaternions `q` and `-q` are the same
rotation but aren't `==`, as they have a different `hash`; compare rotations with `≈`.
"""
Base.:(==)(p::AbstractQuaternion, q::AbstractQuaternion) = vec(p) == vec(q)
Base.isequal(p::AbstractQuaternion, q::AbstractQuaternion) = isequal(vec(p), vec(q))
Base.hash(q::AbstractQuaternion, h::UInt) = hash(vec(q), hash(:Quaternion, h))

"""
    q1 ≈ q2
    isapprox(q1, q2; atol, rtol)

Approximate equality of the elements. Two unit quaternions are compared as rotations, so
that `q ≈ -q`.
"""
Base.isapprox(p::AbstractQuaternion, q::AbstractQuaternion; kwargs...) =
  isapprox(vec(p), vec(q); kwargs...)
Base.isapprox(p::UnitQuaternion, q::UnitQuaternion; kwargs...) =
  isapprox(vec(p), vec(q); kwargs...) || isapprox(vec(p), -vec(q); kwargs...)

for Q in (:Quaternion, :UnitQuaternion)
  @eval begin
    Base.one(::Type{$Q}) = one($Q{Float64})
    Base.one(::Type{$Q{T}}) where {T<:Real} = $Q(Quaternions.qeye(T), unchecked)
    Base.one(::$Q{T}) where {T} = one($Q{T})
  end
end
Base.copy(q::AbstractQuaternion) = q # immutable
Base.zero(::Type{Quaternion}) = zero(Quaternion{Float64})
Base.zero(::Type{Quaternion{T}}) where {T<:Real} = Quaternion(zero(SVector{4,T}), unchecked)
Base.zero(::Quaternion{T}) where {T} = zero(Quaternion{T})

# Conversion between element types, and from unit to general quaternions. The other way
# normalises, so it needs an explicit constructor.
for Q in (:Quaternion, :UnitQuaternion)
  @eval begin
    $Q{T}(q::$Q) where {T<:Real} = $Q{T}(q.s, q.v, unchecked)
    $Q{T}(args...; kwargs...) where {T<:Real} = $Q{T}($Q(args...; kwargs...))
    Base.convert(::Type{$Q{T}}, q::$Q) where {T<:Real} = $Q{T}(q)
    Base.convert(::Type{$Q}, q::$Q) = q
    Base.promote_rule(::Type{$Q{T}}, ::Type{$Q{S}}) where {T,S} = $Q{promote_type(T, S)}
  end
end
Base.convert(::Type{Quaternion{T}}, q::UnitQuaternion) where {T<:Real} = Quaternion{T}(q)
Base.convert(::Type{Quaternion}, q::UnitQuaternion) = Quaternion(q)
Base.promote_rule(::Type{Quaternion{T}}, ::Type{UnitQuaternion{S}}) where {T,S} =
  Quaternion{promote_type(T, S)}

# Linear operations. Except for the sign, they don't keep unit length.
Base.:+(p::AbstractQuaternion, q::AbstractQuaternion) =
  Quaternion(vec(p) + vec(q), unchecked)
Base.:-(p::AbstractQuaternion, q::AbstractQuaternion) =
  Quaternion(vec(p) - vec(q), unchecked)
Base.:-(q::Quaternion) = Quaternion(-vec(q), unchecked)
Base.:-(q::UnitQuaternion) = UnitQuaternion(-vec(q), unchecked)
Base.:*(q::AbstractQuaternion, a::Real) = Quaternion(vec(q) * a, unchecked)
Base.:*(a::Real, q::AbstractQuaternion) = Quaternion(a * vec(q), unchecked)
Base.:/(q::AbstractQuaternion, a::Real) = Quaternion(vec(q) / a, unchecked)

"""
    q1 * q2

Hamilton product. The product of two unit quaternions is a unit quaternion, the rotation by
`q2` followed by that of `q1`; any other product is a `Quaternion`.

The result isn't normalised or changed in sign. Rounding errors grow slowly with the number
of factors, and [`normalize`](@ref) removes them.
"""
Base.:*(p::AbstractQuaternion, q::AbstractQuaternion) =
  Quaternion(Quaternions.qqmul(vec(p), vec(q)), unchecked)
Base.:*(p::UnitQuaternion, q::UnitQuaternion) =
  UnitQuaternion(Quaternions.qqmul(vec(p), vec(q)), unchecked)

"""
    conj(q)

Conjugate of a quaternion, which is also the inverse of a unit quaternion.
"""
Base.conj(q::Q) where {Q<:AbstractQuaternion} = Q(q.s, -q.v, unchecked)

"""
    inv(q)

Inverse of a quaternion. Throws a `DomainError` if `q` is zero.
"""
Base.inv(q::Quaternion) = Quaternion(Quaternions.qinv(vec(q)), unchecked)
Base.inv(q::UnitQuaternion) = conj(q)

"""
    q1 / q2

Product of `q1` and the inverse of `q2`.
"""
Base.:/(p::AbstractQuaternion, q::AbstractQuaternion) = p * inv(q)

"""
    q1 \\ q2

Product of the inverse of `q1` and `q2`.
"""
Base.:\(p::AbstractQuaternion, q::AbstractQuaternion) = inv(p) * q

"""
    q^n

Integer power of a quaternion. A negative power is a power of the inverse.
"""
Base.:^(q::Quaternion, n::Integer) = Quaternion(Quaternions.qpow(vec(q), n), unchecked)
Base.:^(q::UnitQuaternion, n::Integer) =
  UnitQuaternion(Quaternions.qpow(vec(q), n), unchecked)

"""
    dot(q1, q2)

Inner product of two quaternions.
"""
LinearAlgebra.dot(p::AbstractQuaternion, q::AbstractQuaternion) = dot(vec(p), vec(q))

"""
    norm(q)

Length of a quaternion.
"""
LinearAlgebra.norm(q::AbstractQuaternion) = norm(vec(q))

"""
    abs2(q)

Squared length of a quaternion.
"""
Base.abs2(q::AbstractQuaternion) = dot(q, q)

"""
    normalize(q)

Unit quaternion along `q`, with the same sign, so that `q ≈ norm(q) * normalize(q)`. Throws
a `DomainError` if the length is (nearly) zero.
"""
function LinearAlgebra.normalize(q::AbstractQuaternion)
  u = UnitQuaternion(vec(q))
  return dot(u, q) < 0 ? -u : u
end

# Below this squared angle, Taylor series replace divisions by the angle. This keeps
# derivatives finite at zero.
# Symbolic numbers use the closed forms, as comparing them doesn't give a Bool.
_smallsq(x) = (x < sqrt(eps(typeof(float(x))))) === true || iszero(x)

"`(cos(θ), sin(θ) / θ)` for `x = θ²`."
function _cossinc(x::Real)
  _smallsq(x) && return 1 - x / 2 * (1 - x / 12), 1 - x / 6 * (1 - x / 20)
  θ = sqrt(x)
  return cos(θ), sin(θ) / θ
end

"Vector part of the logarithm of a quaternion: its axis times half the rotation angle."
function _logvec(q::AbstractQuaternion)
  s, v = q.s, q.v
  x = dot(v, v)
  if s > 0 && _smallsq(x / s^2)
    r = x / s^2
    return v * ((1 - r / 3 * (1 - 3 * r / 5)) / s)
  end
  n = TransformsND._length(v)
  return n > 0 ? v * (atan(n, s) / n) : zero(v / one(n))
end

"""
    exp(q)

Exponential of a quaternion. It has unit length if `q` is pure, but is always a
`Quaternion`: `UnitQuaternion(exp(q))` is the rotation by `2 * norm(q)` about `vec3(q)`.
See also [`from_eulervec`](@ref).
"""
function Base.exp(q::AbstractQuaternion)
  c, k = _cossinc(dot(q.v, q.v))
  r = exp(q.s)
  return Quaternion(r * c, (r * k) * q.v)
end

"""
    log(q)

Principal logarithm of a quaternion: scalar part `log(norm(q))`, and a vector part no longer
than π. It is the inverse of `exp`, and it is pure for a unit quaternion.

A negative real quaternion has no unique logarithm. Its vector part is then returned as
zero, so `exp(log(q))` is `-q` in that case only.
"""
Base.log(q::Quaternion) = Quaternion(log(norm(q)), _logvec(q))
Base.log(q::UnitQuaternion) = Pure(Quaternion, _logvec(q))

# Valid Julia code. Unit quaternions change by rounding when it is evaluated.
function Base.show(io::IO, q::AbstractQuaternion)
  print(io, nameof(typeof(q)), "(")
  join(io, (repr(x; context = io) for x in vec(q)), ", ")
  return print(io, ")")
end

_delim(::Quaternion) = ("<", ">")
_delim(::UnitQuaternion) = ("<<", ">>")

function Base.show(io::IO, ::MIME"text/plain", q::AbstractQuaternion{T}) where {T}
  (get(io, :compact, false) || !(T <: AbstractFloat)) && return show(io, q)
  return print(io, typeof(q), ": ", Quaternions.q2str(vec(q); delim = _delim(q)))
end

# Conversion to and from rotation matrices and 3D poses.

"""
Unit quaternion of a 3×3 rotation matrix, with a non-negative scalar part. A half turn has a
scalar part of zero up to rounding, so there it is the largest element that is positive.
"""
function _fromR(R)
  q = normalize(Quaternions.r2q(R)) # `R` may be only nearly orthogonal
  flip = q[1] < -20 * eps(typeof(q[1]))
  return UnitQuaternion(flip ? -q : q, unchecked)
end

"""
    UnitQuaternion(X)
    UnitQuaternion(R; check = true)

Unit quaternion of the rotation of an `SO3` or `SE3`, or of a 3×3 rotation matrix or 4×4
homogeneous transform. The scalar part is non-negative, up to rounding for a half turn. Any
translation is ignored.
"""
UnitQuaternion(X::Union{SO3,SE3}) = _fromR(rotation(X))
function UnitQuaternion(R::AbstractMatrix{<:Real}; check::Bool = true)
  size(R) == (4, 4) && return UnitQuaternion(SE3(R; check))
  return UnitQuaternion(SO3(R; check))
end

rotation(q::UnitQuaternion) = Quaternions.q2r(vec(q))

"""
    SO3(q::UnitQuaternion)

Orientation with the same rotation as `q`.
"""
SO3(q::UnitQuaternion) = SO3(rotation(q), unchecked)

"""
    SE3(q::UnitQuaternion, t = (0, 0, 0))

Pose with the same rotation as `q` and translation `t`.
"""
SE3(q::UnitQuaternion) = SE3(r2t(rotation(q)), unchecked)
SE3(q::UnitQuaternion, t) = SE3(rt2tr(rotation(q), t), unchecked)

"""
    Rx(UnitQuaternion, θ; unit = :rad)

Unit quaternion of a rotation by `θ` about the x-axis. The scalar part is `cos(θ/2)`, which
is negative for angles between π and 3π.
"""
function Rx(::Type{Q}, θ::Real; unit::Symbol = :rad) where {Q<:UnitQuaternion}
  s, c = Transforms3D._sincos(θ / 2, unit)
  return Q(UnitQuaternion(SA[c, s, zero(s), zero(s)], unchecked))
end

"""
    Ry(UnitQuaternion, θ; unit = :rad)

Unit quaternion of a rotation by `θ` about the y-axis, see [`Rx`](@ref).
"""
function Ry(::Type{Q}, θ::Real; unit::Symbol = :rad) where {Q<:UnitQuaternion}
  s, c = Transforms3D._sincos(θ / 2, unit)
  return Q(UnitQuaternion(SA[c, zero(s), s, zero(s)], unchecked))
end

"""
    Rz(UnitQuaternion, θ; unit = :rad)

Unit quaternion of a rotation by `θ` about the z-axis, see [`Rx`](@ref).
"""
function Rz(::Type{Q}, θ::Real; unit::Symbol = :rad) where {Q<:UnitQuaternion}
  s, c = Transforms3D._sincos(θ / 2, unit)
  return Q(UnitQuaternion(SA[c, zero(s), zero(s), s], unchecked))
end

"""
    from_rpy(UnitQuaternion, roll, pitch, yaw; unit = :rad, order = :zyx)
    from_rpy(UnitQuaternion, rpy; unit = :rad, order = :zyx)

Unit quaternion from roll-pitch-yaw angles, with a non-negative scalar part. `order` is
`:zyx`, `:xyz` or `:yxz`.
"""
from_rpy(
  ::Type{Q},
  angles...;
  unit::Symbol = :rad,
  order::Symbol = :zyx,
) where {Q<:UnitQuaternion} = Q(_fromR(Transforms3D.rpy2r(angles...; unit, order)))

"""
    from_euler(UnitQuaternion, φ, θ, ψ; unit = :rad)
    from_euler(UnitQuaternion, eul; unit = :rad)

Unit quaternion from ZYZ Euler angles, with a non-negative scalar part.
"""
from_euler(::Type{Q}, angles...; unit::Symbol = :rad) where {Q<:UnitQuaternion} =
  Q(_fromR(Transforms3D.eul2r(angles...; unit)))

"""
    from_oa(UnitQuaternion, o, a)

Unit quaternion from the orientation vector `o` and approach vector `a`, which are the
directions of the rotated y- and z-axes.
"""
from_oa(::Type{Q}, o, a) where {Q<:UnitQuaternion} = Q(_fromR(Transforms3D.oa2r(o, a)))

"""
    from_angvec(UnitQuaternion, θ, v; unit = :rad)

Unit quaternion of a rotation by `θ` about the direction of `v`. The scalar part is
`cos(θ/2)`. `v` can only be zero if `θ` is, up to rounding.
"""
function from_angvec(
  ::Type{Q},
  θ::Real,
  v;
  unit::Symbol = :rad,
) where {Q<:UnitQuaternion}
  s, c = Transforms3D._sincos(θ / 2, unit)
  w = Quaternions._svec(Val(3), v)
  noaxis = iszero(w) && Vectors.isnearzero(Transforms3D._lie_torad(θ, unit))
  u = noaxis ? w / one(s) : Vectors.unitvec(w)
  return Q(UnitQuaternion(vcat(SA[c], s * u), unchecked))
end

"""
    from_eulervec(UnitQuaternion, ω)

Unit quaternion of a rotation by the angle `norm(ω)` about the direction of `ω`.
Inverse of [`eulervec`](@ref) for angles up to π.
"""
function from_eulervec(::Type{Q}, ω) where {Q<:UnitQuaternion}
  h = float(Quaternions._svec(Val(3), ω)) / 2
  c, k = _cossinc(dot(h, h))
  return Q(UnitQuaternion(vcat(SA[c], k * h), unchecked))
end

"""
    q * p

Rotate the point `p`, or each column of a matrix of points, by the unit quaternion `q`.
"""
Base.:*(q::UnitQuaternion, p::Union{AbstractVector{<:Real},NTuple{3,Real}}) =
  Quaternions.qvmul(vec(q), p)
Base.:*(q::UnitQuaternion, p::AbstractMatrix{<:Real}) = SO3(q) * p

"""
    rpy(q::UnitQuaternion; unit = :rad, order = :zyx)

Roll-pitch-yaw angles `[roll, pitch, yaw]`. At gimbal lock roll is zero.
"""
rpy(q::UnitQuaternion; unit::Symbol = :rad, order::Symbol = :zyx) =
  Transforms3D.tr2rpy(rotation(q); unit, order)

"""
    euler(q::UnitQuaternion; unit = :rad, flip = false)

ZYZ Euler angles `[φ, θ, ψ]`, with `θ ≥ 0`, or `θ ≤ 0` if `flip` is set.
"""
euler(q::UnitQuaternion; unit::Symbol = :rad, flip::Bool = false) =
  Transforms3D.tr2eul(rotation(q); unit, flip)

"""
    angvec(q::UnitQuaternion; unit = :rad) -> (θ, v)

Rotation angle `θ` in [0, π] and unit vector `v` along the axis, which is zero if `θ` is.
"""
function angvec(q::UnitQuaternion; unit::Symbol = :rad)
  p = Quaternions.qpositive(vec(q))
  v = p[SA[2, 3, 4]]
  n = TransformsND._length(v)
  θ = Transforms3D._fromrad(2 * atan(n, p[1]), unit)
  return θ, n > 0 ? v / n : zero(v)
end

"""
    eulervec(q::UnitQuaternion)

Rotation axis times the rotation angle, which is in [0, π].
Inverse of [`from_eulervec`](@ref).
"""
eulervec(q::UnitQuaternion) =
  2 * _logvec(UnitQuaternion(Quaternions.qpositive(vec(q)), unchecked))

"""
    angdist(q1, q2; metric = 4)

Distance between the rotations of two unit quaternions. It is zero for `q` and `-q`. With
`d = abs(dot(q1, q2))` and the angle `θ` of the rotation between them, `metric` is one of

- `0`: `1 - d`, in [0, 1]
- `1`, `2` or `3`: `acos(d) = θ/2`, in [0, π/2]
- `4`: `acos(2d^2 - 1) = θ`, in [0, π]

The default is the angle of the rotation, as for `SO3` and `SE3`. The default of the Python
toolbox is `metric = 3`, *half* that angle. All metrics are accurate for small angles.
"""
function angdist(p::UnitQuaternion, q::UnitQuaternion; metric::Integer = 4)
  metric in 0:4 || throw(ArgumentError("metric must be 0 to 4, got $metric"))
  metric == 0 && return Quaternions._chorddist(vec(p), vec(q))
  θ = Quaternions.qangle(vec(p), vec(q))
  return metric == 4 ? θ : θ / 2
end

"""
    interp(q1, q2, s; shortest = true)
    interp(q, s; shortest = true)

Spherical linear interpolation (slerp) between unit quaternions, from `q1` at `s = 0` to
`q2` at `s = 1`. Without `q1`, start from the identity. Throws a `DomainError` unless
`0 ≤ s ≤ 1`.

By default the rotation takes the shorter way around. With `shortest = false` it takes the
great circle arc between the elements of `q1` and `q2`, so the way depends on their signs.
"""
interp(p::UnitQuaternion, q::UnitQuaternion, s::Real; shortest::Bool = true) =
  UnitQuaternion(Quaternions.qslerp(vec(p), vec(q), s; shortest), unchecked)
interp(q::UnitQuaternion, s::Real; shortest::Bool = true) = interp(one(q), q, s; shortest)

export qdot, qdotb, increment

using .Quaternions: qdot, qdotb

"""
    qdot(q::UnitQuaternion, ω)

Rate of change of `q`, a `Quaternion`, for an angular velocity `ω` in the world frame.
"""
Quaternions.qdot(q::UnitQuaternion, ω) = Quaternion(qdot(vec(q), ω), unchecked)

"""
    qdotb(q::UnitQuaternion, ω)

Rate of change of `q`, a `Quaternion`, for an angular velocity `ω` in the body frame.
"""
Quaternions.qdotb(q::UnitQuaternion, ω) = Quaternion(qdotb(vec(q), ω), unchecked)

"""
    increment(q::UnitQuaternion, ω; normalize = false)

Rotate `q` by the Euler vector `ω`, given in the body frame: an angle `norm(ω)` about the
direction of `ω`. Returns a new unit quaternion, with rounding errors in its length removed
if `normalize` is set.
"""
function increment(q::UnitQuaternion, ω; normalize::Bool = false)
  p = q * from_eulervec(UnitQuaternion, ω)
  return normalize ? LinearAlgebra.normalize(p) : p
end

"""
    rand([rng], UnitQuaternion, [dims]; theta_range = nothing, unit = :rad)

Random unit quaternion, uniformly distributed over all rotations, with a non-negative scalar
part. `theta_range = (min, max)` limits the rotation angle to a range within [0, π]; it
can't be combined with `dims`.
"""
function Random.rand(
  rng::AbstractRNG,
  ::Type{UnitQuaternion{T}};
  theta_range = nothing,
  unit::Symbol = :rad,
) where {T<:AbstractFloat}
  q = Quaternions.qrand(rng, T; theta_range, unit)
  return UnitQuaternion(Quaternions.qpositive(q), unchecked)
end
Random.rand(rng::AbstractRNG, ::Type{UnitQuaternion}; kwargs...) =
  rand(rng, UnitQuaternion{Float64}; kwargs...)
Random.rand(Q::Type{<:UnitQuaternion}; kwargs...) = rand(Random.default_rng(), Q; kwargs...)

# Arrays of random values
Random.rand(
  rng::AbstractRNG,
  ::Random.SamplerType{UnitQuaternion{T}},
) where {T<:AbstractFloat} = rand(rng, UnitQuaternion{T})
Random.rand(rng::AbstractRNG, ::Type{UnitQuaternion}, dims::Dims) =
  rand(rng, UnitQuaternion{Float64}, dims)

"""
    from_two_vectors(UnitQuaternion; x, y, z)
    from_two_vectors(UnitQuaternion, v1, v2)

Unit quaternion from the directions of two axes, or the smallest rotation that takes the
direction of `v1` to that of `v2`. The arguments are those of the method for `SO3`.
"""
from_two_vectors(::Type{Q}, args...; kwargs...) where {Q<:UnitQuaternion} =
  Q(UnitQuaternion(from_two_vectors(SO3, args...; kwargs...)))

"""
    strline(q::AbstractQuaternion; label = "", fmt = "% .4f")

Compact string for a quaternion, such as `" 1.0000 <  0.0000,  0.0000,  0.0000 >"`, with
double brackets for a unit quaternion. `fmt` is the `Printf` format of each element.
"""
function strline(q::AbstractQuaternion; label::AbstractString = "", kwargs...)
  s = Quaternions.q2str(vec(q); delim = _delim(q), kwargs...)
  return isempty(label) ? s : "$label: $s"
end

"""
    printline([io = stdout], q::AbstractQuaternion; kwargs...)

Print a quaternion on a single line. The options are those of [`strline`](@ref).
"""
printline(io::IO, q::AbstractQuaternion; kwargs...) = println(io, strline(q; kwargs...))
printline(q::AbstractQuaternion; kwargs...) = printline(stdout, q; kwargs...)

"""
    mean(qs::AbstractArray{<:UnitQuaternion}; tol = 20)

Mean rotation of an array of unit quaternions, as for an array of `SO3`. The signs of the
quaternions don't matter.
"""
Statistics.mean(qs::AbstractArray{<:UnitQuaternion}; tol::Real = 20) =
  UnitQuaternion(Statistics.mean(map(SO3, qs); tol))
