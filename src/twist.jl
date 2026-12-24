# Twists: elements of se(2) and se(3), stored as [v; ω].
#
# In this module the name `Vector` refers to the submodule, so arrays use `Base.Vector`.

using .Transforms2D: _torad, tr2adjoint2, trexp2, trlog2
using .Transforms3D: tr2adjoint, trexp, trlog
using .Vectors: unitvec
import .Geometry2D: theta
import .Vectors: isunittwist

export linear, angular

const _VecLike = Union{AbstractVector{<:Real},Tuple{Vararg{Real}}}

for (P, N, G) in ((:Twist2, 3, :SE2), (:Twist3, 6, :SE3))
  @eval begin
    $P(S::StaticVector{$N,T}, ::Unchecked) where {T<:Real} = $P{_elt(T)}(S, unchecked)
    $P(S::_VecLike) = $P(TransformsND._svec(Val($N), S), unchecked)
    function $P(A::AbstractMatrix{T}; check::Bool = true) where {T<:Real}
      size(A) == ($(N == 3 ? 3 : 4), $(N == 3 ? 3 : 4)) ||
        throw(DimensionMismatch(string("wrong matrix size for ", $P, ": ", size(A))))
      check && _checkable(T) && _checkse(A, $G)
      return $P(vexa(A), unchecked)
    end

    $P(S::$P) = S
    $P{T}(S::$P) where {T<:Real} = $P{T}(S.S, unchecked)
    $P{T}(x; kwargs...) where {T<:Real} = $P{T}($P(x; kwargs...))
    $P{T}(v, ω) where {T<:Real} = $P{T}($P(v, ω))
    Base.convert(::Type{$P{T}}, S::$P) where {T<:Real} = $P{T}(S)
    Base.promote_rule(::Type{$P{T}}, ::Type{$P{S}}) where {T,S} = $P{promote_type(T, S)}
  end
end

"""
    Twist2(S)
    Twist2(v, ω)
    Twist2(A; check = true)
    Twist2(X::SE2)

Twist in 2D from the 3-vector `[vx, vy, ω]`, from its translational part `v` and rotational
part `ω`, from an se(2) matrix, or from a pose, of which it is the logarithm. `check` tests
that the matrix `A` is augmented skew-symmetric; for an SE(2) matrix use `Twist2(SE2(A))`.
"""
Twist2(v::_VecLike, ω::Real) =
  Twist2(vcat(TransformsND._svec(Val(2), v), SA[ω]), unchecked)

"""
    Twist3(S)
    Twist3(v, ω)
    Twist3(A; check = true)
    Twist3(X::SE3)

Twist in 3D from the 6-vector `[v; ω]`, from its translational part `v` and rotational part
`ω`, from an se(3) matrix, or from a pose, of which it is the logarithm. `check` tests that
the matrix `A` is augmented skew-symmetric; for an SE(3) matrix use `Twist3(SE3(A))`.
"""
Twist3(v::_VecLike, ω::_VecLike) =
  Twist3(vcat(TransformsND._svec(Val(3), v), TransformsND._svec(Val(3), ω)), unchecked)

function _checkse(A, G)
  n = size(A, 1)
  isskew(t2r(A); tol = _validtol(A)) && all(j -> iszero(A[n, j]), 1:n) && return nothing
  throw(DomainError(A, "not an augmented skew-symmetric matrix; for a pose use $G(A)"))
end

"""
    linear(S)

Translational part `v` of the twist `S = [v; ω]`.
"""
linear(S::Twist2) = S.S[SA[1, 2]]
linear(S::Twist3) = S.S[SA[1, 2, 3]]

"""
    angular(S)

Rotational part `ω` of the twist `S = [v; ω]`: a scalar in 2D, a 3-vector in 3D.
"""
angular(S::Twist2) = S.S[3]
angular(S::Twist3) = S.S[SA[4, 5, 6]]

"""
    vec(S)

The twist as a static vector `[v; ω]`.
"""
Base.vec(S::AbstractTwist) = S.S

"""
    matrix(S)

The twist as an augmented skew-symmetric matrix, an element of se(2) or se(3).
"""
matrix(S::AbstractTwist) = skewa(S.S)
TransformsND.skewa(S::AbstractTwist) = matrix(S)

for P in (:Twist2, :Twist3)
  @eval begin
    Base.zero(::Type{$P}) = zero($P{Float64})
    Base.zero(::Type{$P{T}}) where {T<:Real} =
      $P{T}(zero(fieldtype($P{T}, :S)), unchecked)
    Base.one(::Type{P}) where {P<:$P} = zero(P)

    Base.:(==)(S::$P, U::$P) = S.S == U.S
    Base.isequal(S::$P, U::$P) = isequal(S.S, U.S)
    Base.isapprox(S::$P, U::$P; kwargs...) = isapprox(S.S, U.S; kwargs...)
    Base.hash(S::$P, h::UInt) = hash(S.S, hash($(QuoteNode(P)), h))

    Base.:*(S::$P, a::Real) = $P(S.S * a, unchecked)
    Base.:*(a::Real, S::$P) = $P(a * S.S, unchecked)
    Base.:/(S::$P, a::Real) = $P(S.S / a, unchecked)
    Base.:-(S::$P) = $P(-S.S, unchecked)
  end
end

"""
    zero(S)
    one(S)

The null twist, whose exponential is the identity pose. As twists compose under `*`, it is
also their multiplicative identity.
"""
Base.zero(S::AbstractTwist) = zero(typeof(S))
Base.one(S::AbstractTwist) = zero(typeof(S))
Base.copy(S::AbstractTwist) = S # immutable; needed by power_by_squaring

"""
    inv(S)

Twist of the inverse motion, `-S`.
"""
Base.inv(S::AbstractTwist) = -S

function Base.show(io::IO, S::AbstractTwist)
  print(io, nameof(typeof(S)), "(")
  show(io, collect(S.S))
  return print(io, ")")
end
function Base.show(io::IO, ::MIME"text/plain", S::AbstractTwist)
  get(io, :compact, false) && return show(io, S)
  println(io, typeof(S), ":")
  println(io, " v = [", join(linear(S), ", "), "]")
  ω = angular(S)
  return ω isa Real ? print(io, " ω = ", ω) : print(io, " ω = [", join(ω, ", "), "]")
end

"""
    strline(S::AbstractTwist; kwargs...)
    printline([io = stdout], S::AbstractTwist; kwargs...)

Compact single-line string for the pose `exp(S)` of a twist, and print it. The options are
those for the pose.
"""
strline(S::AbstractTwist; kwargs...) = strline(exp(S); kwargs...)
printline(io::IO, S::AbstractTwist; kwargs...) = println(io, strline(S; kwargs...))
printline(S::AbstractTwist; kwargs...) = printline(stdout, S; kwargs...)

export unit_revolute, unit_prismatic

"""
    unit_revolute(Twist2, q)
    unit_revolute(Twist3, a, q; pitch = 0)

Unit twist of a rotation about the point `q`, or about the line through `q` with direction
`a`. A nonzero `pitch` gives a screw motion, which advances by `pitch` along `a` per radian.
"""
function unit_revolute(::Type{P}, q) where {P<:Twist2}
  x, y = TransformsND._svec(Val(2), q)
  return P(SA[y, -x, one(x)], unchecked)
end
function unit_revolute(::Type{P}, a, q; pitch::Real = 0) where {P<:Twist3}
  ω = unitvec(TransformsND._svec(Val(3), a))
  return P(vcat(cross(TransformsND._svec(Val(3), q), ω) + pitch * ω, ω), unchecked)
end

"""
    unit_prismatic(Twist2, a)
    unit_prismatic(Twist3, a)

Unit twist of a translation in the direction `a`.
"""
function unit_prismatic(::Type{P}, a) where {P<:Twist2}
  v = unitvec(TransformsND._svec(Val(2), a))
  return P(SA[v[1], v[2], zero(v[1])], unchecked)
end
function unit_prismatic(::Type{P}, a) where {P<:Twist3}
  v = unitvec(TransformsND._svec(Val(3), a))
  return P(vcat(v, zero(v)), unchecked)
end

"""
    Tx(Twist2, x)
    Tx(Twist3, x)

Twist of a translation by `x` along the x-axis.
"""
Tx(::Type{P}, x::Real) where {P<:Twist2} = P(SA[x, zero(x), zero(x)], unchecked)
Tx(::Type{P}, x::Real) where {P<:Twist3} = _axistwist(P, x, 1)

"""
    Ty(Twist2, y)
    Ty(Twist3, y)

Twist of a translation by `y` along the y-axis.
"""
Ty(::Type{P}, y::Real) where {P<:Twist2} = P(SA[zero(y), y, zero(y)], unchecked)
Ty(::Type{P}, y::Real) where {P<:Twist3} = _axistwist(P, y, 2)

"""
    Tz(Twist3, z)

Twist of a translation by `z` along the z-axis.
"""
Tz(::Type{P}, z::Real) where {P<:Twist3} = _axistwist(P, z, 3)

"""
    Rx(Twist3, θ; unit = :rad)

Twist of a rotation by `θ` about the x-axis.
"""
Rx(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:Twist3} =
  _axistwist(P, _torad(θ, unit), 4)

"""
    Ry(Twist3, θ; unit = :rad)

Twist of a rotation by `θ` about the y-axis.
"""
Ry(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:Twist3} =
  _axistwist(P, _torad(θ, unit), 5)

"""
    Rz(Twist3, θ; unit = :rad)

Twist of a rotation by `θ` about the z-axis.
"""
Rz(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:Twist3} =
  _axistwist(P, _torad(θ, unit), 6)

_axistwist(::Type{P}, x::Real, k::Int) where {P<:Twist3} =
  P(SVector(ntuple(i -> i == k ? x : zero(x), Val(6))), unchecked)

export isprismatic, isrevolute, isunittwist

"Absolute tolerance for `tol` units of the machine epsilon of a twist's element type."
_twisttol(::AbstractTwist{N,T}, tol) where {N,T} = tol * TransformsND._eps(T)

"""
    isprismatic(S; tol = 20)

Test whether the twist `S` is a pure translation, that is, whether `ω` is zero. This holds
for the null twist too. `tol` is in units of eps.
"""
isprismatic(S::AbstractTwist; tol::Real = 20) = norm(angular(S)) <= _twisttol(S, tol)

"""
    isrevolute(S; tol = 20)

Test whether the twist `S` is a pure rotation about some axis, not necessarily through the
origin: `ω` is not zero and the pitch is. `tol` is in units of eps.
"""
isrevolute(S::Twist2; tol::Real = 20) = !isprismatic(S; tol)
function isrevolute(S::Twist3; tol::Real = 20)
  isprismatic(S; tol) && return false
  v, ω = linear(S), angular(S)
  # translation along the axis, relative to the size of v if that is large
  return abs(dot(v, ω)) <= _twisttol(S, tol) * norm(ω) * max(norm(v), 1)
end

"""
    isunittwist(S; tol = 20)

Test whether `S` is a unit twist: `ω` has unit length or, for a pure translation, `v` has.
`tol` is in units of eps. See [`normalize`](@ref LinearAlgebra.normalize(::AbstractTwist)).
"""
function isunittwist(S::AbstractTwist; tol::Real = 20)
  x = isprismatic(S; tol) ? linear(S) : angular(S)
  return abs(norm(x) - 1) <= _twisttol(S, tol)
end

"""
    normalize(S; tol = 20)

Unit twist along `S`, such that `S ≈ normalize(S) * theta(S)` if `S` has a rotation. If it
has none, to within `tol` units of eps, the result is a translation of unit length. Throws
a `DomainError` for the null twist.
"""
function LinearAlgebra.normalize(S::AbstractTwist; tol::Real = 20)
  isprismatic(S; tol) || return S / norm(angular(S))
  norm(linear(S)) > _twisttol(S, tol) ||
    throw(DomainError(S, "the null twist has no direction"))
  return unit_prismatic(_basetype(S), linear(S))
end
_basetype(::Twist2) = Twist2
_basetype(::Twist3) = Twist3

export theta, pitch, pole, line

"""
    theta(S)

Rotation angle of the twist, the length of `ω`, in radians. Never negative.
"""
theta(S::AbstractTwist) = norm(angular(S))

"""
    pitch(S::Twist3)

Pitch of the screw motion: translation along the axis per radian. It is zero for a pure
rotation, and `Inf` if there is no rotation.
"""
function pitch(S::Twist3{T}) where {T}
  v, ω = linear(S), angular(S)
  iszero(ω) && return convert(T, Inf)
  return dot(ω, v) / dot(ω, ω)
end

"""
    pole(S)

Point on the axis of the twist that is closest to the origin: the centre of rotation in 2D.
For a twist without rotation it is at infinity, so the result is not finite.
"""
function pole(S::Twist2)
  v = linear(S)
  return SA[-v[2], v[1]] / angular(S)
end
function pole(S::Twist3)
  v, ω = linear(S), angular(S)
  return cross(ω, v) / dot(ω, ω)
end

"""
    exp(S)
    exp(S, θ; unit = :rad)

Pose reached by the motion `S`, or by `S * θ`: the matrix exponential of the twist. If `S`
is a unit twist, `θ` is the rotation angle, or the distance if `S` is a translation. As a
distance has no angular unit, `unit = :deg` is then an error.
"""
Base.exp(S::Twist2) = SE2(trexp2(S.S), unchecked)
Base.exp(S::Twist3) = SE3(trexp(S.S), unchecked)
function Base.exp(S::AbstractTwist, θ::Real; unit::Symbol = :rad)
  unit === :deg && _checkable(eltype(S)) && isprismatic(S) &&
    throw(ArgumentError("unit = :deg makes no sense for a translation"))
  return exp(S * _torad(θ, unit))
end

SE2(S::Twist2) = exp(S)
SE3(S::Twist3) = exp(S)
SE2{T}(S::Twist2) where {T<:Real} = SE2{T}(exp(S))
Twist2(X::SE2) = Twist2(trlog2(X.A; twist = true, check = false), unchecked)
Twist3(X::SE3) = Twist3(trlog(X.A; twist = true, check = false), unchecked)

"""
    S * U
    S * X
    X * S
    S^n

Composition of twists and poses, each twist standing for the motion `exp(S)`. Two twists
give a twist, whose rotation angle is at most π; `prod` composes a vector of them. A twist and a
pose give a pose. `S^n` is the product of `n` factors `S`, or `inv(S)` if `n` is negative.

With a number, `S * a` and `a * S` scale the twist.
"""
Base.:*(S::Twist2, U::Twist2) = Twist2(exp(S) * exp(U))
Base.:*(S::Twist3, U::Twist3) = Twist3(exp(S) * exp(U))
function Base.:^(S::AbstractTwist, n::Integer)
  return n < 0 ? Base.power_by_squaring(inv(S), -n) : Base.power_by_squaring(S, n)
end
Base.:*(S::Twist2, X::SE2) = exp(S) * X
Base.:*(S::Twist3, X::SE3) = exp(S) * X
Base.:*(X::SE2, S::Twist2) = X * exp(S)
Base.:*(X::SE3, S::Twist3) = X * exp(S)

"""
    Ad(S)

Adjoint matrix (3×3 or 6×6) of the pose `exp(S)`: it maps twists `[v; ω]` between frames.
Equal to `exp(ad(S))`.
"""
Ad(S::Twist2) = tr2adjoint2(trexp2(S.S))
Ad(S::Twist3) = tr2adjoint(trexp(S.S))

"""
    ad(S)

Matrix (3×3 or 6×6) of the Lie bracket with `S`: `ad(S) * vec(U)` is the vector form of
`matrix(S) * matrix(U) - matrix(U) * matrix(S)`.
"""
function ad(S::Twist2)
  x, y, ω = S.S
  o = zero(ω)
  return SA[o -ω y; ω o -x; o o o]
end
function ad(S::Twist3)
  V, Ω = skew(linear(S)), skew(angular(S))
  return vcat(hcat(Ω, V), hcat(zero(Ω), Ω))
end

"""
    ad(X::SE2)

Logarithm of the adjoint matrix of a pose, `ad(Twist2(X))`, so that `exp(ad(X)) ≈ Ad(X)`.
"""
ad(X::SE2) = ad(Twist2(X))

"""
    line(S::Twist3)

Axis of the screw motion as a `Line3` with direction `ω`. Throws a `DomainError` for a twist
without rotation.
"""
line(S::Twist3) = Line3(S)

"""
    from_rpy(Twist3, r, p, y; unit = :rad, order = :zyx)

Twist of the rotation given by roll, pitch and yaw angles, as for `from_rpy(SE3, ...)`.
"""
from_rpy(::Type{P}, angles...; kwargs...) where {P<:Twist3} =
  P(from_rpy(SE3, angles...; kwargs...))

for (P, G) in ((:Twist2, :SE2), (:Twist3, :SE3))
  @eval begin
    Random.rand(rng::AbstractRNG, ::Type{$P}; kwargs...) =
      rand(rng, $P{Float64}; kwargs...)
    Random.rand(rng::AbstractRNG, ::Type{$P{T}}; kwargs...) where {T<:AbstractFloat} =
      $P{T}(rand(rng, $G{T}; kwargs...))
    Random.rand(::Type{Q}; kwargs...) where {Q<:$P} =
      rand(Random.default_rng(), Q; kwargs...)

    # the element type of arrays such as rand(Twist3, 5)
    Random.rand(rng::AbstractRNG, ::Type{$P}, dims::Dims) = rand(rng, $P{Float64}, dims)
    Random.rand(rng::AbstractRNG, ::Random.SamplerType{$P{T}}) where {T<:AbstractFloat} =
      rand(rng, $P{T})
  end
end

"""
    rand([rng], Twist2; kwargs...)
    rand([rng], Twist3; kwargs...)

Twist of a random pose, with the same keywords as `rand(SE2)` and `rand(SE3)`.
`rand(Twist3, dims...)` makes an array.
""" rand(::AbstractRNG, ::Type{Twist3})
