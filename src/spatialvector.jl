# Spatial vectors and inertias, after R. Featherstone, "A beginner's guide to 6-D vectors".
#
# Layout: the linear part comes FIRST, [v; ω] for motion and [f; τ] for force vectors, like
# the twists of this package. Featherstone's papers put the angular part first.

using .Transforms3D: tr2adjoint

export SpatialVector, SpatialM6, SpatialF6
export SpatialVelocity, SpatialAcceleration, SpatialForce, SpatialMomentum
export linear, angular

"""
Featherstone's spatial 6-vectors, stored linear part first (Featherstone himself puts the
angular part first). The linear part belongs to the origin of the reference frame, not to
the centre of mass. The motion vectors are [`SpatialM6`](@ref), the force vectors are
[`SpatialF6`](@ref).

Build any of the concrete types from six numbers or from its two halves, such as
`SpatialVelocity([1, 2, 3, 4, 5, 6])` or `SpatialForce([1, 2, 3], [4, 5, 6])`. Read it back
with `vec`, [`linear`](@ref) and [`angular`](@ref).
"""
abstract type SpatialVector{T<:Real} end

"Spatial motion vectors: [`SpatialVelocity`](@ref) and [`SpatialAcceleration`](@ref)."
abstract type SpatialM6{T<:Real} <: SpatialVector{T} end

"Spatial force vectors: [`SpatialForce`](@ref) and [`SpatialMomentum`](@ref)."
abstract type SpatialF6{T<:Real} <: SpatialVector{T} end

const _SPATIAL_VECTORS = (
  (:SpatialVelocity, :SpatialM6, "Spatial velocity `[v; ω]` of a rigid body."),
  (
    :SpatialAcceleration,
    :SpatialM6,
    """
    Spatial acceleration `[a; α]` of a rigid body: the time derivative of its spatial
    velocity. For a body-fixed point at the origin `a` is `p̈ - ω × ṗ`, not `p̈`.
    """,
  ),
  (
    :SpatialForce,
    :SpatialF6,
    "Spatial force (wrench) `[f; τ]`, `τ` taken about the origin.",
  ),
  (
    :SpatialMomentum,
    :SpatialF6,
    "Spatial momentum `[p; L]` of a rigid body, `L` taken about the origin.",
  ),
)

for (V, Super, doc) in _SPATIAL_VECTORS
  @eval begin
    @doc $doc struct $V{T<:Real} <: $Super{T}
      S::SVector{6,T}
      $V{T}(S, ::Unchecked) where {T<:Real} = new{T}(S)
    end

    $V(S::StaticVector{6,T}, u::Unchecked) where {T<:Real} = $V{_elt(T)}(S, u)
    $V(S::Union{AbstractVector{<:Real},Tuple}) =
      $V(TransformsND._svec(Val(6), S), unchecked)
    function $V(v, w)
      v3, w3 = TransformsND._svec(Val(3), v), TransformsND._svec(Val(3), w)
      return $V(vcat(v3, w3), unchecked)
    end

    $V{T}(X::$V) where {T<:Real} = $V{T}(X.S, unchecked)
    $V{T}(args...) where {T<:Real} = $V{T}($V(args...))
    $V(X::$V) = X
    Base.convert(::Type{$V{T}}, X::$V) where {T<:Real} = $V{T}(X)
    Base.promote_rule(::Type{$V{T}}, ::Type{$V{S}}) where {T,S} = $V{promote_type(T, S)}
  end
end

Base.eltype(::Type{<:SpatialVector{T}}) where {T} = T
Base.broadcastable(X::SpatialVector) = Ref(X)
Base.copy(X::SpatialVector) = X # immutable
Base.vec(X::SpatialVector) = X.S

"""
    linear(X)

Linear part of a spatial vector: its first three elements.
"""
linear(X::SpatialVector) = X.S[SA[1, 2, 3]]

"""
    angular(X)

Angular part of a spatial vector: its last three elements.
"""
angular(X::SpatialVector) = X.S[SA[4, 5, 6]]

for (V, _, _) in _SPATIAL_VECTORS
  @eval begin
    Base.zero(::Type{$V}) = zero($V{Float64})
    Base.zero(::Type{$V{T}}) where {T<:Real} = $V{T}(zero(SVector{6,T}), unchecked)
    Base.zero(::$V{T}) where {T} = zero($V{T})

    # Only vectors of the same kind add up: a force plus a momentum is a MethodError.
    Base.:+(X::$V, Y::$V) = $V(X.S + Y.S, unchecked)
    Base.:-(X::$V, Y::$V) = $V(X.S - Y.S, unchecked)
    Base.:-(X::$V) = $V(-X.S, unchecked)
    Base.:*(c::Real, X::$V) = $V(c * X.S, unchecked)
    Base.:*(X::$V, c::Real) = $V(X.S * c, unchecked)
    Base.:/(X::$V, c::Real) = $V(X.S / c, unchecked)

    Base.:(==)(X::$V, Y::$V) = X.S == Y.S
    Base.isequal(X::$V, Y::$V) = isequal(X.S, Y.S)
    Base.isapprox(X::$V, Y::$V; kwargs...) = isapprox(X.S, Y.S; kwargs...)
    Base.hash(X::$V, h::UInt) = hash(X.S, hash($(QuoteNode(V)), h))
  end
end

function Base.show(io::IO, X::SpatialVector)
  print(io, nameof(typeof(X)), "(")
  show(io, collect(X.S))
  return print(io, ")")
end
function Base.show(io::IO, ::MIME"text/plain", X::SpatialVector)
  get(io, :compact, false) && return show(io, X)
  println(io, typeof(X), ":")
  println(io, " linear:  ", join(linear(X), "  "))
  return print(io, " angular: ", join(angular(X), "  "))
end

"""
    cross(V::SpatialVelocity, X)
    V × X

Spatial cross product: the rate of change of `X` due to moving with velocity `V`. The
result is a [`SpatialAcceleration`](@ref) for a motion vector `X` (`crm` in Featherstone's
notation) and a [`SpatialForce`](@ref) for a force or momentum (`crf`).
"""
function LinearAlgebra.cross(V::SpatialVelocity, X::SpatialM6)
  v, w = linear(V), angular(V)
  return SpatialAcceleration(
    vcat(cross(w, linear(X)) + cross(v, angular(X)), cross(w, angular(X))),
    unchecked,
  )
end
function LinearAlgebra.cross(V::SpatialVelocity, X::SpatialF6)
  v, w = linear(V), angular(V)
  return SpatialForce(
    vcat(cross(w, linear(X)), cross(w, angular(X)) + cross(v, linear(X))),
    unchecked,
  )
end

"""
    dot(F::SpatialF6, V::SpatialM6)

Scalar product of a force and a motion vector, in either order. It does not depend on the
reference frame. Force and velocity give the power, momentum and velocity give twice the
kinetic energy. There is no scalar product of two motion or two force vectors.
"""
LinearAlgebra.dot(F::SpatialF6, V::SpatialM6) = dot(F.S, V.S)
LinearAlgebra.dot(V::SpatialM6, F::SpatialF6) = dot(F, V)

# Motion vectors transform with the adjoint Ad(T), force vectors with its inverse transpose.
function _transform_motion(T::SE3, S::StaticVector{6})
  R, t = tr2rt(T.A)
  w = R * S[SA[4, 5, 6]]
  return vcat(R * S[SA[1, 2, 3]] + cross(t, w), w)
end
function _transform_force(T::SE3, S::StaticVector{6})
  R, t = tr2rt(T.A)
  f = R * S[SA[1, 2, 3]]
  return vcat(f, R * S[SA[4, 5, 6]] + cross(t, f))
end

"""
    T::SE3 * X::SpatialVector
    S::Twist3 * X::SpatialVector

Express in frame A the spatial vector `X` given in frame B, where `T` is the pose of B
relative to A. Motion vectors transform with the adjoint of `T`, force vectors with the
inverse transpose of the adjoint. A twist stands for the pose `exp(S)`.
"""
Base.:*(T::SE3, X::SpatialVector)

for (V, Super, _) in _SPATIAL_VECTORS
  f = Super === :SpatialM6 ? :_transform_motion : :_transform_force
  @eval Base.:*(T::SE3, X::$V) = $V($f(T, X.S), unchecked)
end
Base.:*(S::Twist3, X::SpatialVector) = exp(S) * X

export SpatialInertia

"""
    SpatialInertia(m, r)
    SpatialInertia(m, r, J)
    SpatialInertia(A; check = true)

Spatial inertia of a rigid body of mass `m` with centre of mass `r`, whose 3×3 inertia
tensor about the centre of mass is `J` (default zero: a point mass). `r` and `J` are
expressed in the reference frame. It can also be given as the symmetric 6×6 matrix `A`, in
the linear-first layout of [`SpatialVector`](@ref). `zero(SpatialInertia)` is the inertia of
nothing. `matrix` returns the 6×6 matrix.
"""
struct SpatialInertia{T<:Real}
  A::SMatrix{6,6,T,36}
  SpatialInertia{T}(A, ::Unchecked) where {T<:Real} = new{T}(A)
end

SpatialInertia(A::StaticMatrix{6,6,T}, u::Unchecked) where {T<:Real} =
  SpatialInertia{_elt(T)}(A, u)
function SpatialInertia(A::AbstractMatrix{<:Real}; check::Bool = true)
  A6 = TransformsND._smat(Val(6), A)
  check && _checksymmetric(A6)
  return SpatialInertia(A6, unchecked)
end
function SpatialInertia(m::Real, r)
  c = TransformsND._svec(Val(3), r)
  return _inertia(m, c, zero(SMatrix{3,3,eltype(c)}))
end
function SpatialInertia(m::Real, r, J::AbstractMatrix{<:Real}; check::Bool = true)
  J3 = TransformsND._smat(Val(3), J)
  check && _checksymmetric(J3)
  return _inertia(m, TransformsND._svec(Val(3), r), J3)
end

function _inertia(m, c, J)
  C = skew(c)
  E = one(SMatrix{3,3,typeof(m)})
  return SpatialInertia(vcat(hcat(m * E, m * C'), hcat(m * C, J + m * C * C')), unchecked)
end

function _checksymmetric(A)
  _checkable(eltype(A)) || return nothing
  isapprox(A, A'; rtol = _validtol(A) * TransformsND._eps(A)) ||
    throw(DomainError(A, "an inertia matrix must be symmetric"))
  return nothing
end

SpatialInertia{T}(X::SpatialInertia) where {T<:Real} = SpatialInertia{T}(X.A, unchecked)
SpatialInertia{T}(args...; kwargs...) where {T<:Real} =
  SpatialInertia{T}(SpatialInertia(args...; kwargs...))
SpatialInertia(X::SpatialInertia) = X
Base.convert(::Type{SpatialInertia{T}}, X::SpatialInertia) where {T<:Real} =
  SpatialInertia{T}(X)
Base.promote_rule(::Type{SpatialInertia{T}}, ::Type{SpatialInertia{S}}) where {T,S} =
  SpatialInertia{promote_type(T, S)}

Base.eltype(::Type{SpatialInertia{T}}) where {T} = T
Base.broadcastable(X::SpatialInertia) = Ref(X)
Base.copy(X::SpatialInertia) = X # immutable
matrix(X::SpatialInertia) = X.A

Base.zero(::Type{SpatialInertia}) = zero(SpatialInertia{Float64})
Base.zero(::Type{SpatialInertia{T}}) where {T<:Real} =
  SpatialInertia{T}(zero(SMatrix{6,6,T}), unchecked)
Base.zero(::SpatialInertia{T}) where {T} = zero(SpatialInertia{T})

Base.:(==)(X::SpatialInertia, Y::SpatialInertia) = X.A == Y.A
Base.isequal(X::SpatialInertia, Y::SpatialInertia) = isequal(X.A, Y.A)
Base.isapprox(X::SpatialInertia, Y::SpatialInertia; kwargs...) =
  isapprox(X.A, Y.A; kwargs...)
Base.hash(X::SpatialInertia, h::UInt) = hash(X.A, hash(:SpatialInertia, h))

function Base.show(io::IO, X::SpatialInertia)
  print(io, "SpatialInertia(")
  show(io, Matrix(X.A))
  return print(io, ")")
end
function Base.show(io::IO, ::MIME"text/plain", X::SpatialInertia)
  get(io, :compact, false) && return show(io, X)
  println(io, typeof(X), ":")
  return Base.print_matrix(io, X.A)
end

"""
    J::SpatialInertia * V::SpatialVelocity
    J::SpatialInertia * A::SpatialAcceleration

Momentum of a body moving with velocity `V`, or the force for the acceleration `A` of a
body at rest. For a moving body the force is `J * A + V × (J * V)`.
"""
Base.:*(J::SpatialInertia, V::SpatialVelocity) = SpatialMomentum(J.A * V.S, unchecked)
Base.:*(J::SpatialInertia, A::SpatialAcceleration) = SpatialForce(J.A * A.S, unchecked)

"""
    J1::SpatialInertia + J2::SpatialInertia

Inertia of two bodies joined together, both expressed in the same frame.
"""
Base.:+(X::SpatialInertia, Y::SpatialInertia) = SpatialInertia(X.A + Y.A, unchecked)

"""
    T::SE3 * J::SpatialInertia
    S::Twist3 * J::SpatialInertia

Express in frame A the inertia `J` given in frame B, where `T` is the pose of B relative to
A. With `X` the adjoint of `T` this is `X⁻ᵀ * J * X⁻¹`.
"""
function Base.:*(T::SE3, J::SpatialInertia)
  X = tr2adjoint(inv(T).A)
  return SpatialInertia(X' * J.A * X, unchecked)
end
Base.:*(S::Twist3, J::SpatialInertia) = exp(S) * J
