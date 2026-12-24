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
    $V(X::$V) = X
    Base.convert(::Type{$V{T}}, X::$V) where {T<:Real} = $V{T}(X)
    Base.promote_rule(::Type{$V{T}}, ::Type{$V{S}}) where {T,S} = $V{promote_type(T, S)}
  end
end

Base.eltype(::Type{<:SpatialVector{T}}) where {T} = T
Base.broadcastable(X::SpatialVector) = Ref(X)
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
