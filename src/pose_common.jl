# Operations shared by SO2, SE2, SO3 and SE3.

export conjugation

for P in (:SO2, :SE2, :SO3, :SE3)
  @eval begin
    Base.one(::Type{$P}) = one($P{Float64})
    Base.one(::Type{$P{T}}) where {T<:Real} = $P{T}(one(fieldtype($P{T}, :A)), unchecked)
    Base.one(::$P{T}) where {T} = one($P{T})

    $P{T}(X::$P) where {T<:Real} = $P{T}(X.A, unchecked)
    $P{T}(A::AbstractMatrix{<:Real}; check::Bool = true) where {T<:Real} =
      $P{T}($P(A; check))
    $P(X::$P) = X
    Base.convert(::Type{$P{T}}, X::$P) where {T<:Real} = $P{T}(X)
    Base.promote_rule(::Type{$P{T}}, ::Type{$P{S}}) where {T,S} = $P{promote_type(T, S)}

    Base.:*(X::$P, Y::$P) = $P(X.A * Y.A, unchecked)
    Base.:(==)(X::$P, Y::$P) = X.A == Y.A
    Base.isapprox(X::$P, Y::$P; kwargs...) = isapprox(X.A, Y.A; kwargs...)
    Base.isequal(X::$P, Y::$P) = isequal(X.A, Y.A)
    # Adding zero turns -0.0 into 0.0, so that `==` implies the same hash.
    Base.hash(X::$P, h::UInt) = hash(X.A .+ zero(eltype(X.A)), hash($(QuoteNode(P)), h))
  end
end

Base.inv(X::P) where {P<:Union{SO2,SO3}} = P(transpose(X.A), unchecked)
function Base.inv(X::P) where {P<:Union{SE2,SE3}}
  R, t = tr2rt(X.A)
  return P(rt2tr(R', -(R' * t)), unchecked)
end

"""
    X / Y

Composition of `X` with the inverse of `Y`.
"""
Base.:/(X::AbstractPose{N}, Y::AbstractPose{N}) where {N} = X * inv(Y)

"""
    X \\ Y

Composition of the inverse of `X` with `Y`: the pose of `Y` relative to `X`.
"""
Base.:\(X::AbstractPose{N}, Y::AbstractPose{N}) where {N} = inv(X) * Y

Base.copy(X::AbstractPose) = X # immutable; needed by power_by_squaring

function Base.:^(X::AbstractPose, n::Integer)
  return n < 0 ? Base.power_by_squaring(inv(X), -n) : Base.power_by_squaring(X, n)
end

"""
    X * p

Transform the point `p`, or each column of a matrix of points.
"""
Base.:*(X::Union{SO2,SO3}, p::AbstractVector{<:Real}) = X.A * _points(X, p)
Base.:*(X::Union{SO2,SO3}, p::AbstractMatrix{<:Real}) = X.A * _points(X, p)
Base.:*(X::Union{SE2,SE3}, p::AbstractVector{<:Real}) = _transform(X, _points(X, p))
Base.:*(X::Union{SE2,SE3}, p::AbstractMatrix{<:Real}) = _transform(X, _points(X, p))
Base.:*(X::AbstractPose{N}, p::NTuple{N,Real}) where {N} = X * SVector(promote(p...))

function _transform(X, p)
  R, t = tr2rt(X.A)
  return R * p .+ t
end

_points(::AbstractPose{N}, p::StaticVector{N}) where {N} = p
_points(::AbstractPose{N}, p::AbstractVector) where {N} = TransformsND._svec(Val(N), p)
function _points(::AbstractPose{N}, p::AbstractMatrix) where {N}
  size(p, 1) == N ||
    throw(DimensionMismatch("expected points as columns of a $N×n matrix, got $(size(p))"))
  return p
end

"""
    conjugation(X, A)

Similarity transform `R * A * R'` of the matrix `A` by the rotation `R` of `X`, such as an
inertia tensor or a covariance matrix.
"""
conjugation(X::AbstractPose, A::AbstractMatrix) = rotation(X) * A * rotation(X)'

LinearAlgebra.det(X::AbstractPose) = det(X.A)

function Base.show(io::IO, X::AbstractPose)
  print(io, nameof(typeof(X)), "(")
  show(io, Matrix(X.A))
  return print(io, ")")
end
function Base.show(io::IO, ::MIME"text/plain", X::AbstractPose)
  get(io, :compact, false) && return show(io, X)
  println(io, typeof(X), ":")
  return Base.print_matrix(io, X.A)
end
