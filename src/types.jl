# Core value types and the generic functions that every other file extends.
#
# Each object holds exactly ONE value. Where spatialmath-python stores a list inside the
# object, use an ordinary `Vector{SE3{Float64}}` and broadcasting.

export AbstractPose, SO2, SE2, SO3, SE3
export AbstractQuaternion, Quaternion, UnitQuaternion
export AbstractTwist, Twist2, Twist3
export matrix, rotation, translation, vec3
export Rx, Ry, Rz, Tx, Ty, Tz, Rot, Trans
export from_rpy,
  from_euler, from_angvec, from_eulervec, from_oa, from_two_vectors, from_delta
export rpy, euler, angvec, eulervec, delta, interp, Ad, ad, jacob, angdist, isvalid_pose

"Tag selecting an inner constructor that skips validation. Internal use only."
struct Unchecked end
const unchecked = Unchecked()

"Tolerance, in units of eps, used when constructors validate their input."
_validtol(A) = max(1e-8, sqrt(TransformsND._eps(A))) / TransformsND._eps(A)

_elt(::Type{T}) where {T<:Real} = T <: Integer ? float(T) : T
# Symbolic and dual numbers cannot be validated by comparison, so only check plain numbers.
_checkable(::Type{T}) where {T} = T <: Union{AbstractFloat,Integer,Rational}

"Rigid-body orientation or pose in `N` dimensions."
abstract type AbstractPose{N,T<:Real} end
"Quaternion of any kind: [`Quaternion`](@ref) or [`UnitQuaternion`](@ref)."
abstract type AbstractQuaternion{T<:Real} end
"Twist in `N` dimensions, stored translation first: `[v; ω]`."
abstract type AbstractTwist{N,T<:Real} end

"Orientation in 2D, wrapping a 2×2 rotation matrix."
struct SO2{T<:Real} <: AbstractPose{2,T}
  A::SMatrix{2,2,T,4}
  SO2{T}(A, ::Unchecked) where {T<:Real} = new{T}(A)
end

"Pose in 2D, wrapping a 3×3 homogeneous transform."
struct SE2{T<:Real} <: AbstractPose{2,T}
  A::SMatrix{3,3,T,9}
  SE2{T}(A, ::Unchecked) where {T<:Real} = new{T}(A)
end

"Orientation in 3D, wrapping a 3×3 rotation matrix."
struct SO3{T<:Real} <: AbstractPose{3,T}
  A::SMatrix{3,3,T,9}
  SO3{T}(A, ::Unchecked) where {T<:Real} = new{T}(A)
end

"Pose in 3D, wrapping a 4×4 homogeneous transform."
struct SE3{T<:Real} <: AbstractPose{3,T}
  A::SMatrix{4,4,T,16}
  SE3{T}(A, ::Unchecked) where {T<:Real} = new{T}(A)
end

"Quaternion with scalar part `s` and vector part `v`."
struct Quaternion{T<:Real} <: AbstractQuaternion{T}
  s::T
  v::SVector{3,T}
  Quaternion{T}(s, v, ::Unchecked) where {T<:Real} = new{T}(s, v)
end

"Unit quaternion representing an orientation in 3D."
struct UnitQuaternion{T<:Real} <: AbstractQuaternion{T}
  s::T
  v::SVector{3,T}
  UnitQuaternion{T}(s, v, ::Unchecked) where {T<:Real} = new{T}(s, v)
end

"Twist in 2D: `[vx, vy, ω]`."
struct Twist2{T<:Real} <: AbstractTwist{2,T}
  S::SVector{3,T}
  Twist2{T}(S, ::Unchecked) where {T<:Real} = new{T}(S)
end

"Twist in 3D: `[vx, vy, vz, ωx, ωy, ωz]`."
struct Twist3{T<:Real} <: AbstractTwist{3,T}
  S::SVector{6,T}
  Twist3{T}(S, ::Unchecked) where {T<:Real} = new{T}(S)
end

for (P, n) in ((:SO2, 2), (:SE2, 3), (:SO3, 3), (:SE3, 4))
  @eval begin
    $P(A::StaticMatrix{$n,$n,T}, u::Unchecked) where {T<:Real} = $P{_elt(T)}(A, u)
    function $P(A::AbstractMatrix{T}; check::Bool = true) where {T<:Real}
      size(A) == ($n, $n) || throw(
        DimensionMismatch(string($P, " needs a ", $n, "×", $n, " matrix, got ", size(A))),
      )
      check &&
        _checkable(T) &&
        !isvalid_pose($P, A) &&
        throw(DomainError(A, string("not a valid ", $P, " matrix")))
      return $P{_elt(T)}(SMatrix{$n,$n}(A), unchecked)
    end
  end
end

"""
    isvalid_pose(P, A)

Test whether the matrix `A` belongs to the group `P` (`SO2`, `SE2`, `SO3` or `SE3`).
"""
function isvalid_pose(::Type{P}, A::AbstractMatrix) where {P<:Union{SO2,SO3}}
  n = P <: SO2 ? 2 : 3
  return size(A) == (n, n) && isR(A; tol = _validtol(A))
end
function isvalid_pose(::Type{P}, A::AbstractMatrix) where {P<:Union{SE2,SE3}}
  n = P <: SE2 ? 3 : 4
  return size(A) == (n, n) &&
         isR(t2r(A); tol = _validtol(A)) &&
         all(j -> iszero(A[n, j]), 1:(n-1)) &&
         isone(A[n, n])
end

"""
    matrix(X)

Underlying static matrix of a pose, or the matrix form of any other object.
"""
matrix(X::AbstractPose) = X.A

"""
    rotation(X)

Rotation matrix (2×2 or 3×3) of a pose or unit quaternion.
"""
rotation(X::Union{SO2,SO3}) = X.A
rotation(X::Union{SE2,SE3}) = t2r(X.A)

"""
    translation(X)

Translation vector of a pose.
"""
translation(X::Union{SE2,SE3}) = last(tr2rt(X.A))

"""
    vec3(q)

Vector part of a quaternion.
"""
vec3(q::AbstractQuaternion) = q.v

Base.eltype(::Type{<:AbstractPose{N,T}}) where {N,T} = T
Base.eltype(::Type{<:AbstractQuaternion{T}}) where {T} = T
Base.eltype(::Type{<:AbstractTwist{N,T}}) where {N,T} = T
Base.broadcastable(X::Union{AbstractPose,AbstractQuaternion,AbstractTwist}) = Ref(X)

# Generic functions. The first argument of a constructor-like function is the target type:
# `Rx(SE3, 0.3)`, `from_rpy(SO3, 0.1, 0.2, 0.3; unit = :rad, order = :zyx)`.
for f in (
  :Rx,
  :Ry,
  :Rz,
  :Tx,
  :Ty,
  :Tz,
  :Rot,
  :Trans,
  :from_rpy,
  :from_euler,
  :from_angvec,
  :from_eulervec,
  :from_oa,
  :from_two_vectors,
  :from_delta,
  :rpy,
  :euler,
  :angvec,
  :eulervec,
  :delta,
  :interp,
  :Ad,
  :ad,
  :jacob,
  :angdist,
)
  @eval function $f end
end
