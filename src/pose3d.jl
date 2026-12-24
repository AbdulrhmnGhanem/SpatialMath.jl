# 3D orientation and pose, `SO3` and `SE3`: part of module SpatialMath.
#
# In this module the name `Vector` refers to the submodule, so arrays use `Base.Vector`.

using .Transforms3D: rotx, roty, rotz, transl

# Build an object of type P, which may or may not specify the element type, from a valid
# rotation matrix. For SE3 the translation is zero.
_fromrot(::Type{P}, R) where {P<:SO3} = P(SO3(R, unchecked))
_fromrot(::Type{P}, R) where {P<:SE3} = P(SE3(r2t(R), unchecked))
_fromhom(::Type{P}, A) where {P<:SE3} = P(SE3(A, unchecked))

"""
    SE3(x, y, z)
    SE3(t)

Pose with zero rotation and the given translation. Same as [`Trans`](@ref).
"""
SE3(x::Real, y::Real, z::Real) = Trans(SE3, x, y, z)
SE3(t::Union{AbstractVector{<:Real},NTuple{3,Real}}) = Trans(SE3, t)

"""
    SE3(R, t; check = true)
    SE3(R::SO3; t = (0, 0, 0))

Pose with the rotation `R`, an `SO3` or a 3×3 rotation matrix, and the translation `t`.
"""
SE3(R::AbstractMatrix{<:Real}, t; check::Bool = true) = SE3(SO3(R; check), t)
SE3(R::SO3, t) = SE3(rt2tr(R.A, t), unchecked)
SE3(R::SO3; t = SA[0, 0, 0]) = SE3(R, t)

"""
    SO3(X::SE3)

Orientation of the pose `X`.
"""
SO3(X::SE3) = SO3(rotation(X), unchecked)

"""
    Tx(SE3, x)

Pose that is a translation by `x` along the x-axis.
"""
Tx(::Type{P}, x::Real) where {P<:SE3} = _fromhom(P, transl(x, 0, 0))

"""
    Ty(SE3, y)

Pose that is a translation by `y` along the y-axis.
"""
Ty(::Type{P}, y::Real) where {P<:SE3} = _fromhom(P, transl(0, y, 0))

"""
    Tz(SE3, z)

Pose that is a translation by `z` along the z-axis.
"""
Tz(::Type{P}, z::Real) where {P<:SE3} = _fromhom(P, transl(0, 0, z))

"""
    Trans(SE3, x, y, z)
    Trans(SE3, t)

Pose that is a pure translation.
"""
Trans(::Type{P}, x::Real, y::Real, z::Real) where {P<:SE3} = _fromhom(P, transl(x, y, z))
Trans(::Type{P}, t) where {P<:SE3} = _fromhom(P, transl(TransformsND._svec(Val(3), t)))

for (f, rot, axis) in ((:Rx, :rotx, "x"), (:Ry, :roty, "y"), (:Rz, :rotz, "z"))
  @eval begin
    @doc """
        $($f)(SO3, θ; unit = :rad)
        $($f)(SE3, θ; unit = :rad, t = (0, 0, 0))

    Rotation by `θ` about the $($axis)-axis. For a pose, `t` is the translation.
    """ $f(::Type{P}, θ::Real; unit::Symbol = :rad) where {P<:SO3} =
      _fromrot(P, $rot(θ; unit))
    $f(::Type{P}, θ::Real; unit::Symbol = :rad, t = SA[0, 0, 0]) where {P<:SE3} =
      _fromhom(P, rt2tr($rot(θ; unit), t))
  end
end
