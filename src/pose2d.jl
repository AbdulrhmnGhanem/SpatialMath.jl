# 2D poses: SO2 and SE2. Composition, inverses and points are in pose_common.jl.

using .Transforms2D: rot2

@doc """
    SO2(θ; unit = :rad)
    SO2(X::SE2)

Orientation in 2D from an angle, or the rotational part of a pose. A 2×2 rotation matrix is
accepted too, and validated unless `check = false`.
""" SO2(::Real)
(::Type{P})(θ::Real; unit::Symbol = :rad) where {P<:SO2} = P(rot2(θ; unit), unchecked)
