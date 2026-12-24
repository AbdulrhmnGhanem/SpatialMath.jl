module SpatialMath

using LinearAlgebra: LinearAlgebra, I, cross, det, dot, norm, normalize, tr
using Random: Random, AbstractRNG
using StaticArrays: SA, SMatrix, SVector, StaticMatrix, StaticVector

# Functional layer: plain matrices and vectors, one submodule per file.
include("transformsnd.jl")
include("angle.jl")
include("vectors.jl")
include("numeric.jl")
include("transforms2d.jl")
include("quaternions.jl")
include("transforms3d.jl")
include("geometry2d.jl")

using .TransformsND

# Object layer: value types, exported from SpatialMath itself.
include("types.jl")
include("pose_common.jl")
include("geometry_poses.jl")
include("pose2d.jl")
include("pose3d.jl")
include("quaternion.jl")
include("twist.jl")
include("geometry3d.jl")
include("spatialvector.jl")
include("dualquaternion.jl")
include("spline.jl")
include("plotting.jl")

end
