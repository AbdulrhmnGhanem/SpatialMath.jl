# SpatialMath

[![Stable Documentation](https://img.shields.io/badge/docs-stable-blue.svg)](https://AbdulrhmnGhanem.github.io/SpatialMath.jl/stable)
[![In development documentation](https://img.shields.io/badge/docs-dev-blue.svg)](https://AbdulrhmnGhanem.github.io/SpatialMath.jl/dev)
[![Build Status](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/workflows/Test/badge.svg)](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions)
[![Test workflow status](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions/workflows/Test.yml/badge.svg?branch=main)](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions/workflows/Test.yml?query=branch%3Amain)
[![Lint workflow Status](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions/workflows/Lint.yml/badge.svg?branch=main)](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions/workflows/Lint.yml?query=branch%3Amain)
[![Docs workflow Status](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions/workflows/Docs.yml/badge.svg?branch=main)](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/actions/workflows/Docs.yml?query=branch%3Amain)
[![Coverage](https://codecov.io/gh/AbdulrhmnGhanem/SpatialMath.jl/branch/main/graph/badge.svg)](https://codecov.io/gh/AbdulrhmnGhanem/SpatialMath.jl)
[![DOI](https://zenodo.org/badge/DOI/FIXME)](https://doi.org/FIXME)
[![All Contributors](https://img.shields.io/github/all-contributors/AbdulrhmnGhanem/SpatialMath.jl?labelColor=5e1ec7&color=c0ffee&style=flat-square)](#contributors)
[![BestieTemplate](https://img.shields.io/endpoint?url=https://raw.githubusercontent.com/JuliaBesties/BestieTemplate.jl/main/docs/src/assets/badge.json)](https://github.com/JuliaBesties/BestieTemplate.jl)

SpatialMath.jl represents position, orientation and pose in two and three dimensions, and the maths that goes with them: rotation matrices, homogeneous transforms, quaternions, twists, and the conversions between them.
It is a Julia port of Peter Corke's Spatial Math toolboxes for [Python](https://github.com/bdaiinstitute/spatialmath-python) and [MATLAB](https://github.com/petercorke/spatialmath-matlab), aimed at robotics, computer vision and anything else that has to keep track of coordinate frames.

```julia
using SpatialMath

# Move by (1, 2, 3), then rotate by 30° about the new x-axis
T = Trans(SE3, 1, 2, 3) * Rx(SE3, 30; unit = :deg)

rotation(T)                # 3×3 rotation matrix
translation(T)             # [1, 2, 3]
rpy(T; unit = :deg)        # roll, pitch and yaw
T * [0, 0, 1]              # transform a point
inv(T) * T ≈ one(SE3)      # true

# Many poses are an ordinary vector, handled with broadcasting
Ts = Rz.(SE3, range(0, π, 5))
Ts .* Ref([1, 0, 0])
```

## Installation

SpatialMath.jl needs Julia 1.10 or later. It isn't in the General registry yet, so install it from its URL:

```julia
using Pkg
Pkg.add(url = "https://github.com/AbdulrhmnGhanem/SpatialMath.jl")
```

## Features

- **Value types** for orientation and pose: `SO2`, `SE2`, `SO3`, `SE3`, `Quaternion`, `UnitQuaternion`, `Twist2` and `Twist3`.
- **Constructors and conversions** for roll-pitch-yaw angles, Euler angles, angle and axis, Euler vectors, orientation and approach vectors, and differential motion.
- **Lie group tools**: exponential and logarithm, adjoints, Jacobians and interpolation.
- **Geometry**: lines, polygons and ellipses in 2D, lines and planes in 3D.
- **More types**: spatial vectors for rigid-body dynamics, dual quaternions, and splines through poses.
- **Plot recipes** for Plots.jl, and the points of common shapes for any plotting package.
- **A functional layer** for plain matrices and vectors, with the names you know from the toolboxes (`rotx`, `rpy2tr`, `trexp`, `trlog`, ...), in submodules such as `SpatialMath.Transforms3D`.
- **Fast and generic**: values are stored in [static arrays](https://github.com/JuliaArrays/StaticArrays.jl) and the element type is a parameter, so `BigFloat` and automatic differentiation with dual numbers fit in.

## Coming from Python

Here `X` and `Y` are poses, `q` is a unit quaternion and `S` is a twist.

| Task | Python | Julia |
| --- | --- | --- |
| Identity | `SE3()` | `one(SE3)` |
| Rotation about an axis | `SE3.Rx(30, unit="deg")` | `Rx(SE3, 30; unit = :deg)` |
| Translation | `SE3.Trans(x, y, z)` | `Trans(SE3, x, y, z)` |
| From roll, pitch, yaw | `SO3.RPY(r, p, y, order="xyz")` | `from_rpy(SO3, r, p, y; order = :xyz)` |
| From Euler angles | `SO3.Eul(a, b, c)` | `from_euler(SO3, a, b, c)` |
| From angle and axis | `SO3.AngVec(θ, v)` | `from_angvec(SO3, θ, v)` |
| To roll, pitch, yaw | `X.rpy()` | `rpy(X)` |
| Matrix, rotation, translation | `X.A`, `X.R`, `X.t` | `matrix(X)`, `rotation(X)`, `translation(X)` |
| Compose, invert | `X * Y`, `X.inv()` | `X * Y`, `inv(X)` |
| Transform a point | `X * p` | `X * p` |
| Interpolate | `X.interp(Y, 0.5)` | `interp(X, Y, 0.5)` |
| Exponential of a twist | `S.exp()` | `exp(S)` |
| Adjoint | `X.Ad()` | `Ad(X)` |
| Several poses | `SE3.Rx([0.1, 0.2])` | `Rx.(SE3, [0.1, 0.2])` |
| Plain matrices | `from spatialmath.base import rpy2tr` | `using SpatialMath.Transforms3D: rpy2tr` |

`==` is exact in Julia, so compare poses with `≈`. The guide for Python users lists the [other results that differ](docs/src/30-migrating-from-python.md#results-that-differ).

The documentation has longer guides for [Python](docs/src/30-migrating-from-python.md) and [MATLAB](docs/src/40-migrating-from-matlab.md) users, and a page on the [conventions](docs/src/20-conventions.md) for units, angle orders and twists.

## Credits and licence

The algorithms, the function names and much of the test data come from [spatialmath-python](https://github.com/bdaiinstitute/spatialmath-python) and [spatialmath-matlab](https://github.com/petercorke/spatialmath-matlab) by Peter Corke and contributors.
They accompany the book *Robotics, Vision & Control*, which explains the maths behind this package.

Both toolboxes are MIT licensed, and so is SpatialMath.jl. See [LICENSE](LICENSE), and [NOTICE](NOTICE) for the upstream copyright notices.

## How to Cite

If you use SpatialMath.jl in your work, please cite using the reference given in [CITATION.cff](https://github.com/AbdulrhmnGhanem/SpatialMath.jl/blob/main/CITATION.cff).

## Contributing

If you want to make contributions of any kind, please first take a look at our [contributing guide directly on GitHub](docs/src/90-contributing.md) or the [contributing page on the website](https://AbdulrhmnGhanem.github.io/SpatialMath.jl/dev/90-contributing/)

---

### Contributors

<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->
