# Changelog

All notable changes to this project are listed in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and this project follows [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

This is the first version: a port of the Spatial Math toolboxes for [Python](https://github.com/bdaiinstitute/spatialmath-python) and [MATLAB](https://github.com/petercorke/spatialmath-matlab).

### Added

- Types for orientation and pose, `SO2`, `SE2`, `SO3` and `SE3`, with constructors, conversions, interpolation, Jacobians, random values and means.
- `Quaternion`, `UnitQuaternion`, `DualQuaternion` and `UnitDualQuaternion`.
- `Twist2` and `Twist3`, with the exponential, the logarithm, adjoints and screw axes.
- `Line3` and `Plane3`, and `Line2`, `LineSegment2`, `Polygon2` and `Ellipse` in the submodule `Geometry2D`.
- Spatial vectors and inertias for rigid-body dynamics.
- Splines through poses, `BSplineSE3` and `InterpSplineSE3`, and a function to reduce the number of poses in a trajectory.
- Submodules with functions on plain matrices and vectors, which keep the names of the toolboxes: `TransformsND`, `Transforms2D`, `Transforms3D`, `Quaternions`, `Vectors`, `Angle` and `Numeric`.
- Points of shapes such as `sphere` and `ellipse` for plotting, and recipes for Plots.jl.
- Guides for users of the Python and MATLAB toolboxes, with a list of the results that differ.

### Changed

- **Breaking:** the submodule `Vector` is now called `Vectors`, so `using SpatialMath.Vector` becomes `using SpatialMath.Vectors`. The old name hid Julia's own `Vector` type.

### Fixed

These errors in the original toolboxes aren't in this package:

- A pose moves a `Line3` correctly.
- The logarithm of a rotation is accurate for angles close to 0 and π.
- Negative powers of a quaternion that isn't a unit quaternion are powers of its inverse.
- `ICP2d` converges when the first estimate is close.
- Random `SE2` values keep to the ranges that you give for each coordinate.

[Unreleased]: https://github.com/AbdulrhmnGhanem/SpatialMath.jl/commits/main
