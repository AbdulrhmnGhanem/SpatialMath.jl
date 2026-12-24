```@meta
CurrentModule = SpatialMath
```

# SpatialMath

[SpatialMath.jl](https://github.com/AbdulrhmnGhanem/SpatialMath.jl) represents position, orientation and pose in two and three dimensions: rotation matrices, homogeneous transforms, quaternions, twists, and the conversions between them.

It is a Julia port of Peter Corke's Spatial Math toolboxes for [Python](https://github.com/bdaiinstitute/spatialmath-python) and [MATLAB](https://github.com/petercorke/spatialmath-matlab).

```julia
using SpatialMath

T = Trans(SE3, 1, 2, 3) * Rx(SE3, 30; unit = :deg)
T * [0, 0, 1]                             # transform a point
rpy(T; unit = :deg)                       # roll, pitch and yaw
```

- [Getting started](@ref getting_started): installation and a short tour.
- [Conventions](@ref conventions): units, angle orders, twists and sequences.
- [Migrating from Python](@ref migrating_python) and [Migrating from MATLAB](@ref migrating_matlab): tables of equivalent calls.
- [Reference](@ref reference): every type and function.

## Credits

The algorithms and function names come from the toolboxes by Peter Corke and contributors. Both are MIT licensed, and so is this package. The upstream copyright notices are in the `NOTICE` file.

## Contributors

```@raw html
<!-- ALL-CONTRIBUTORS-LIST:START - Do not remove or modify this section -->
<!-- prettier-ignore-start -->
<!-- markdownlint-disable -->

<!-- markdownlint-restore -->
<!-- prettier-ignore-end -->

<!-- ALL-CONTRIBUTORS-LIST:END -->
```
