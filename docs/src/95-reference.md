# [Reference](@id reference)

Names in the first section are exported by `SpatialMath`. The other sections cover one submodule each. Load names from a submodule with, for example, `using SpatialMath.Transforms3D: rotx`.

## Contents

```@contents
Pages = ["95-reference.md"]
Depth = 2:2
```

## Index

```@index
Pages = ["95-reference.md"]
```

## Object types

The types for orientation, pose, quaternions and twists, and the functions on them.

```@autodocs
Modules = [SpatialMath]
```

## `SpatialMath.TransformsND`

Helpers that work in both 2D and 3D.

```@autodocs
Modules = [SpatialMath.TransformsND]
```

## `SpatialMath.Transforms2D`

Functions on SO(2) and SE(2) matrices.

```@autodocs
Modules = [SpatialMath.Transforms2D]
```

## `SpatialMath.Transforms3D`

Functions on SO(3) and SE(3) matrices.

```@autodocs
Modules = [SpatialMath.Transforms3D]
```

## `SpatialMath.Quaternions`

Functions on quaternions stored as 4-vectors, scalar first.

```@autodocs
Modules = [SpatialMath.Quaternions]
```

## `SpatialMath.Vectors`

Functions on vectors and twists.

```@autodocs
Modules = [SpatialMath.Vectors]
```

## `SpatialMath.Angle`

Wrapping, differences and statistics of angles.

```@autodocs
Modules = [SpatialMath.Angle]
```

## `SpatialMath.Geometry2D`

Lines and shapes in the plane.

```@autodocs
Modules = [SpatialMath.Geometry2D]
```

## `SpatialMath.Numeric`

Numerical helpers.

```@autodocs
Modules = [SpatialMath.Numeric]
```
