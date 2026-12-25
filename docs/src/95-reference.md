# [Reference](@id reference)

Names in the first section are exported by `SpatialMath`, or are functions of Julia such as `exp` that have methods for its types. The other sections cover one submodule each. Load names from a submodule with, for example, `using SpatialMath.Transforms3D: rotx`.

## Contents

```@contents
Pages = ["95-reference.md"]
Depth = 2:2
```

## Index

```@index
Pages = ["95-reference.md"]
```

## `SpatialMath`

The types for orientation, pose, quaternions, twists, lines, planes, spatial vectors, dual quaternions and splines, the functions on them, and functions that give the points of shapes for plotting.

```@autodocs
Modules = [SpatialMath]
Filter = in_reference
```

## `SpatialMath.TransformsND`

Helpers that work in both 2D and 3D.

```@autodocs
Modules = [SpatialMath.TransformsND]
Filter = in_reference
```

## `SpatialMath.Transforms2D`

Functions on SO(2) and SE(2) matrices.

```@autodocs
Modules = [SpatialMath.Transforms2D]
Filter = in_reference
```

## `SpatialMath.Transforms3D`

Functions on SO(3) and SE(3) matrices.

```@autodocs
Modules = [SpatialMath.Transforms3D]
Filter = in_reference
```

## `SpatialMath.Quaternions`

Functions on quaternions stored as 4-vectors, scalar first.

```@autodocs
Modules = [SpatialMath.Quaternions]
Filter = in_reference
```

## `SpatialMath.Vectors`

Functions on vectors and twists.

```@autodocs
Modules = [SpatialMath.Vectors]
Filter = in_reference
```

## `SpatialMath.Angle`

Wrapping, differences and statistics of angles.

```@autodocs
Modules = [SpatialMath.Angle]
Filter = in_reference
```

## `SpatialMath.Geometry2D`

Lines and shapes in the plane.

```@autodocs
Modules = [SpatialMath.Geometry2D]
Filter = in_reference
```

## `SpatialMath.Numeric`

Numerical helpers.

```@autodocs
Modules = [SpatialMath.Numeric]
Filter = in_reference
```

## Plot recipes

This package extension loads with [RecipesBase.jl](https://github.com/JuliaPlots/RecipesBase.jl), and so with Plots.jl. It has no functions of its own to call.

```@autodocs
Modules = [Base.get_extension(SpatialMath, :SpatialMathRecipesBaseExt)]
Private = false
```
