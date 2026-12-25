# These tests need functions from transforms3d_lie.jl: trlog, exp2r and tr2angvec.
using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using LinearAlgebra
using StaticArrays

include("allocations.jl")

@testset "exponential coordinates" begin
  R = rpy2r(0.2, 0.3, 0.4)
  T = rt2tr(R, [1, 2, 3])
  x = [0.2, 0.3, 0.4]
  for representation in ("exp", :exp)
    @test r2x(R; representation) ≈ trlog(R; twist = true)
    @test x2r(x; representation) ≈ exp2r(x)
    @test x2r(r2x(R; representation); representation) ≈ R
    @test tr2x(T; representation) ≈ [1:3; trlog(R; twist = true)]
    @test x2tr([1:3; x]; representation) ≈ rt2tr(exp2r(x), [1, 2, 3])
    @test x2tr(tr2x(T; representation); representation) ≈ T
  end
  # one axis at a time, independent of the other file's conventions
  @test r2x(rotx(0.3); representation = :exp) ≈ [0.3, 0, 0]
  @test x2r([0, 0.3, 0]; representation = :exp) ≈ roty(0.3)
  @test r2x(rotx(0); representation = :exp) == [0, 0, 0]
end

@testset "tr2str with angle and axis" begin
  # expected strings are from spatialmath-python
  R = rotx(0.3) * roty(0.4)
  T = transl(1, 2, 3) * r2t(R)
  @test tr2str(R; orient = "angvec") == " angvec = (28.6° | 0.593, 0.796, 0.12)"
  @test tr2str(T; orient = :angvec) == "t = 1, 2, 3; angvec = (28.6° | 0.593, 0.796, 0.12)"
  @test tr2str(T; orient = :angvec, unit = :rad) ==
        "t = 1, 2, 3; angvec = (0.499 | 0.593, 0.796, 0.12)"
  @test tr2str(transl(0, 0, 0); orient = :angvec) == "t = 0, 0, 0; R = nil"
end

@testset "type stability of representations" begin
  T = rt2tr(rpy2r(0.1, 0.2, 0.3), SA[1.0, 2.0, 3.0])
  camera(T) = x2tr(tr2x(T; representation = :camera); representation = :camera)
  expo(T) = x2tr(tr2x(T; representation = :exp); representation = :exp)
  for f in (camera, expo)
    @inferred f(T)
    @test allocs(f, T) == 0
  end
end
