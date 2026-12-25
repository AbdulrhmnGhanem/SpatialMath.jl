using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using LinearAlgebra
using StaticArrays

include("allocations.jl")

@testset "elementary rotations" begin
  cases = (
    (rotx, [1 0 0; 0 0 -1; 0 1 0], [1 0 0; 0 -1 0; 0 0 -1]),
    (roty, [0 0 1; 0 1 0; -1 0 0], [-1 0 0; 0 1 0; 0 0 -1]),
    (rotz, [0 -1 0; 1 0 0; 0 0 1], [-1 0 0; 0 -1 0; 0 0 1]),
  )
  for (rot, R90, R180) in cases
    @test rot(0) == rot(0; unit = :deg) == I
    @test rot(π / 2) ≈ R90
    @test rot(π) ≈ R180
    @test rot(90; unit = :deg) == R90
    @test rot(180; unit = :deg) == R180
    @test rot(30; unit = :deg) ≈ rot(π / 6)
    @test det(rot(0.3)) ≈ 1
    @test rot(0.3) isa SMatrix{3,3,Float64}
    @test eltype(rot(0.3f0)) == Float32
    @test isR(rot(big"0.3"))
    @test_throws ArgumentError rot(1; unit = :grad)
  end
end

@testset "elementary transforms" begin
  for (trot, rot) in ((trotx, rotx), (troty, roty), (trotz, rotz))
    @test trot(0.3) == r2t(rot(0.3))
    for t in ([3, 4, 5], (3, 4, 5), SA[3.0, 4.0, 5.0])
      @test trot(π / 2; t) == rt2tr(rot(π / 2), [3, 4, 5])
    end
    @test_throws DimensionMismatch trot(0.3; t = [1, 2])
  end
  @test trotx(90; unit = :deg, t = (3, 4, 5)) == [1 0 0 3; 0 0 -1 4; 0 1 0 5; 0 0 0 1]
end

@testset "transl" begin
  T = [1 0 0 1; 0 1 0 2; 0 0 1 3; 0 0 0 1]
  @test transl(1, 2, 3) == transl([1, 2, 3]) == transl((1, 2, 3)) == T
  @test transl(1, 2, 3) isa SMatrix{4,4,Float64}
  @test transl(1, 2.5f0, 3) isa SMatrix{4,4,Float32}
  @test transl(T) == [1, 2, 3]
  @test transl(trotx(0.3; t = [1, 2, 3])) == [1, 2, 3]
  @test_throws DimensionMismatch transl([1, 2])
  @test_throws DimensionMismatch transl(ones(3, 3))
end

@testset "trscale" begin
  @test trscale(1) == I
  @test trscale(2) == diagm([2, 2, 2, 1])
  @test trscale([1, 2, 3]) == trscale((1, 2, 3)) == trscale(1, 2, 3) == diagm([1, 2, 3, 1])
  @test trscale(1, 2, 3) isa SMatrix{4,4,Float64}
  @test !ishom(trscale(2); check = true)
  @test_throws DimensionMismatch trscale([1, 2])
end

@testset "trchain" begin
  @test trchain() == I
  @test trchain(:Tx => 0, :Ty => 0, :Tz => 0, :Rx => 0, :Ry => 0, :Rz => 0) == I
  @test trchain(:Tx => 1, :Ty => 2, :Tz => 3) == transl(1, 2, 3)
  @test trchain(:Rx => 0.3, :Ry => 0.4, :Rz => 0.5) ≈ trotx(0.3) * troty(0.4) * trotz(0.5)
  T =
    trotx(0.3) *
    transl(1, 0, 0) *
    troty(0.4) *
    transl(0, 2, 0) *
    trotz(0.5) *
    transl(0, 0, 3)
  steps = (:Rx => 0.3, :Tx => 1, :Ry => 0.4, :Ty => 2, :Rz => 0.5, :Tz => 3)
  @test trchain(steps...) ≈ T
  @test trchain(:Tx => 1, :Rx => 90, :Ry => 45, :Tz => 2; unit = :deg) ≈
        transl(1, 0, 0) * trotx(π / 2) * troty(π / 4) * transl(0, 0, 2)
  @test_throws ArgumentError trchain(:Rw => 1)
  @test_throws ArgumentError trchain(:Rx => 1; unit = :grad)
end

@testset "ishom and isrot" begin
  # (matrix, isrot, ishom); none of them is a valid SO(3) or SE(3) matrix
  cases = (
    ([1 0; 0 1], false, false),
    ([1 1; 0 1], false, false),
    ([1 0 3; 0 1 4; 0 0 1], true, false),
    ([1 1 3; 0 1 4; 0 0 1], true, false),
    ([1 1 3; 0 1 4; 9 0 1], true, false),
    ([-1 0 0; 0 1 0; 0 0 1], true, false),
    (ones(4, 4), false, true),
    ([1 0 0 1; 0 1 0 2; 0 0 1 3; 0 0 1 1], false, true),
    ([1 0 0 1; 0 1 0 2; 0 0 1 3; 0 0 0 2], false, true),
    ("not a matrix", false, false),
  )
  for (A, rot, hom) in cases
    @test isrot(A) == rot
    @test ishom(A) == hom
    @test !isrot(A; check = true)
    @test !ishom(A; check = true)
  end
  # from the MATLAB toolbox
  for A in (1, zeros(2, 2), zeros(4, 4), zeros(3, 1), zeros(1, 3))
    @test !isrot(A) && !isrot(A; check = true)
  end
  for d in ([1, 1, -1], [1, 2, 1], [2, 0.5, 1])
    @test isrot(diagm(d)) && !isrot(diagm(d); check = true)
    @test ishom(diagm([d; 1])) && !ishom(diagm([d; 1]); check = true)
  end
  @test isrot(diagm([1, 1, 1]); check = true) && ishom(diagm([1, 1, 1, 1]); check = true)
  @test !ishom(diagm([1, 1, 1, 0]); check = true)
  @test isrot(rotx(0.3); check = true)
  @test ishom(trotx(0.3; t = [1, 2, 3]); check = true)
  R = rotx(0.3) .+ 1e-10
  @test !isrot(R; check = true) && isrot(R; check = true, tol = 1e8)
  @test !ishom(r2t(R); check = true) && ishom(r2t(R); check = true, tol = 1e8)
end

@testset "rpy2r and rpy2tr" begin
  a = (0.1, 0.2, 0.3)
  d = rad2deg.(a)
  for (order, alias, R) in (
    (:zyx, :vehicle, rotz(0.3) * roty(0.2) * rotx(0.1)),
    (:xyz, :arm, rotx(0.3) * roty(0.2) * rotz(0.1)),
    (:yxz, :camera, roty(0.3) * rotx(0.2) * rotz(0.1)),
  )
    @test rpy2r(a...; order) ≈ R
    @test rpy2r(a; order) == rpy2r([a...]; order) == rpy2r(a...; order = alias)
    @test rpy2r(d...; order, unit = :deg) ≈ R
    @test rpy2r(d; order, unit = :deg) ≈ R
    @test rpy2tr(a...; order) == rpy2tr(a; order) == r2t(rpy2r(a; order))
    @test rpy2tr(d...; order, unit = :deg) ≈ r2t(R)
    @test rpy2tr(d; order, unit = :deg) ≈ r2t(R)
  end
  @test rpy2r(a) == rpy2r(a; order = :zyx)
  @test_throws ArgumentError rpy2r(a; order = :zxy)
  @test_throws DimensionMismatch rpy2r([1, 2])
end

@testset "rpy2r golden values" begin
  # spatialmath-python: rpy2r([0.1, -0.7, 2.5], order=...)
  a = [0.1, -0.7, 2.5]
  @test rpy2r(a; order = :zyx) ≈ [
    -0.6127484352439201 -0.5439571629532093 0.5732800013763112
    0.4577367437253077 -0.8356316429079677 -0.3036393103909358
    0.644217687237691 0.07635680875224371 0.761021162128422
  ]
  @test rpy2r(a; order = :xyz) ≈ [
    0.761021162128422 -0.07635680875224371 -0.644217687237691
    -0.46360111912062246 -0.7586508260022252 -0.4577367437253077
    -0.4537849635486094 0.6470073894194059 -0.6127484352439201
  ]
  @test rpy2r(a; order = :yxz) ≈ [
    -0.8356316429079677 -0.3036393103909358 0.4577367437253077
    0.07635680875224371 0.761021162128422 0.644217687237691
    -0.5439571629532093 0.5732800013763112 -0.6127484352439201
  ]
end

@testset "eul2r and eul2tr" begin
  a = (0.1, 0.2, 0.3)
  d = rad2deg.(a)
  R = rotz(0.1) * roty(0.2) * rotz(0.3)
  @test eul2r(a...) == eul2r(a) == eul2r([a...]) ≈ R
  @test eul2r(d...; unit = :deg) ≈ eul2r(d; unit = :deg) ≈ R
  @test eul2tr(a...) == eul2tr(a) == r2t(eul2r(a))
  @test eul2tr(d...; unit = :deg) ≈ eul2tr(d; unit = :deg) ≈ r2t(R)
  # spatialmath-python: eul2r([0.1, -0.7, 2.5])
  @test eul2r(0.1, -0.7, 2.5) ≈ [
    -0.669434764249144 -0.3754690622426381 -0.6409992821472791
    0.5343095063509093 -0.8428386575059874 -0.06431445278125644
    -0.5161108871528876 -0.38554634055083303 0.7648421872844885
  ]
  @test_throws DimensionMismatch eul2r([1, 2, 3, 4])
end

@testset "oa2r and oa2tr" begin
  @test oa2r([0, 1, 0], [0, 0, 1]) == I
  # spatialmath-python: oa2r([1, 2, 3], [-1, 0.5, 2])
  R = [
    0.408248290463863 0.8017837257372731 -0.4364357804719848
    -0.816496580927726 0.5345224838248488 0.2182178902359924
    0.408248290463863 0.2672612419124244 0.8728715609439696
  ]
  @test oa2r([1, 2, 3], [-1, 0.5, 2]) ≈ R
  @test oa2r((1, 2, 3), (-1, 0.5, 2)) isa SMatrix{3,3,Float64}
  @test isrot(oa2r([1, 2, 3], [-1, 0.5, 2]); check = true)
  @test oa2tr([1, 2, 3], [-1, 0.5, 2]) ≈ r2t(R)
  @test_throws DomainError oa2r([1, 2, 3], [2, 4, 6])
  @test_throws DomainError oa2r([0, 0, 0], [0, 0, 1])
end

@testset "tr2eul" begin
  eul = [0.1, 0.2, 0.3]
  for T in (eul2r(eul), eul2tr(eul), Matrix(eul2r(eul)))
    @test tr2eul(T) ≈ eul
    @test tr2eul(T; unit = :deg) ≈ rad2deg.(eul)
  end
  # singularities
  for θ in (0, π, -π)
    R = eul2r(0.4, θ, 1.1)
    @test tr2eul(R)[1] == 0
    @test eul2r(tr2eul(R)) ≈ R
    @test eul2r(tr2eul(R; flip = true)) ≈ R
    @test eul2r(tr2eul(R; unit = :deg); unit = :deg) ≈ R
  end
  @test tr2eul(eul2r(0.4, 0, 1.1)) ≈ [0, 0, 1.5]
  @test tr2eul(eul2r(0.4, π, 1.1)) ≈ [0, π, 0.7]
  # flip
  R = eul2r(-0.1, 0.2, 0.3)
  @test tr2eul(R; flip = true)[1] > 0
  @test eul2r(tr2eul(R; flip = true)) ≈ R
  R = eul2r(0.1, -0.7, 2.5)
  @test tr2eul(R) ≈ [0.1 - π, 0.7, 2.5 - π]
  @test tr2eul(R; flip = true) ≈ [0.1, -0.7, 2.5]
  @test tr2eul([1 0 0; 0 1 0; 0 0 1]) == [0, 0, 0]
  @test_throws DomainError tr2eul(ones(3, 3); check = true)
  @test_throws DimensionMismatch tr2eul(ones(2, 2))
end

@testset "tr2rpy" begin
  rpy = [0.1, 0.2, 0.3]
  for order in (:zyx, :xyz, :yxz, :vehicle, :arm, :camera)
    for T in (rpy2r(rpy; order), rpy2tr(rpy; order), Matrix(rpy2r(rpy; order)))
      @test tr2rpy(T; order) ≈ rpy
      @test tr2rpy(T; order, unit = :deg) ≈ rad2deg.(rpy)
    end
  end
  @test tr2rpy(rpy2r(rpy)) ≈ rpy
  @test_throws ArgumentError tr2rpy(rotx(0.1); order = :zxy)
  @test_throws ArgumentError tr2rpy(rotx(0.1); unit = :grad)
  @test_throws DomainError tr2rpy(ones(3, 3); check = true)
  @test_throws DimensionMismatch tr2rpy(ones(2, 2))
end

@testset "tr2rpy round trips, $order" for order in (:zyx, :xyz, :yxz)
  for r in (-3, 0, 0.4, π), p in (-π, -π / 2, -1, 0, 0.7, π / 2, 2.5), y in (-2, 0, 1.1, π)
    R = rpy2r(r, p, y; order)
    rpy = tr2rpy(R; order)
    @test rpy2r(rpy; order) ≈ R atol = 1e-14
    @test abs(rpy[2]) ≤ π / 2
  end
  # |pitch| > π/2 maps to the equivalent angles
  @test tr2rpy(rpy2r(0.4, 2.5, 1.1; order); order) ≈ [0.4 - π, π - 2.5, 1.1 - π]
  # half turns give π, never -π
  @test tr2rpy([-1 0 0; 0 -1 0; 0 0 1]; order) ≈ (order == :zyx ? [0, 0, π] : [π, 0, 0])
end

const GIMBAL_YAWS = ((:zyx, 0.7, 1.5), (:xyz, 1.5, 0.7), (:yxz, 0.7, 1.5))
@testset "tr2rpy gimbal lock, $order" for (order, up, down) in GIMBAL_YAWS
  # `up` and `down` are the yaw values given by spatialmath-python
  @test tr2rpy(rpy2r(0.4, π / 2, 1.1; order); order) ≈ [0, π / 2, up]
  @test tr2rpy(rpy2r(0.4, -π / 2, 1.1; order); order) ≈ [0, -π / 2, down]
  @test tr2rpy(rpy2r(20, 90, 50; order, unit = :deg); order, unit = :deg)[1:2] == [0, 90]
  # nearly singular: the matrix must still be reproduced to full precision
  for δ in (1e-15, 1e-12, 1e-8, 5e-8, 1e-6), p in (π / 2 - δ, δ - π / 2)
    R = rpy2r(0.4, p, 1.1; order)
    @test rpy2r(tr2rpy(R; order); order) ≈ R atol = 1e-14
  end
  R = rpy2r(0.4f0, Float32(π / 2), 1.1f0; order)
  @test tr2rpy(R; order) isa SVector{3,Float32}
  @test tr2rpy(R; order)[1] == 0
  @test rpy2r(tr2rpy(R; order); order) ≈ R
end

@testset "r2x and x2r" begin
  R = rpy2r(0.2, 0.3, 0.4)
  x = [0.2, 0.3, 0.4]
  @test r2x(R; representation = "eul") == r2x(R; representation = :eul) == tr2eul(R)
  @test x2r(x; representation = "eul") == x2r(x; representation = :eul) == eul2r(x)
  for (order, reps) in (
    (:xyz, ("rpy/xyz", :rpy_xyz, "arm", :arm, Symbol("rpy/xyz"))),
    (:zyx, ("rpy/zyx", :rpy_zyx, "vehicle", :vehicle)),
    (:yxz, ("rpy/yxz", :rpy_yxz, "camera", :camera)),
  )
    for representation in reps
      @test r2x(R; representation) == tr2rpy(R; order)
      @test x2r(x; representation) == rpy2r(x; order)
      @test r2x(x2r(x; representation); representation) ≈ x
    end
  end
  @test r2x(R) == tr2rpy(R; order = :xyz)
  @test x2r(x) == rpy2r(x; order = :xyz)
  @test_throws ArgumentError r2x(R; representation = "rpy/zxy")
  @test_throws ArgumentError x2r(x; representation = :foo)
end

@testset "tr2x and x2tr" begin
  T = transl(1, 2, 3) * rpy2tr(0.2, 0.3, 0.4)
  x = [1, 2, 3, 0.3, 0.2, 0.1]
  for representation in ("eul", "rpy/xyz", "rpy/zyx", "rpy/yxz", :arm, :vehicle, :camera)
    @test tr2x(T; representation) == [1:3; r2x(t2r(T); representation)]
    @test x2tr(x; representation) == rt2tr(x2r(x[4:6]; representation), 1:3)
    @test x2tr(tr2x(T; representation); representation) ≈ T
  end
  @test tr2x(T) isa SVector{6,Float64}
  @test tr2x(T) == tr2x(T; representation = "rpy/xyz")
  @test_throws DimensionMismatch tr2x(t2r(T))
  @test_throws DimensionMismatch x2tr([1, 2, 3])
end

@testset "tr2str" begin
  # expected strings are from spatialmath-python
  R = rotx(0.3) * roty(0.4)
  T = transl(1, 2, 3) * r2t(R)
  @test tr2str(R) == " rpy/zyx = 18.6°, 21.8°, 7.12°"
  @test tr2str(T) == "t = 1, 2, 3; rpy/zyx = 18.6°, 21.8°, 7.12°"
  @test tr2str(T; orient = "rpy/xyz") == "t = 1, 2, 3; rpy/xyz = 0°, 22.9°, 17.2°"
  @test tr2str(T; orient = :camera) == "t = 1, 2, 3; rpy/yxz = 6.87°, 15.8°, 23.9°"
  @test tr2str(T; orient = "rpy") == "t = 1, 2, 3; rpy = 18.6°, 21.8°, 7.12°"
  @test tr2str(T; orient = "eul") == "t = 1, 2, 3; eul = -35°, 28.4°, 38.5°"
  @test tr2str(T; unit = :rad) == "t = 1, 2, 3; rpy/zyx = 0.324, 0.381, 0.124"
  @test tr2str(T; label = "T", degsym = false) ==
        "T: t = 1, 2, 3; rpy/zyx = 18.6, 21.8, 7.12"
  @test tr2str(R; fmt = "%.1f") == " rpy/zyx = 18.6°, 21.8°, 7.1°"
  @test tr2str(transl(1e-7, 123456, -0.00012345)) ==
        "t = 0, 1.23e+05, -0.000123; rpy/zyx = 0°, 0°, 0°"
  @test_throws ArgumentError tr2str(T; orient = "foo")
  @test_throws ArgumentError tr2str(T; orient = "exp")
end

@testset "trprint" begin
  T = trotx(0.3; t = [1, 2, 3])
  @test sprint(trprint, T) == tr2str(T) * "\n"
  @test sprint(io -> trprint(io, T; orient = "eul", label = "T")) ==
        tr2str(T; orient = "eul", label = "T") * "\n"
end

@testset "type stability and allocations" begin
  R, T = rpy2r(0.1, 0.2, 0.3), rpy2tr(0.1, 0.2, 0.3)
  v = SA[0.1, 0.2, 0.3]
  roundtrip(R, order) = rpy2r(tr2rpy(R; order, unit = :deg); order, unit = :deg)
  euler(T) = eul2tr(tr2eul(T; flip = true))
  frame(v) = transl(v) * trotx(v[1]; t = v) * oa2tr(v, SA[1.0, 0.0, 0.0])
  chain(v) = trchain(:Rx => v[1], :Tz => v[2], :Ry => v[3]) * trscale(v)
  checks(R, T) = isrot(R; check = true) && ishom(T; check = true)
  for (f, args) in (
    (roundtrip, (R, :yxz)),
    (euler, (T,)),
    (frame, (v,)),
    (chain, (v,)),
    (checks, (R, T)),
  )
    @inferred f(args...)
    @test allocs(f, args...) == 0
  end
end

@testset "tr2eul sign of θ at the singularity" begin
  for R in
      (rotx(π), roty(π), roty(-π), rotx(π) * rotz(0.3), eul2r(π, π, 0), eul2r(0.2, 0, 0.1))
    e, f = tr2eul(R), tr2eul(R; flip = true)
    @test e[2] ≥ 0
    @test f[2] ≤ 0
    @test eul2r(e) ≈ R
    @test eul2r(f) ≈ R
  end
end
