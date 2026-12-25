using SpatialMath.Transforms2D
using SpatialMath.TransformsND
using LinearAlgebra
using Random
using StaticArrays

@testset "rot2 and trot2" begin
  @test rot2(0) == I(2)
  @test rot2(π / 2) ≈ [0 -1; 1 0] ≈ rot2(90; unit = :deg)
  @test rot2(π) ≈ -I(2) ≈ rot2(180; unit = :deg)
  @test det(rot2(0.3)) ≈ 1
  @test rot2(0.3) isa SMatrix{2,2,Float64}
  @test rot2(0.3f0; unit = :deg) isa SMatrix{2,2,Float32}
  @test rot2(big(60); unit = :deg)[1, 1] ≈ big(1) / 2 atol = 1e-70
  @test_throws ArgumentError rot2(1; unit = :grad)
  for t in ([3, 4], (3, 4), SA[3, 4])
    @test trot2(π / 2; t) ≈ [0 -1 3; 1 0 4; 0 0 1]
  end
  @test trot2(0.3) == r2t(rot2(0.3))
  @test t2r(trot2(0.3)) == rot2(0.3)
  @test trot2(90; unit = :deg, t = (1, 2)) ≈ [0 -1 1; 1 0 2; 0 0 1]
  @test_throws DimensionMismatch trot2(0.3; t = [1, 2, 3])
end

@testset "translations" begin
  T = [1 0 1; 0 1 2; 0 0 1]
  @test transl2(1, 2) == transl2([1, 2]) == transl2((1, 2)) == T
  @test pos2tr2(1, 2) == pos2tr2([1, 2]) == pos2tr2((1, 2)) == T
  @test transl2(T) == tr2pos2(T) == [1, 2]
  @test transl2(rt2tr(rot2(0.2), [1, 2])) == [1, 2]
  @test transl2(1, 2.5) isa SMatrix{3,3,Float64}
  @test_throws DimensionMismatch transl2([1, 2, 3])
  @test_throws DimensionMismatch transl2(ones(2, 2))
end

@testset "configuration vectors" begin
  @test xyt2tr([1, 2, 0]) == transl2(1, 2)
  @test xyt2tr([1, 2, 0.2]) == rt2tr(rot2(0.2), [1, 2])
  @test xyt2tr((1, 2, 30); unit = :deg) ≈ xyt2tr((1, 2, π / 6))
  @test tr2xyt(xyt2tr([1, 2, -0.4])) ≈ [1, 2, -0.4]
  # upstream ignores `unit` here
  @test tr2xyt(trot2(-0.5; t = (1, 2)); unit = :deg) ≈ [1, 2, rad2deg(-0.5)]
  @test tr2xyt([-1 0 0; 0 -1 0; 0 0 1]) ≈ [0, 0, π]
  @test_throws ArgumentError tr2xyt(trot2(0.1); unit = :degrees)
  @test_throws DimensionMismatch xyt2tr([1, 2])
end

@testset "ishom2 and isrot2" begin
  # columns: matrix, isrot2, isrot2 checked, ishom2, ishom2 checked
  for (A, r, rc, h, hc) in (
    ([1 0; 0 1], true, true, false, false),
    ([1 1; 0 1], true, false, false, false),
    ([0 1; 1 0], true, false, false, false),
    ([1 0 3; 0 1 4; 0 0 1], false, false, true, true),
    ([1 1 3; 0 1 4; 0 0 1], false, false, true, false),
    ([1 0 3; 0 1 4; 9 0 1], false, false, true, false),
    ([1 0 3; 0 1 4; 0 0 2], false, false, true, false),
    ([1, 2], false, false, false, false),
    ("no", false, false, false, false),
  )
    @test isrot2(A) == r
    @test isrot2(A; check = true) == rc
    @test ishom2(A) == h
    @test ishom2(A; check = true) == hc
  end
  @test isrot2(rot2(0.3f0); check = true)
  @test ishom2(trot2(big(0.3)); check = true)
end

@testset "trinv2" begin
  T = trot2(0.7; t = (3, -4))
  @test trinv2(T) * T ≈ I(3)
  @test trinv2(T) ≈ inv(T)
  @test trinv2(T)[1:2, 3] ≈ [0.2823441870972987, 4.992021810851027]
  @test_throws DimensionMismatch trinv2(rot2(0.1))
end

@testset "trnorm2" begin
  R = round.(rot2(0.4); digits = 3)
  @test !isrot2(R; check = true)
  @test isrot2(trnorm2(R); check = true)
  @test trnorm2(R)[:, 2] ≈ normalize(R[:, 2])
  T = trnorm2(rt2tr(R, [3, 4]))
  @test ishom2(T; check = true)
  @test transl2(T) == [3, 4]
  @test trnorm2([0.76 -0.64 3; 0.64 0.76 -4; 0 0 1]) ≈ [
    0.7649111981170508 -0.6441357457827797 3
    0.6441357457827797 0.7649111981170508 -4
    0 0 1
  ]
  @test_throws DomainError trnorm2([1 0; 0 0])
  @test_throws DimensionMismatch trnorm2(ones(4, 4))
end

@testset "trexp2" begin
  @test trexp2(skew(0.5)) == rot2(0.5) == trexp2(0.5) == trexp2([0.5])
  @test trexp2([1], 0.3) ≈ rot2(0.3)
  @test trexp2(skew(-1), 0.3) ≈ rot2(-0.3)
  T = Matrix(transl2(1, 2) * trot2(0.5))
  @test trexp2(real(log(T)); check = false) ≈ T
  for S in ([1, 2, -0.8], [3, -4, 1e-3], [3, -4, 0.15], [3, -4, 0.16], [1, 2, π], [1, 2, 7])
    @test trexp2(S) ≈ exp(Matrix(skewa(S))) rtol = 1e-13
    @test trexp2(skewa(S)) == trexp2(S)
  end
  @test trexp2([0, 0, 0]) == I(3)
  @test trexp2([3, 4, 0]) == transl2(3, 4)
  @test transl2(trexp2([1e-18, 0, 0])) == [1e-18, 0]
  # unit twist and an angle, golden values from Python
  @test trexp2([0.6, 0.8, 0], 2.5) ≈ transl2(1.5, 2)
  @test trexp2([1, 2, -1], 0.4) ≈ [
    0.9210609940028851 0.3894183423086505 0.5472963543028804
    -0.3894183423086505 0.9210609940028851 0.6998976786201861
    0 0 1
  ]
  # MATLAB returns the identity for θ < 0
  @test trexp2(1, -0.3) ≈ trexp2(skew(1), -0.3) ≈ rot2(-0.3)
  for S in ([1, 2, 1], [1, 2, -1], [0.6, 0.8, 0]), θ in (-0.3, -2.0, 0.0)
    @test trexp2(S, θ) ≈ exp(Matrix(skewa(S)) * θ)
    @test trexp2(skewa(S), θ) ≈ inv(trexp2(S, -θ))
  end
  @test_throws DomainError trexp2([1, 2, 3], 0.4)
  @test_throws DomainError trexp2([1, 1, 0], 0.4)
  @test_throws DomainError trexp2(2, 0.4)
  @test_throws DomainError trexp2([1 2; 3 4])
  @test_throws DomainError trexp2(ones(3, 3))
  @test_throws DimensionMismatch trexp2([1, 2])
  @test_throws DimensionMismatch trexp2(ones(4, 4))
end

@testset "trlog2" begin
  @test trlog2(rot2(0.5)) ≈ skew(0.5)
  @test trlog2(rot2(0.5); twist = true) ≈ 0.5
  T = transl2(1, 2) * trot2(0.5)
  @test trlog2(T) ≈ log(Matrix(T))
  @test trlog2(T; twist = true) ≈ vexa(trlog2(T))
  # golden values from Python
  @test trlog2(trot2(0.7; t = (3, -4)); twist = true) ≈
        [1.476487767037973, -4.885317022717296, 0.7]
  @test trlog2(trot2(3.1; t = (3, -4)); twist = true) ≈
        [-6.103283137066361, -4.778955817244852, 3.1]
  @test trlog2(I(3)) == zeros(3, 3)
  @test trlog2(transl2(3, 4); twist = true) == [3, 4, 0]
  @test_throws DomainError trlog2([1 1; 0 1])
  @test_throws DomainError trlog2([1 0 0; 0 1 0; 1 0 1])
  @test_throws DimensionMismatch trlog2(ones(4, 4))
  @test trlog2(trot2(0.3f0; t = (1.0f0, 2.0f0))) isa SMatrix{3,3,Float32}
end

@testset "trlog2 in all quadrants" begin
  h = sqrt(3) / 2
  for (c, s) in ((1, 0), (h, 0.5), (-0.5, h), (-0.5, -h), (-1, 0), (0, 1), (0, -1))
    R = [c -s; s c]
    for T in (R, rt2tr(R, [1, 2]))
      @test exp(Matrix(trlog2(T))) ≈ T atol = 1e-12
      @test trexp2(trlog2(T; twist = true)) ≈ T atol = 1e-12
    end
  end
end

@testset "log and exp are accurate near 0 and π" begin
  for θ in (0.0, 1e-300, 1e-16, 1e-12, 1e-8, 1e-4, 0.1, 0.15, 0.16, 1.0, 3.0), σ in (1, -1)
    for φ in (σ * θ, σ * (π - θ))
      abs(φ) > 3.2 && continue
      S = [1.5, -2.5, φ]
      Sb = big.(S)
      @test trexp2(S) ≈ trexp2(Sb) rtol = 4eps()
      T = trot2(φ; t = (1.5, -2.5))
      ref = trlog2(big.(T); twist = true, check = false)
      @test trlog2(T; twist = true) ≈ ref rtol = 4eps()
      @test trlog2(trexp2(S); twist = true) ≈ [S[1], S[2], φ] rtol = 1e-14
    end
  end
  # independent check of the BigFloat reference
  T = trot2(big"0.3"; t = (1, 2))
  @test trexp2(trlog2(T)) ≈ T atol = 1e-70
end

@testset "tr2adjoint2 and tr2jac2" begin
  T = xyt2tr([1, 2, 0.2])
  X = [1, 2, 3]
  @test tr2adjoint2(T) * X ≈ vexa(T * skewa(X) * trinv2(T))
  @test tr2adjoint2(trot2(0.7; t = (3, -4)))[:, 3] == [-4, -3, 1]
  @test tr2adjoint2(rot2(0.3)) == ones(1, 1)
  @test_throws DimensionMismatch tr2adjoint2(ones(4, 4))
  @test tr2jac2(trot2(0.3; t = [4, 5])) == trot2(0.3)
  @test_throws DimensionMismatch tr2jac2(rot2(0.3))
end

@testset "trinterp2" begin
  for (X0, X1, mid) in (
    (rot2(-0.3), rot2(0.3), I(2)),
    (trot2(-0.3), trot2(0.3), I(3)),
    (transl2(-1, -2), transl2(1, 2), I(3)),
    (xyt2tr([-1, -2, -0.3]), xyt2tr([1, 2, 0.3]), I(3)),
  )
    @test trinterp2(X0, X1, 0) ≈ X0
    @test trinterp2(X0, X1, 1) ≈ X1
    @test trinterp2(X0, X1, 0.5) ≈ mid
    @test trinterp2(nothing, X1, 0) == one(X1)
    @test trinterp2(X1, 1) ≈ X1
  end
  @test trinterp2(rot2(0.3), 0.5) ≈ rot2(0.15)
  @test trinterp2(nothing, xyt2tr([1, 2, 0.3]), 0.5) ≈ xyt2tr([0.5, 1, 0.15])
  # MATLAB TransformationsTest.m, trinterp2: half a turn
  T0, T1 = transl2(1, 2), transl2(-1, -2) * trot2(π)
  @test trinterp2(T0, T1, 0.5) ≈ trot2(π / 2)
  @test trinterp2(transl2(2, 4) * trot2(π), 0.5) ≈ transl2(1, 2) * trot2(π / 2)
  # across ±π, golden values from Python
  T0, T1 = trot2(-2.9; t = (1, 2)), trot2(2.8; t = (-3, 5))
  T = trinterp2(T0, T1, 0.3)
  @test T[:, 1] ≈ [-0.9977805724842488, -0.06658775542849288, 0]
  @test T[:, 3] ≈ [-0.2, 2.9, 1]
  T = trinterp2(T0, T1, 0.3; shortest = false)
  @test T[:, 1] ≈ [0.371659872260533, -0.9283689672491666, 0]
  @test trinterp2(T0, T1, 1; shortest = false) ≈ T1
  @test_throws DimensionMismatch trinterp2(rot2(0.1), trot2(0.1), 0.5)
  @test_throws DimensionMismatch trinterp2(ones(4, 4), 0.5)
end

@testset "tr2str2 and trprint2" begin
  T = trot2(0.7; t = (3, -4))
  @test tr2str2(T) == "t = 3, -4; 40.1°"
  @test tr2str2(T; label = "A") == "A: t = 3, -4; 40.1°"
  @test tr2str2(T; unit = :rad) == "t = 3, -4; 0.7 rad"
  @test tr2str2(T; fmt = "%.5g") == "t = 3, -4; 40.107°"
  @test tr2str2(rot2(0.3)) == "17.2°"
  @test tr2str2(rot2(0.3f0); label = "R", unit = :rad) == "R: 0.3 rad"
  @test tr2str2(transl2(1e-20, 1e10)) == "t = 0, 1e+10; 0°"
  @test sprint(trprint2, T) == "t = 3, -4; 40.1°\n"
  @test_throws ArgumentError tr2str2(T; unit = :grad)
  @test_throws DimensionMismatch tr2str2(ones(4, 4))
end

@testset "points2tr2" begin
  T = xyt2tr([1, 2, 0.2])
  p1 = rand(Xoshiro(1), 2, 5)
  @test points2tr2(p1, homtrans(T, p1)) ≈ T
  @test points2tr2(p1, homtrans(trot2(π), p1)) ≈ trot2(π)
  # not an exact fit, golden values from Python (SVD method)
  p2 = [1 1.2 2.9 3.1; 2 3.1 2.8 5]
  @test points2tr2([0 1 2 3; 0 1 0 2], p2) ≈ [
    0.9228009100152791 -0.38527714761580667 0.9547564956889363
    0.38527714761580695 0.9228009100152789 1.95498359606483
    0 0 1
  ]
  @test_throws DimensionMismatch points2tr2(ones(2, 3), ones(2, 4))
  @test_throws DimensionMismatch points2tr2(ones(3, 3), ones(3, 3))
end

@testset "ICP2d" begin
  rng = Xoshiro(3)
  p = rand(rng, 2, 30)
  T = xyt2tr([1, 2, 0.2])
  ref = homtrans(T, p)[:, randperm(rng, 30)]
  @test ICP2d(ref, p; T) ≈ T
  # from an inexact initial pose
  T0 = xyt2tr([1.02, 1.98, 0.22])
  @test ICP2d(ref, p; T = T0, max_iter = 100, min_delta_err = 0) ≈ T
  @test ICP2d(ref, p; T = T0, max_iter = 0) ≈ T0
  # extra reference points have no partner
  @test ICP2d(hcat(ref, [50 60; 50 70]), p; T) ≈ T
  # noisy data still gives a valid SE(2) matrix
  X = ICP2d(ref + 0.01randn(rng, 2, 30), p; max_iter = 100, min_delta_err = 0)
  @test ishom2(X; check = true)
  @test_throws DimensionMismatch ICP2d(ones(3, 4), ones(2, 4))
end

@testset "ICP2d with a large initial rotation" begin
  # Points far apart, so the first correspondences are already right and one step is enough
  # provided that it is composed on the left. Upstream composes on the right and diverges.
  p = [0.0 10 0 -7 12; 0 0 15 -9 20]
  T = xyt2tr([3, -2, 2.0])
  T0 = xyt2tr([3.5, -2.5, 1.9])
  @test ICP2d(homtrans(T, p), p; T = T0, max_iter = 1) ≈ T
  @test ICP2d(homtrans(T, p), p; T = T0, max_iter = 100, min_delta_err = 0) ≈ T
end

@testset "trchain2" begin
  # MATLAB TransformationsTest.m, trchain2_test
  @test trchain2(:Tx => 0, :Ty => 0, :R => 0) == I(3)
  @test trchain2(:Tx => 1, :Ty => 2) == transl2(1, 2)
  @test trchain2(:R => 0.3, :Rz => 0.4) ≈ trot2(0.3) * trot2(0.4)
  @test trchain2(:R => 0.3, :Tx => 1, :Ty => 2.5) ≈ trot2(0.3) * transl2(1, 2.5)
  @test trchain2(:Tx => 1, :R => 90, :Ty => 2; unit = :deg) ≈
        transl2(1, 0) * trot2(90; unit = :deg) * transl2(0, 2)
  @test trchain2() == I(3)
  @test_throws ArgumentError trchain2(:Tz => 1)
  @test_throws ArgumentError trchain2(:R => 1; unit = :grad)
end

@testset "static input is type stable and does not allocate" begin
  T, R = trot2(0.3; t = (1.0, 2.0)), rot2(0.3)
  S = SA[1.0, 2.0, 0.3]
  logT(T) = trlog2(T)
  twistT(T) = trlog2(T; twist = true)
  chain(x) = trchain2(:R => x[1], :Tx => x[2], :Ty => x[3])
  mid(T) = trinterp2(T, T, 0.5)
  for (f, x) in (
    (xyt2tr, S),
    (tr2xyt, T),
    (transl2, T),
    (trinv2, T),
    (trnorm2, T),
    (trnorm2, R),
    (tr2adjoint2, T),
    (tr2jac2, T),
    (trexp2, S),
    (trexp2, skewa(S)),
    (logT, T),
    (logT, R),
    (twistT, T),
    (twistT, R),
    (mid, T),
    (mid, R),
    (chain, S),
  )
    @inferred f(x)
    allocs(f, x) = @allocated f(x)
    allocs(f, x)
    @test allocs(f, x) == 0
  end
end

@testset "trexp2 of a zero twist with θ" begin
  # as trexp
  @test trexp2([0, 0, 0], 0.5) == I(3)
  @test trexp2(zeros(3, 3), 0.5) == I(3)
  @test trexp2(0, 0.5) == I(2)
  @test_throws DomainError trexp2([0, 0, 2], 0.5)
end
