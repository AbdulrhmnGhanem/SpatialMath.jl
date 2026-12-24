using SpatialMath
using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using LinearAlgebra
using Random
using StaticArrays

spline_pose(t; rpy = (0, 0, 0)) = SE3(rt2tr(rpy2r(rpy...), t))
rotation_error(X, Y) = norm(trlog(rotation(X)' * rotation(Y); twist = true, check = false))

# body and world velocities by central differences
function numeric_velocity(s, t, h = 1e-5)
  X, A, B = matrix(s(t)), matrix(s(t - h)), matrix(s(t + h))
  body = trlog(trinv(A) * B; twist = true, check = false) / 2h
  v = (B[SA[1, 2, 3], 4] - A[SA[1, 2, 3], 4]) / 2h
  ω = trlog(t2r(B) * t2r(A)'; twist = true, check = false) / 2h
  return body, [v; ω]
end

function check_derivative(s, times)
  for t in times
    body, world = numeric_velocity(s, t)
    @test derivative(s, t).S ≈ body rtol = 1e-7
    @test derivative(s, t; frame = :world).S ≈ world rtol = 1e-7
  end
end

# the control poses used by upstream's tests
const SPIRAL =
  [SE3(transl(e, 2cospi(e / 2), 2sinpi(e / 2)) * troty(e * π / 8)) for e in 0:7]

# poses with rotations about different axes, at uneven times
const TIMES = [0, 1, 1.5, 3, 4]
const TUMBLE = [
  spline_pose([0, 0, 0]),
  spline_pose([1, 2, 0]; rpy = (0.3, -0.4, 1.0)),
  spline_pose([2, 1, -1]; rpy = (1.2, 0.4, 1.9)),
  spline_pose([4, 0, 1]; rpy = (1.0, -0.9, 3.0)),
  spline_pose([3, 3, 3]; rpy = (-0.5, 0.2, -2.5)),
]

# Golden values in this file are from spatialmath-python with SciPy 1.18.
#! format: off

@testset "BSplineSE3" begin
  s = BSplineSE3(SPIRAL)
  @test s(0) ≈ SPIRAL[1]
  @test s(1) ≈ SPIRAL[end]
  golden = [
    0.13 => [0.8462839784992353, 0.0, -0.5327320412135034, 0.0, 1.0, 0.0, 0.5327320412135034, 0.0, 0.8462839784992353, 1.547599477082573, -0.6782708333333333, 1.0420107165872519],
    0.5 => [0.19509032201612853, 0.0, -0.9807852804032304, 0.0, 1.0, 0.0, 0.9807852804032304, 0.0, 0.19509032201612853, 3.39724231231624, 0.9166666666666659, -0.8137739381971496],
    0.77 => [-0.3465506892208108, 0.0, -0.9380312467080086, 0.0, 1.0, 0.0, 0.9380312467080086, 0.0, -0.3465506892208108, 4.885883333746957, 0.195395833333334, 1.3006251262465196],
    1.1 => [-0.9344571809840385, 0.0, 0.3560755213537767, 0.0, 1.0, 0.0, -0.3560755213537767, 0.0, -0.9344571809840385, 6.6405514892995505, 5.64583333333334, -5.780262972981278],
  ]
  for (t, x) in golden
    @test vec(matrix(s(t))[1:3, :]) ≈ x
  end
  # other degree, uneven knots
  s = BSplineSE3(SPIRAL[1:5]; degree = 2, knots = [0, 0, 0, 1, 1.5, 3, 3, 3])
  @test vec(matrix(s(1.2))[1:3, :]) ≈ [0.7289686274214116, 0.0, -0.6845471059286887, 0.0, 1.0, 0.0, 0.6845471059286887, 0.0, 0.7289686274214116, 1.9804945835276142, -1.6800000000000004, 0.18246228759220653]
  @test s(3) ≈ SPIRAL[5]
end
#! format: on

@testset "BSplineSE3 special cases" begin
  # the fewest control poses: a Bézier curve of the twists
  s = BSplineSE3(TUMBLE[1:4])
  ξ = [trlog(X.A; twist = true) for X in TUMBLE[1:4]]
  @test s(0.3) ≈ SE3(trexp(0.7^3 * ξ[1] + 3 * 0.7^2 * 0.3 * ξ[2] +
                           3 * 0.7 * 0.3^2 * ξ[3] + 0.3^3 * ξ[4]))
  # degree 1 between two poses is a screw motion
  s = BSplineSE3([one(SE3), TUMBLE[2]]; degree = 1)
  @test s(0.5) * s(0.5) ≈ TUMBLE[2]
  # degree 0 is piecewise constant
  s = BSplineSE3(TUMBLE[1:2]; degree = 0)
  @test s(0.2) ≈ TUMBLE[1] && s(0.7) ≈ TUMBLE[2]
  @test iszero(derivative(s, 0.2).S)
  # repeated knots inside the domain and at its unclamped ends
  s = BSplineSE3(TUMBLE; degree = 2, knots = [0, 1, 1, 2, 2, 3, 3, 4])
  @test all(isfinite, matrix(s(1))) && all(isfinite, matrix(s(3)))
  @test s(2) ≈ TUMBLE[3]

  @test_throws ArgumentError BSplineSE3(TUMBLE[1:3])
  @test_throws DomainError BSplineSE3(TUMBLE; degree = -1)
  @test_throws DimensionMismatch BSplineSE3(TUMBLE; knots = 0:7)
  @test_throws ArgumentError BSplineSE3(TUMBLE; knots = 9:-1:1)
  @test_throws ArgumentError BSplineSE3(TUMBLE; knots = zeros(9))
end

@testset "BSplineSE3 derivative" begin
  check_derivative(BSplineSE3(SPIRAL), (0.05, 0.4, 0.77, 0.95))
  check_derivative(BSplineSE3(TUMBLE), (0.05, 0.4, 0.77, 0.95))
  check_derivative(BSplineSE3(TUMBLE; degree = 1), (0.1, 0.4, 0.8))
  # far from the origin
  check_derivative(BSplineSE3([spline_pose([1e3, 0, 0]) * X for X in TUMBLE]), (0.4, 0.8))
  @test_throws ArgumentError derivative(BSplineSE3(SPIRAL), 0.5; frame = :other)
end

@testset "InterpSplineSE3 invalid input" begin
  @test_throws DimensionMismatch InterpSplineSE3(1:3, TUMBLE)
  @test_throws ArgumentError InterpSplineSE3([0], TUMBLE[1:1])
  @test_throws ArgumentError InterpSplineSE3([0, 1, 1, 2, 3], TUMBLE)
  @test_throws ArgumentError InterpSplineSE3([0, 2, 1, 3, 4], TUMBLE)
  for bc_type in (:other, :periodic, "natural", 3 => [0, 0, 0], (:natural, :periodic))
    @test_throws ArgumentError InterpSplineSE3(TIMES, TUMBLE; bc_type)
  end
  @test_throws DimensionMismatch InterpSplineSE3(TIMES, TUMBLE; bc_type = 1 => [0, 0])
end
