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

@testset "InterpSplineSE3 passes through its poses" begin
  times = range(0, 10, 8)
  for normalize_time in (false, true)
    s = InterpSplineSE3(times, SPIRAL; normalize_time)
    @test s.timepoints ≈ (normalize_time ? times / 10 : times)
    @test all(s.(s.timepoints) .≈ SPIRAL)
  end
  s = InterpSplineSE3(TIMES .- 7, TUMBLE; normalize_time = true)
  @test s.timepoints ≈ TIMES / 4
  @test all(s.(s.timepoints) .≈ TUMBLE)
  # any strictly increasing times will do
  s = InterpSplineSE3(range(0, 1e-12, 8), SPIRAL)
  @test all(isapprox.(s.(s.timepoints), SPIRAL; atol = 1e-9))
  s = InterpSplineSE3(TIMES .- 10, TUMBLE)
  @test s(-8.5) ≈ TUMBLE[3]
end

#! format: off
@testset "InterpSplineSE3 position" begin
  golden = [
    :not_a_knot => ([0.1293714285714282, 1.876647619047619, 0.8329142857142859], [3.264, -0.08000000000000025, -0.792], [3.5839999999999996, 1.6966666666666672, 2.6080000000000005]),
    :natural => ([0.28584615384615386, 1.2625384615384616, 0.27999999999999997], [3.3401709401709403, -0.22793162393162397, -0.7884444444444441], [3.42425, 1.9210625000000008, 2.4455]),
    :clamped => ([0.1807058823529412, 0.7091764705882353, 0.14211764705882357], [3.4198867102396515, -0.514806100217865, -0.9175250544662308], [3.1826470588235294, 2.5326617647058827, 2.751441176470588]),
    (1 => [1, 2, 3], 2 => [-1, 0, 1]) => ([0.34059130434782603, 1.0390260869565218, 0.6322086956521741], [3.327695974235105, -0.252361996779388, -0.731488566827697], [3.4726565217391303, 1.9243304347826093, 2.3911434782608696]),
  ]
  for (bc_type, x) in golden
    s = InterpSplineSE3(TIMES, TUMBLE; bc_type)
    @test collect(translation.(s.((0.4, 2.2, 3.7)))) ≈ collect(x)
  end

  closed = [TUMBLE[1:4]; TUMBLE[1]]
  s = InterpSplineSE3(TIMES, closed; bc_type = :periodic)
  @test translation(s(0.4)) ≈ [-0.1530847457627118, 1.009627118644068, 0.08311864406779665]
  @test translation(s(2.2)) ≈ [3.8143578154425613, 0.1886854990583804, -0.38916760828625196]
  @test translation(s(3.7)) ≈ [1.0096949152542363, -0.2885423728813559, 0.29762711864406743]
  s = InterpSplineSE3(TIMES[1:4], closed[[1, 2, 3, 1]]; bc_type = :periodic)
  @test derivative(s, 0; frame = :world).S[1:3] ≈ derivative(s, 3; frame = :world).S[1:3]
  s = InterpSplineSE3(TIMES[1:3], TUMBLE[[1, 2, 1]]; bc_type = :periodic)
  @test translation(s(0.4)) ≈ [0.304, 0.608, 0]
  s = InterpSplineSE3(TIMES[1:2], TUMBLE[[2, 2]]; bc_type = :periodic)
  @test s(0.4) ≈ TUMBLE[2]

  # few poses
  for (n, bc_type, x) in (
    (2, :not_a_knot, [0.4, 0.8, 0]), (2, :natural, [0.4, 0.8, 0]), (2, :clamped, [0.352, 0.704, 0]),
    (3, :not_a_knot, [0.24, 1.44, 0.32]), (3, :natural, [0.288, 1.248, 0.224]), (3, :clamped, [0.112, 0.8, 0.192]),
  )
    @test translation(InterpSplineSE3(TIMES[1:n], TUMBLE[1:n]; bc_type)(0.4)) ≈ x
  end
end

@testset "InterpSplineSE3 rotation" begin
  s = InterpSplineSE3(TIMES, TUMBLE)
  # rotation matrix and angular velocity in the body frame
  golden = [
    0.4 => ([0.8738860699321124, 0.3632985241942703, 0.32301287760222885, -0.42637390619929677, 0.8919719799314564, 0.15030395580127243, -0.23351323065505414, -0.26907279560636155, 0.9343828989090162], [0.5448263496589021, -0.9041986881339394, 1.058394974206483]),
    2.2 => ([-0.8212455352501054, 0.5265718342924526, 0.219722265966948, 0.3550600825484822, 0.170191793932309, 0.9192209152639901, 0.4466409168587596, 0.8329206784610312, -0.3267338898546986], [-0.13648818382580294, 0.40777290837882946, 1.0473538111228795]),
    3.7 => ([-0.787776419751915, -0.5717949149896095, 0.22903905272874342, 0.5371596339848126, -0.8197076800160121, -0.19884377521076585, 0.30144293008819617, -0.033613903593491715, 0.9528915286563578], [-0.9444716558422522, 1.3889947654940975, 0.5465830937162868]),
    4.2 => ([-0.7525217564876286, -0.4968294312173176, -0.43228638920170837, 0.651670203021739, -0.46701322682976454, -0.5976826854273566, 0.09506288711363517, -0.731477383274649, 0.6752065500654542], [-1.0536833160435186, 1.0790960575292434, 0.43761314142155905]),
  ]
  for (t, (R, ω)) in golden
    @test vec(rotation(s(t))) ≈ R
    @test derivative(s, t).S[4:6] ≈ ω
  end
  two, three = (InterpSplineSE3(TIMES[1:n], TUMBLE[1:n]) for n in 2:3)
  @test vec(rotation(two(0.4))) ≈ [0.9115605037789115, 0.39267542292450247, 0.12191579135370556, -0.4086997420935036, 0.8977724282166796, 0.16422298239476316, -0.04496630697578755, -0.19952613704723046, 0.9788602310197146]
  @test vec(rotation(three(0.4))) ≈ [0.8751952176998131, 0.36605279617196523, 0.3162889206565138, -0.4257593535745366, 0.8932541267592891, 0.14431229286271047, -0.22970046530028962, -0.2609643949702443, 0.9376221418026799]
end
#! format: on

@testset "InterpSplineSE3 properties" begin
  # cubics are reproduced exactly by a not-a-knot spline
  p(t) = SA[t^3-2t, 1-t^2, t^3+t^2]
  s = InterpSplineSE3(TIMES, spline_pose.(p.(TIMES)))
  @test translation(s(2.3)) ≈ p(2.3)
  @test derivative(s, 2.3).S ≈ [3 * 2.3^2 - 2, -2 * 2.3, 3 * 2.3^2 + 2 * 2.3, 0, 0, 0]
  # so is rotation at a constant rate, through more than one turn
  s = InterpSplineSE3(0:4, [SE3(trotx(2t)) for t in 0:4])
  @test rotation(s(3.3)) ≈ rotx(6.6)
  @test derivative(s, 3.3).S ≈ [0, 0, 0, 2, 0, 0]
  # half turns between poses
  s = InterpSplineSE3(0:3, [SE3(trotz(π * t)) for t in 0:3])
  @test all(s.(0:3) .≈ [SE3(trotz(π * t)) for t in 0:3])

  # boundary conditions, and moving the world frame moves the trajectory
  s = InterpSplineSE3(TIMES, TUMBLE; bc_type = (:clamped, 1 => (1, 2, 3)))
  @test norm(derivative(s, 0).S[1:3]) < 1e-12
  @test derivative(s, 4; frame = :world).S[1:3] ≈ [1, 2, 3]
  X = TUMBLE[3]
  @test InterpSplineSE3(TIMES, [X * Y for Y in TUMBLE])(2.2) ≈
        X * InterpSplineSE3(TIMES, TUMBLE)(2.2)

  # velocity and acceleration are continuous at the inner poses
  s = InterpSplineSE3(TIMES, TUMBLE)
  acceleration(t, h) =
    (-3 * derivative(s, t).S + 4 * derivative(s, t + h).S - derivative(s, t + 2h).S) / 2h
  for t in TIMES[2:4]
    @test derivative(s, prevfloat(t)).S ≈ derivative(s, t).S
    @test acceleration(prevfloat(t), -1e-4) ≈ acceleration(t, 1e-4) atol = 1e-5
  end
end

@testset "InterpSplineSE3 derivative" begin
  check_derivative(InterpSplineSE3(TIMES, TUMBLE), (0.2, 1.2, 2.5, 3.9, 4.1))
  check_derivative(InterpSplineSE3(0:7, SPIRAL; bc_type = :natural), (0.2, 3.5, 6.7))
  # normalising time by a range of 4 makes everything 4 times faster
  s = InterpSplineSE3(TIMES, TUMBLE)
  n = InterpSplineSE3(TIMES, TUMBLE; normalize_time = true)
  @test derivative(n, 0.6).S ≈ 4 * derivative(s, 2.4).S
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

# upstream's test data, a helix
helix(t) = SE3(transl(0.4t, 0.4sinpi(t), 0.4cospi(t)) * trotx(π * t))
const HELIX = helix.(range(0, 5, 300))

@testset "SplineFit errors" begin
  fit = SplineFit(TIMES, TUMBLE)
  for normalize_time in (false, true)
    s = InterpSplineSE3(TIMES, TUMBLE; normalize_time)
    @test maximum(angular_errors(fit, s)) < 1e-14
    @test maximum(euclidean_errors(fit, s)) < 1e-14
    s = InterpSplineSE3(TIMES[[1, 3, 5]], TUMBLE[[1, 3, 5]]; normalize_time)
    X = InterpSplineSE3(TIMES[[1, 3, 5]], TUMBLE[[1, 3, 5]])(1)
    @test angular_errors(fit, s)[2] ≈ rotation_error(X, TUMBLE[2])
    @test euclidean_errors(fit, s)[2] ≈ norm(translation(X) - translation(TUMBLE[2]))
    @test angular_errors(fit, s)[[1, 3, 5]] ≈ zeros(3) atol = 1e-14
  end
  @test_throws DimensionMismatch SplineFit(1:2, TUMBLE)
  @test_throws ArgumentError SplineFit([1], TUMBLE[1:1])
  @test_throws ArgumentError SplineFit(5:-1:1, TUMBLE)
end

@testset "SplineFit downsampling" begin
  # upstream only tests data that already has normalised time
  for times in (range(0, 1, 300), range(3, 8, 300)), normalize_time in (true, false)
    fit = SplineFit(times, HELIX)
    s, kept =
      stochastic_downsample_interpolation(MersenneTwister(1), fit; normalize_time)
    @test length(kept) < 0.8 * 300
    @test issorted(kept) && kept[1] == 1 && kept[end] == 300
    @test s.control_poses == HELIX[kept]
    @test s.timepoints ≈ (normalize_time ? range(0, 1, 300) : times)[kept]
    @test maximum(angular_errors(fit, s)) < deg2rad(5)
    @test maximum(euclidean_errors(fit, s)) < 5e-3
  end
  # the global check guarantees the tolerance
  fit = SplineFit(range(0, 5, 60), helix.(range(0, 5, 60)))
  tolerances = (epsilon_xyz = 2e-3, epsilon_angle = 1e-2)
  s, kept = stochastic_downsample_interpolation(
    MersenneTwister(2), fit; tolerances..., check_type = :global,
  )
  @test length(kept) < 30
  @test maximum(euclidean_errors(fit, s)) ≤ 2e-3
  @test maximum(angular_errors(fit, s)) ≤ 1e-2
  # nothing can be dropped with zero tolerance, nor from two poses
  fit = SplineFit(TIMES, TUMBLE)
  @test last(stochastic_downsample_interpolation(fit; epsilon_xyz = 0)) == 1:5
  @test last(stochastic_downsample_interpolation(SplineFit(1:2, TUMBLE[1:2]))) == 1:2
  @test_throws ArgumentError stochastic_downsample_interpolation(fit; check_type = :other)
end

@testset "spline types" begin
  b, s = BSplineSE3(TUMBLE), InterpSplineSE3(TIMES, TUMBLE)
  @inferred InterpSplineSE3(TIMES, TUMBLE)
  velocity(s, t) = derivative(s, t; frame = :world)
  allocations(f::F, args...) where {F} = (f(args...); @allocated f(args...))
  for x in (b, s)
    @test (@inferred x(0.3)) isa SE3{Float64}
    @test (@inferred derivative(x, 0.3)) isa Twist3{Float64}
    @test (@inferred velocity(x, 0.3)) isa Twist3{Float64}
    @test allocations(x, 0.3) == 0
    @test allocations(derivative, x, 0.3) == 0
    @test allocations(velocity, x, 0.3) == 0
  end
  # other precisions
  wide = [SE3{BigFloat}(trnorm(big.(matrix(X)))) for X in TUMBLE]
  t = big(3) / 10
  for (x, y) in ((b, BSplineSE3(wide)), (s, InterpSplineSE3(big.(TIMES), wide)))
    @test y(t) isa SE3{BigFloat}
    @test matrix(y(t)) ≈ matrix(x(0.3))
    h = big"1e-20"
    X, Y = matrix(y(t - h)), matrix(y(t + h))
    @test derivative(y, t).S ≈ trlog(trinv(X) * Y; twist = true) / 2h rtol = 1e-35
  end
  narrow = SE3{Float32}.(TUMBLE)
  @test BSplineSE3(narrow)(0.3f0) isa SE3{Float32}
  @test InterpSplineSE3(Float32.(TIMES), narrow)(0.3f0) isa SE3{Float32}
  @test repr(s) == "InterpSplineSE3{Float64} with 5 control poses, 0.0 ≤ t ≤ 4.0"
  @test repr(b) == "BSplineSE3{Float64} with 5 control poses, 0.0 ≤ t ≤ 1.0"
  @test repr(SplineFit(TIMES, TUMBLE)) == "SplineFit{Float64} with 5 poses"
end
