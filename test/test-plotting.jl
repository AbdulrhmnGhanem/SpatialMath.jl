using LinearAlgebra: norm, normalize
using RecipesBase: RecipesBase
using SpatialMath
using SpatialMath.TransformsND: homtrans, skew
using Test

@testset "circle" begin
  p = circle()
  @test size(p) == (2, 50)
  @test p[:, 1] ≈ [1, 0]
  @test all(≈(1), norm.(eachcol(p)))

  p = circle((1, 2), 3; resolution = 4)
  @test p ≈ [4 1 -2 1; 2 5 2 -1]
  @test circle((1, 2), 3; resolution = 4, closed = true) ≈ hcat(p, p[:, 1])

  p = circle((1, 2, 5), 3; resolution = 4)
  @test p ≈ [4 1 -2 1; 2 5 2 -1; 5 5 5 5]

  @test eltype(circle((0.0f0, 0.0f0), 1.0f0)) == Float32
  @test norm(circle((0, 0), big(1.0))[:, 7]) ≈ 1 atol = 1e-70
  @test_throws DimensionMismatch circle((1, 2, 3, 4))
  @test_throws ArgumentError circle(; resolution = 2)
end

@testset "arc" begin
  p = arc((1, 2), 2, 0, π / 2; resolution = 3)
  @test p ≈ [3 1+√2 1; 2 2+√2 4]
  @test arc((1, 2), 2, 0, 90; resolution = 3, unit = :deg) ≈ p
  @test arc((1, 2), 2, π / 2, 0; resolution = 3) ≈ reverse(p; dims = 2)
  @test size(arc((0, 0), 1, 0, 1)) == (2, 50)
  @test_throws ArgumentError arc((0, 0), 1, 0, 1; unit = :grad)
  @test_throws ArgumentError arc((0, 0), 1, 0, 1; resolution = 1)
  @test_throws DimensionMismatch arc((0, 0, 0), 1, 0, 1)
end

@testset "box" begin
  p = [1 4 4 1; 2 2 6 6]
  @test box(; lbrt = (1, 2, 4, 6)) == p
  @test box(; lrbt = (1, 4, 2, 6)) == p
  @test box(; ltrb = (1, 6, 4, 2)) == p
  @test box(; lbwh = (1, 2, 3, 4)) == p
  @test box(; lb = (1, 2), rt = (4, 6)) == p
  @test box(; lt = (1, 6), rb = (4, 2)) == p
  @test box(; lb = (1, 2), wh = (3, 4)) == p
  @test box(; lt = (1, 6), wh = (3, 4)) == p
  @test box(; rb = (4, 2), wh = (3, 4)) == p
  @test box(; rt = (4, 6), wh = (3, 4)) == p
  @test box(; centre = (2.5, 4), wh = (3, 4)) == p
  @test box(; centre = (-2, -3), wh = 1) == [-2.5 -1.5 -1.5 -2.5; -3.5 -3.5 -2.5 -2.5]
  @test box(; lbrt = (1, 2, 4, 6), closed = true) == hcat(p, p[:, 1])
  # zero height is allowed, as in upstream's tests
  @test box(; ltrb = (1, 0, 2, 0)) == [1 2 2 1; 0 0 0 0]

  @test_throws ArgumentError box()
  @test_throws ArgumentError box(; lb = (1, 2))
  @test_throws ArgumentError box(; wh = (1, 2))
  @test_throws DomainError box(; lbrt = (4, 2, 1, 6))
  @test_throws DomainError box(; lbrt = (1, 6, 4, 2))
end

@testset "chi-squared radius" begin
  # sqrt(scipy.stats.chi2.ppf(p, N))
  for (p, r2, r3) in (
    (1e-6, 0.0014142139159266775, 0.015550256821070276),
    (0.05, 0.3202914122718576, 0.5931663491376357),
    (0.1987480430987992, 0.6657023786045062, 1.0),
    (0.5, 1.1774100225154749, 1.5381722544550522),
    (0.95, 2.447746830680816, 2.7954834829151074),
    (0.99, 3.0348542587702925, 3.3682141752187276),
  )
    @test SpatialMath._chi2_radius(2, p) ≈ r2 rtol = 1e-13
    @test SpatialMath._chi2_radius(3, p) ≈ r3 rtol = 1e-13
  end
  @test_throws DomainError SpatialMath._chi2_radius(2, 1)
  @test_throws DomainError SpatialMath._chi2_radius(3, 0)
end

@testset "ellipse" begin
  E = [2 0.5; 0.5 1]
  # computed with scipy's sqrtm
  @test ellipse(E, (1, 2); scale = 2, resolution = 3) ≈ [
    2.4780055394313925 -0.01452125066262266 0.5365157112312295
    1.6818586617171503 3.9900979751169867 0.3280433631658637
  ]
  @test ellipse(E, (1, 2); inverted = true, resolution = 3) ≈ [
    2.39847020486068 0.48300324311662435 0.11852655202269535
    2.2104307157164236 2.741418674892838 1.0481506093907391
  ]
  @test ellipse(E, (1, 2); scale = 2, confidence = 0.95, resolution = 3) ≈ [
    4.617783374871881 -1.4832911759677723 -0.1344921989041099
    1.2212705475096013 6.871256011336914 -2.0925265588465134
  ]

  # the points satisfy the equation of the ellipse
  @test all(x -> x' * E * x ≈ 9, eachcol(ellipse(E; scale = 3)))
  @test ellipse([1 0; 0 1]) ≈ circle(; resolution = 40)
  p = ellipse(E; closed = true)
  @test size(p) == (2, 41)
  @test p[:, 1] == p[:, end]

  # a singular covariance gives a line segment
  @test all(iszero, ellipse([4 0; 0 0]; inverted = true)[2, :])
  @test_throws DomainError ellipse([4 0; 0 0])
  @test_throws DomainError ellipse([1 0; 0 -1]; inverted = true)
  @test_throws DomainError ellipse([1 1; 0 1])
  @test_throws DomainError ellipse(E; confidence = 95)
  @test_throws DimensionMismatch ellipse([1 0 0; 0 1 0; 0 0 1])
end

@testset "sphere" begin
  X, Y, Z = sphere(2, (1, 2, 3); resolution = 9)
  @test size(X) == size(Y) == size(Z) == (9, 9)
  @test all(≈(4), @. (X - 1)^2 + (Y - 2)^2 + (Z - 3)^2)
  @test all(≈(5), Z[1, :])
  @test all(≈(1), Z[9, :])
  # sphere(0.3, (1, 2, 3), 4) in Python
  X, Y, Z = sphere(0.3, (1, 2, 3); resolution = 4)
  @test X[2, :] ≈
        [0.7401923788646685, 1.1299038105676658, 1.1299038105676658, 0.7401923788646685]
  @test Y[2, :] ≈ [2.0, 1.775, 2.225, 2.0]
  @test Z[:, 1] ≈ [3.3, 3.15, 2.85, 2.7]

  # the pose acts after the centre offset
  T = SE3([0.0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1])
  A = sphere(2, (1, 2, 3); resolution = 9)
  B = sphere(2, (1, 2, 3); resolution = 9, pose = T)
  @test B[1] ≈ 1 .- A[2]
  @test B[2] ≈ 2 .+ A[1]
  @test B[3] ≈ 3 .+ A[3]
  @test sphere(2, (1, 2, 3); resolution = 9, pose = SO3(rotation(T)))[1] ≈ -A[2]
  @test_throws DimensionMismatch sphere(1, (0, 0))
end

@testset "ellipsoid" begin
  E = [3 0.5 0.2; 0.5 2 0.1; 0.2 0.1 1]
  c = [1, 2, 3]
  points(S) = [collect(p) for p in zip(S...)]
  onsurface(S, s) = all(p -> (p - c)' * E * (p - c) ≈ s^2, points(S))
  S = ellipsoid(E, c; scale = 2, resolution = 10)
  @test size(S[1]) == (10, 10)
  @test onsurface(S, 2)
  @test onsurface(ellipsoid(E, c; scale = 2, confidence = 0.95), 2 * 2.7954834829151074)
  @test onsurface(ellipsoid(inv(E), c; inverted = true), 1)
  # the +z pole is the last column of scipy's sqrtm(inv(E))
  @test points(ellipsoid(E))[1] ≈
        [-0.03967482060978363, -0.02196883775989172, 1.006898375630695]
  @test all(ellipsoid([1 0 0; 0 1 0; 0 0 1]) .≈ sphere(; resolution = 40))
  T = SE3([0.0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1])
  @test ellipsoid(E, c; pose = T)[2] ≈ 2 .+ ellipsoid(E, c)[1]
  @test_throws DimensionMismatch ellipsoid([1 0; 0 1])
  @test_throws DomainError ellipsoid([1 0 0; 0 1 0; 0 0 0])
end

@testset "cylinder" begin
  X, Y, Z = cylinder(0.2, (-0.2, 0.2), (0.5, 0.6, 1); resolution = 7)
  @test size(X) == (2, 7)
  @test all(≈(0.2), @. hypot(X - 0.5, Y - 0.6))
  @test all(≈(0.8), Z[1, :])
  @test all(≈(1.2), Z[2, :])
  @test X[:, 1] ≈ X[:, end]
  @test Y[:, 1] ≈ Y[:, end]

  X, Y, Z = cylinder(1, 3; ends = true)
  @test Z == repeat([0, 0, 3, 3], 1, 50)
  @test all(iszero, X[[1, 4], :])
  @test hypot.(X[2, :], Y[2, :]) ≈ ones(50)

  @test cylinder(1, 3; pose = SO3([1.0 0 0; 0 0 -1; 0 1 0]))[2] == -Z[2:3, :]
end

@testset "cone" begin
  X, Y, Z = cone(0.2, 0.3, (0.5, 0.6, 1); resolution = 7)
  @test X[1, :] == fill(0.5, 7)
  @test Y[1, :] == fill(0.6, 7)
  @test Z ≈ repeat([1, 1.3], 1, 7)
  @test hypot.(X[2, :] .- 0.5, Y[2, :] .- 0.6) ≈ fill(0.2, 7)

  # flipping keeps the cone between the same two heights
  X, Y, Z = cone(0.2, 0.3, (0.5, 0.6, 1); resolution = 7, flip = true, ends = true)
  @test Z ≈ repeat([1.3, 1, 1], 1, 7)
  @test X[3, :] == fill(0.5, 7)
end

@testset "cuboid" begin
  p = cuboid((2, 4, 6), (1, 2, 3))
  @test p == [0 0 0 0 2 2 2 2; 0 0 4 4 0 0 4 4; 0 6 0 6 0 6 0 6]
  T = SE3([0.0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1])
  @test cuboid((2, 4, 6), (1, 2, 3); pose = T) == homtrans(matrix(T), p)
  @test cuboid() == cuboid((1, 1, 1))

  # every edge is parallel to an axis, and each vertex is on 3 edges and 3 faces
  @test length(CUBOID_EDGES) == 12
  @test all(((i, j),) -> count(!iszero, p[:, i] - p[:, j]) == 1, CUBOID_EDGES)
  @test all(v -> count(e -> v in e, CUBOID_EDGES) == 3, 1:8)
  @test length(CUBOID_FACES) == 6
  @test all(v -> count(f -> v in f, CUBOID_FACES) == 3, 1:8)
  for f in CUBOID_FACES, k = 1:4
    e = (f[k], f[mod1(k + 1, 4)])
    @test e in CUBOID_EDGES || reverse(e) in CUBOID_EDGES
  end
end

@testset "frame axes" begin
  T = SE3([0.0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1])
  f = frame_axes(T)
  @test f.origin == [1, 2, 3]
  @test f.tips == [1 0 1; 3 2 2; 3 3 4]
  @test frame_axes(T; length = (2, 3, 4)).tips == [1 -2 1; 4 2 2; 3 3 7]
  @test frame_axes(SO3(rotation(T)); length = 2) ==
        (; origin = zeros(3), tips = 2 * rotation(T))

  T = SE2([0.0 -1 1; 1 0 2; 0 0 1])
  @test frame_axes(T; length = 2) == (; origin = [1, 2], tips = [1 -1; 4 2])
  @test frame_axes(SO2(rotation(T))).tips == rotation(T)
  @test_throws DimensionMismatch frame_axes(T; length = (1, 2, 3))
  @test @inferred(frame_axes(T)) isa NamedTuple
end

@testset "pose sequence" begin
  rot2(θ) = [cos(θ) -sin(θ); sin(θ) cos(θ)]
  rotz(θ) = [cos(θ) -sin(θ) 0; sin(θ) cos(θ) 0; 0 0 1]
  rotx(θ) = [1 0 0; 0 cos(θ) -sin(θ); 0 sin(θ) cos(θ)]
  T0 = SE3(
    [
      0.9362933635841992 -0.2750958473182437 0.21835066314633444 1
      0.28962947762551555 0.9564250858492325 -0.03695701352462508 2
      -0.19866933079506122 0.09784339500725571 0.975170327201816 3
      0 0 0 1
    ],
  )
  T1 = SE3(
    [
      -0.3182866566962369 -0.26570625318624524 -0.9099965885578137 -1
      0.6954690328255115 -0.7177665845852386 -0.03367423991108592 0
      -0.644217687237691 -0.6435925085569042 0.41324599741504076 5
      0 0 0 1
    ],
  )
  Ts = pose_sequence(T0, T1; n = 5)
  @test Ts isa Vector{SE3{Float64}}
  @test length(Ts) == 5
  @test matrix(Ts[1]) ≈ matrix(T0)
  @test matrix(Ts[5]) ≈ matrix(T1)
  # trinterp(T0, T1, 0.25) in Python
  @test matrix(Ts[2]) ≈ [
    0.7295868785955243 -0.6816013017529163 -0.05588069460886843 0.5
    0.6710491155495106 0.6977374936510208 0.25070994091541615 1.5
    -0.1318941662904744 -0.22041337391892024 0.9664480707706022 3.5
    0 0 0 1
  ]

  # from the identity, for each type
  @test rotation.(pose_sequence(SO2(rot2(1)); n = 3)) ≈ rot2.([0, 0.5, 1])
  @test rotation.(pose_sequence(SO3(rotx(1)); n = 3)) ≈ rotx.([0, 0.5, 1])
  Ts = pose_sequence(SE2([rot2(-1) [2, 4]; 0 0 1]); n = 3)
  @test rotation.(Ts) ≈ rot2.([0, -0.5, -1])
  @test translation.(Ts) == [[0, 0], [1, 2], [2, 4]]
  @test length(pose_sequence(SO2(rot2(1)))) == 100

  # the shorter way round
  @test rotation(pose_sequence(SO2(rot2(3)), SO2(rot2(-3)); n = 3)[2]) ≈ rot2(π)
  @test rotation(pose_sequence(SO3(rotz(3)), SO3(rotz(-3)); n = 3)[2]) ≈ rotz(π)

  # no rotation, tiny rotations, and half turns about all kinds of axes
  X = SO3(rotx(0.3))
  @test all(R -> R ≈ rotation(X), rotation.(pose_sequence(X, X; n = 4)))
  @test rotation(pose_sequence(SO3(rotx(1e-9)); n = 3)[2])[3, 2] ≈ 5e-10
  @testset "angle $θ about $u" for θ in (π, π - 1e-9, 2.5),
    u in normalize.([[1, 0, 0], [0, 1, 0], [0, 0, 1], [1, 2, 3], [-3, 1, 0], [1, -1, 1]])

    K = skew(u)
    turn(θ) = [1 0 0; 0 1 0; 0 0 1] + sin(θ) * K + (1 - cos(θ)) * K^2
    Rs = rotation.(pose_sequence(SO3(turn(θ)); n = 3))
    @test Rs[3] ≈ turn(θ)
    @test Rs[2] ≈ turn(θ / 2) || (θ == π && Rs[2] ≈ turn(-θ / 2))
  end

  # mixed number types are promoted, mixed kinds of pose are an error
  a = SO2(Float32[1 0; 0 1])
  @test pose_sequence(a; n = 2) isa Vector{SO2{Float32}}
  @test pose_sequence(a, SO2(rot2(1)); n = 2) isa Vector{SO2{Float64}}
  @test_throws ArgumentError pose_sequence(a, SO3(rotx(1)))
  @test_throws ArgumentError pose_sequence(a; n = 1)
end

@testset "expand dims" begin
  @test expand_dims(3) == [-3, 3, -3, 3]
  @test expand_dims(-3) == [-3, 3, -3, 3]
  @test expand_dims([3]) == [-3, 3, -3, 3]
  @test expand_dims([1, 2]) == [1, 2, 1, 2]
  @test expand_dims([2, 1]) == [2, 1, 2, 1]
  @test expand_dims((1, 2, 3, 4)) == [1, 2, 3, 4]
  @test expand_dims(0, 3) == zeros(6)
  @test expand_dims(-3, 3) == [-3, 3, -3, 3, -3, 3]
  @test expand_dims([1, 2], 3) == [1, 2, 1, 2, 1, 2]
  @test expand_dims(1:6, 3) == 1:6
  @test_throws DimensionMismatch expand_dims([1, 2, 3])
  @test_throws DimensionMismatch expand_dims([1, 2, 3, 4], 3)
  @test_throws ArgumentError expand_dims(3, 4)
end

# Only the output of the recipes is tested. Rendering it needs Plots.jl, which is not a
# test dependency.
@testset "recipes" begin
  # Plots.jl defines this to say which attributes it knows; it drops the others.
  RecipesBase.is_key_supported(k::Symbol) = !startswith(string(k), "pose")

  # Apply recipes until no poses are left, as Plots.jl does.
  function series(args...; kw...)
    out = RecipesBase.RecipeData[]
    for r in RecipesBase.apply_recipe(Dict{Symbol,Any}(kw), args...)
      posed = any(a -> a isa Union{AbstractPose,AbstractVector{<:AbstractPose}}, r.args)
      append!(out, posed ? series(r.args...; r.plotattributes...) : [r])
    end
    return out
  end
  attr(s, k) = s.plotattributes[k]
  T3 = SE3([0.0 -1 0 1; 1 0 0 2; 0 0 1 3; 0 0 0 1])
  T2 = SE2([0.0 -1 1; 1 0 2; 0 0 1])

  @testset "SE3" begin
    s = series(T3)
    @test length(s) == 5
    @test attr.(s, :seriestype) == [:path3d, :path3d, :path3d, :scatter3d, :scatter3d]
    @test attr.(s[1:3], :linecolor) == [:red, :green, :blue]
    @test all(attr.(s[1:3], :arrow))
    @test all(isequal.(s[1].args, ([1, 1, NaN], [2, 3, NaN], [3, 3, NaN])))
    @test all(isequal.(s[2].args, ([1, 0, NaN], [2, 2, NaN], [3, 3, NaN])))
    # invisible padding series keeps annotations inside auto axis limits
    @test attr(s[4], :primary) == false
    @test attr(s[4], :markersize) == 0
    @test attr(s[4], :markeralpha) == 0
    @test maximum(s[4].args[2]) ≈ 3.25
    @test minimum(s[4].args[1]) ≈ -0.25
    @test maximum(s[4].args[3]) ≈ 4.25
    @test s[5].args == ([1], [2], [3])
    @test attr(s[5], :projection) == "3d"
    @test [a[4] for a in attr(s[5], :annotations)] == [("X", :red), ("Y", :green), ("Z", :blue)]
    @test collect(attr(s[5], :annotations)[1][1:3]) ≈ [1, 3.15, 3]
    # annotations are on the last series only, and our own options are used up
    @test !any(r -> haskey(r.plotattributes, :annotations), s[1:4])
    @test !any(k -> startswith(string(k), "pose"), keys(s[5].plotattributes))
  end

  @testset "SE2, SO2 and SO3" begin
    s = series(T2)
    @test attr.(s, :seriestype) == [:path, :path, :scatter, :scatter]
    @test all(isequal.(s[2].args, ([1, 0, NaN], [2, 2, NaN])))
    @test !haskey(s[4].plotattributes, :projection)
    s = series(SO2(rotation(T2)))
    @test all(isequal.(s[1].args, ([0, 0, NaN], [0, 1, NaN])))
    s = series(SO3(rotation(T3)))
    @test s[5].args == ([0], [0], [0])
  end

  @testset "options" begin
    s = series(T2; posename = "A", poselength = 2, posecolors = (:cyan, :black))
    @test attr.(s[1:2], :linecolor) == [:cyan, :black]
    @test all(isequal.(s[1].args, ([1, 1, NaN], [2, 4, NaN])))
    a = attr(s[4], :annotations)
    @test last.(a) == ["{A}", ("X_A", :cyan), ("Y_A", :black)]
    @test collect(a[1][1:2]) ≈ [1.2, 1.8]
    # padding covers both the frame name and the axis labels
    @test s[3].args[1][1] ≈ 1.4
    @test s[3].args[2][1] ≈ 1.6
    @test maximum(s[3].args[2]) ≈ 4.5
    @test minimum(s[3].args[1]) ≈ -1.5

    s = series(T2; poselabels = ("N", "E"), arrow = false, posedims = 5)
    @test length(s) == 3 # posedims suppresses the padding series
    @test last.(attr(s[3], :annotations)) == [("N", :red), ("E", :green)]
    @test !attr(s[1], :arrow)
    @test attr(s[1], :xlims) == attr(s[3], :ylims) == (-5, 5)
    @test length(series(T2; poselabels = false)) == 3
    @test !haskey(series(T2; poselabels = false)[3].plotattributes, :annotations)
    @test length(attr(series(T2; annotations = (0, 0, "hi"))[4], :annotations)) == 3
    @test_throws DimensionMismatch series(T2; poselabels = ("N",))
  end

  @testset "trajectories" begin
    Ts = pose_sequence(T3; n = 5)
    s = series(Ts; posestep = 2, linecolor = :orange, label = "path")
    @test length(s) == 5
    @test s[1].args ==
          ([0, 0.25, 0.5, 0.75, 1], [0, 0.5, 1, 1.5, 2], [0, 0.75, 1.5, 2.25, 3])
    @test attr(s[1], :linecolor) == :orange
    @test attr.(s, :label) == ["path", "", "", "", ""]
    @test attr(s[2], :linecolor) == :red
    @test length(s[2].args[1]) == 9
    @test s[5].args == ([0, 0.5, 1], [0, 1, 2], [0, 1.5, 3])
    @test !haskey(s[5].plotattributes, :annotations)

    s = series([T2, T2]; posename = ["A", "B"])
    @test length(s) == 5
    @test attr(s[4], :primary) == false
    @test last.(attr(s[5], :annotations)) == ["{A}", "{B}"]
    @test_throws DimensionMismatch series([T2, T2]; posename = ["A"])

    # orientations share one origin, so there is no path to draw
    @test length(series(pose_sequence(SO3(rotation(T3)); n = 5))) == 4
  end
end
