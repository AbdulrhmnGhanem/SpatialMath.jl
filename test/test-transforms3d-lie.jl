module TestTransforms3DLie

using LinearAlgebra: LinearAlgebra, I, cross, det, dot, norm, normalize
using StaticArrays: SA, SMatrix, SVector
using SpatialMath.Transforms3D
using SpatialMath.TransformsND
using Test

# Rotations built here, independently of the functions under test
Rx(a) = [1 0 0; 0 cos(a) -sin(a); 0 sin(a) cos(a)]
Ry(a) = [cos(a) 0 sin(a); 0 1 0; -sin(a) 0 cos(a)]
Rz(a) = [cos(a) -sin(a) 0; sin(a) cos(a) 0; 0 0 1]
hom(R, t = zeros(3)) = [R t; 0 0 0 1]
rpy(g, order) =
  order === :zyx ? Rz(g[3]) * Ry(g[2]) * Rx(g[1]) :
  order === :xyz ? Rx(g[3]) * Ry(g[2]) * Rz(g[1]) : Ry(g[3]) * Rx(g[2]) * Rz(g[1])
eul(g) = Rz(g[1]) * Ry(g[2]) * Rz(g[3])
maxerr(A, B) = maximum(abs, A - B)

# Minimal forward-mode dual number, to test derivatives without another dependency
struct Dual <: Real
  v::Float64
  d::Float64
end
Dual(x::Real) = Dual(x, 0)
Dual(x::Dual) = x
Base.promote_rule(::Type{Dual}, ::Type{<:Real}) = Dual
Base.float(x::Dual) = x
Base.eps(::Type{Dual}) = eps(Float64)
for op in (:<, :<=, :isless, :(==))
  @eval Base.$op(a::Dual, b::Dual) = $op(a.v, b.v)
end
Base.:+(a::Dual, b::Dual) = Dual(a.v + b.v, a.d + b.d)
Base.:-(a::Dual, b::Dual) = Dual(a.v - b.v, a.d - b.d)
Base.:-(a::Dual) = Dual(-a.v, -a.d)
Base.:*(a::Dual, b::Dual) = Dual(a.v * b.v, a.d * b.v + a.v * b.d)
Base.:/(a::Dual, b::Dual) = Dual(a.v / b.v, (a.d - a.v / b.v * b.d) / b.v)
Base.isfinite(a::Dual) = isfinite(a.v)
Base.abs(a::Dual) = signbit(a.v) ? -a : a
Base.abs2(a::Dual) = a * a
Base.sqrt(a::Dual) = Dual(sqrt(a.v), a.d / (2 * sqrt(a.v)))
Base.sin(a::Dual) = Dual(sin(a.v), cos(a.v) * a.d)
Base.cos(a::Dual) = Dual(cos(a.v), -sin(a.v) * a.d)
Base.cot(a::Dual) = Dual(cot(a.v), -csc(a.v)^2 * a.d)
Base.atan(a::Dual, b::Dual) =
  Dual(atan(a.v, b.v), (a.d * b.v - a.v * b.d) / (a.v^2 + b.v^2))
"Value and derivative of f at x in the direction d"
function jvp(f, x, d)
  y = f(Dual.(float.(x), d))
  return map(e -> Dual(e).v, y), map(e -> Dual(e).d, y)
end

const AXES = [
  SA[1.0, 0, 0],
  SA[0, 1.0, 0],
  SA[0, 0, 1.0],
  SA[-1.0, 0, 0],
  SA[0, 0, -1.0],
  normalize(SA[1.0, 2, 3]),
  normalize(SA[-3.0, 0.1, 2]),
  normalize(SA[1.0, -1, 0]),
  normalize(SA[-1.0, -1, -1]),
  normalize(SA[1e-5, 1, -1e-3]),
]
const ANGLES = [
  1e-300,
  1e-160,
  1e-12,
  1e-10,
  1e-8,
  1e-7,
  1e-4,
  0.01,
  0.5,
  1,
  1.5,
  π / 2,
  1.6,
  1.9999,
  2,
  2.0001,
  2.5,
  3,
  3.14,
  π - 1e-4,
  π - 1e-7,
  π - 1e-9,
  π - 1e-12,
]

@testset "rodrigues" begin
  @test rodrigues([0, 0, 0]) == I
  @test rodrigues([0, 0, 0], 0.3) == I
  @test rodrigues((0, 1, 0), 0.3) ≈ Ry(0.3) atol = 1e-15
  @test rodrigues([0.3, 0, 0]) ≈ Rx(0.3) atol = 1e-15
  @test rodrigues(SA[0, 0, -2.5]) ≈ Rz(-2.5) atol = 1e-15
  # still a rotation if w is not a unit vector
  @test rodrigues([2, 0, 0], 0.5) ≈ Rx(1) atol = 1e-15
  @test_throws DimensionMismatch rodrigues([1, 2])
  @test rodrigues([1.0f0, 0, 0]) isa SMatrix{3,3,Float32}

  for u in AXES, θ in ANGLES
    w = u * θ
    R = rodrigues(w)
    @test maxerr(R, exp(Matrix(skew(w)))) < 4e-15
    @test isR(R)
  end
  # first-order term survives at tiny angles
  @test rodrigues([1e-10, 0, 0])[3, 2] == 1e-10
end

"Exponential by Taylor series in BigFloat with scaling and squaring"
function bigexp(A)
  X = big.(Matrix(A)) / 2^10
  E = term = one(X)
  for k = 1:40
    term = term * X / k
    E = E + term
  end
  for _ = 1:10
    E = E * E
  end
  return E
end

@testset "trexp" begin
  @test trexp(skew([0.5, 0, 0])) ≈ Rx(0.5) atol = 1e-15
  @test trexp(skew([0, 0.5, 0])) ≈ Ry(0.5) atol = 1e-15
  @test trexp(skew([0, 0, 0.5])) ≈ Rz(0.5) atol = 1e-15
  @test trexp(zeros(3)) == I
  @test trexp(zeros(6)) == I
  @test trexp(zeros(4, 4)) == I
  @test trexp([1, 2, 3, 0, 0, 0]) == hom(I(3), [1, 2, 3])

  # Python reference
  tw = [1, -2, 3, 0.4, -0.5, 1.6]
  expT = SA[
    -0.08992162219536426 -0.9952036251090564 -0.03852072729773906 1.5890208719146197
    0.8400546397431683 -0.055013100488039424 -0.5397052538383044 -1.4370367755958455
    0.5349974804685812 -0.0808906876252482 0.8409722899999647 3.0286707896476432
    0.0 0.0 0.0 1.0
  ]
  @test trexp(tw) ≈ expT atol = 1e-14
  @test trexp(skewa(tw)) ≈ expT atol = 1e-14
  @test trexp(tw[4:6]) ≈ expT[1:3, 1:3] atol = 1e-14
  expθ = SA[
    0.7909708331417675 -0.3772211664439025 0.48173574987301876 0.8691679446464096
    0.48173574987301876 0.8693567707136047 -0.11022464565011411 1.3464062014336333
    -0.3772211664439025 0.3192538125083465 0.8693567707136047 2.0690098262431613
    0.0 0.0 0.0 1.0
  ]
  S = [1, 2, 3, 1 / 3, 2 / 3, 2 / 3]
  @test trexp(S, 0.7) ≈ expθ atol = 1e-14
  @test trexp(skewa(S), 0.7) ≈ expθ atol = 1e-14
  @test trexp(S[4:6], 0.7) ≈ expθ[1:3, 1:3] atol = 1e-14
  @test trexp([0, 1, 0, 0, 0, 0], 2.5) == hom(I(3), [0, 2.5, 0])
  @test trexp(S, 0) == I

  for u in AXES, θ in [ANGLES; 4; 6; 2π; 10]
    ξ = vcat(SA[1.0, -2, 0.5], u * θ)
    E = bigexp(skewa(ξ))
    @test maxerr(trexp(ξ), E) < 1e-14
    @test maxerr(trexp(ξ), exp(Matrix(skewa(ξ)))) < 5e-14
    @test maxerr(trexp(big.(ξ)), E) < 1e-60
  end

  @test_throws DomainError trexp([2, 0, 0], 0.5)
  @test_throws DomainError trexp([1, 0, 0, 2, 0, 0], 0.5)
  @test_throws DomainError trexp([2, 0, 0, 0, 0, 0], 0.5)
  @test_throws DomainError trexp(ones(3, 3))
  @test_throws DomainError trexp(ones(4, 4))
  @test trexp(skew([0.5, 0, 0]) + 0.1I; check = false) ≈ Rx(0.5) atol = 1e-15
  @test_throws DimensionMismatch trexp(ones(5))
  @test_throws DimensionMismatch trexp(zeros(2, 2))
  @test trexp(skewa(Float32.(tw))) isa SMatrix{4,4,Float32}
  @test (@inferred trexp(SVector{6}(tw))) isa SMatrix{4,4,Float64}

  # derivative at zero is the generator
  for k = 1:6
    d = [Float64(i == k) for i = 1:6]
    @test jvp(trexp, zeros(6), d) == (one(SMatrix{4,4}), skewa(d))
  end
  for ξ in ([1, 2, 3, 1e-9, 0, 2e-9], tw, [1, 2, 3, 2, 1, -1.5]), k = 1:6
    d, h = [Float64(i == k) for i = 1:6], big"1e-20"
    fd = (trexp(big.(ξ) + h * d) - trexp(big.(ξ) - h * d)) / 2h
    @test maxerr(last(jvp(trexp, ξ, d)), fd) < 1e-14
  end
end

@testset "trlog" begin
  @test trlog(I(3)) == zeros(3, 3)
  @test trlog(I(3); twist = true) == zeros(3)
  @test trlog(I(4)) == zeros(4, 4)
  for (R, k) in ((Rx, 1), (Ry, 2), (Rz, 3))
    w = [0.5 * (i == k) for i = 1:3]
    @test trlog(R(0.5)) ≈ skew(w) atol = 1e-15
    @test trlog(R(0.5); twist = true) ≈ w atol = 1e-15
  end
  R = rpy((0.1, 0.2, 0.3), :zyx)
  @test trlog(R) ≈ log(R) atol = 1e-14
  T = hom(R, [1, 2, 3])
  @test trlog(T) ≈ log(T) atol = 1e-14
  @test trlog(hom(I(3), [1, 2, 3]); twist = true) == [1, 2, 3, 0, 0, 0]

  # Python reference
  T1 = SA[
    -0.6127484352439201 0.18849717789168646 -0.7674686762552576 -4.0
    0.4577367437253077 -0.7069973730606081 -0.5391027619379737 5.0
    -0.644217687237691 -0.681632986593423 0.34692944965489897 0.5
    0.0 0.0 0.0 1.0
  ]
  logT1 = SA[
    5.78082935823426,
    5.081506987338815,
    5.715093919051908,
    -1.2909644306438757,
    -1.116343170355581,
    2.438631550981116,
  ]
  @test trlog(T1; twist = true) ≈ logT1 atol = 1e-13
  @test trlog(T1[1:3, 1:3]; twist = true) ≈ logT1[4:6] atol = 1e-13
  @test trlog(T1) ≈ skewa(logT1) atol = 1e-13

  # Accuracy at all angles. The input is the correctly rounded exponential.
  for u in AXES, θ in ANGLES
    ξ = vcat(SA[1.0, -2, 0.5], u * θ)
    T = SMatrix{4,4,Float64}(trexp(big.(ξ)))
    @test maxerr(trlog(T; twist = true), ξ) < 1e-14
    w = trlog(T[SA[1, 2, 3], SA[1, 2, 3]]; twist = true)
    @test maxerr(w, u * θ) < 3e-15
    θ < 0.1 && @test maxerr(w, u * θ) ≤ 1e-14 * θ
    @test maxerr(trlog(trexp(big.(ξ)); twist = true), ξ) < 1e-60
  end

  # exactly π: the axis is defined up to sign, largest component positive
  for u in AXES
    R = 2 * u * u' - I
    w = trlog(R; twist = true)
    @test norm(w) ≈ π atol = 1e-15
    @test w[argmax(abs.(w))] > 0
    @test min(maxerr(w, u * π), maxerr(w, -u * π)) < 3e-15
    @test maxerr(trexp(w), R) < 4e-15
    T = trexp(vcat(SA[1.0, 2, 3], w))
    @test maxerr(trexp(trlog(T)), T) < 1e-14
  end
  @test trlog(Rx(-π); twist = true) ≈ [π, 0, 0] atol = 1e-15
  # tiny angles survive, which they do not in the Python version
  for θ in (1e-7, 1e-8, 1e-9, 1e-15), (k, R) in enumerate((Rx, Ry, Rz))
    @test trlog(R(θ); twist = true) ≈ [θ * (i == k) for i = 1:3] rtol = 1e-15
  end
  @test trlog([-1 0 0; 0 -1 0; 0 0 1]; twist = true) == [0, 0, π]

  @test_throws DomainError trlog(ones(3, 3))
  @test_throws DomainError trlog(R * 1.0001)
  @test_throws DomainError trlog([R ones(3); 0 0 1 1])
  @test trlog(R * (1 + 1e-9); check = false) ≈ trlog(R) atol = 1e-8
  @test_throws DimensionMismatch trlog(zeros(2, 2))
  @test trlog(rodrigues(SA[0.1f0, 0.2f0, 0.3f0])) isa SMatrix{3,3,Float32}

  # log ∘ exp has the identity as derivative, including at zero
  for ξ in (
      zeros(6),
      [1, 2, 3, 1e-9, 0, 0],
      [1, 2, 3, 1e-4, 0, 1e-4],
      [1, 2, 3, 0.5, 0.6, -0.7],
      [1, 2, 3, 2, 1, -1.5],
      [1, 2, 3, 0, 0, π],
    ),
    k = 1:6

    d = [Float64(i == k) for i = 1:6]
    @test maxerr(last(jvp(x -> trlog(trexp(x); check = false, twist = true), ξ, d)), d) <
          2e-14
  end

  T = trexp(SA[1.0, 2, 3, 0.1, 0.2, 0.3])
  f(T) = trlog(T; twist = true)
  g(T) = trlog(T)
  @test (@inferred f(T)) isa SVector{6,Float64}
  @test (@inferred g(T)) isa SMatrix{4,4,Float64}
  allocs(f, x) = @allocated f(x)
  for h in (f, g, trexp ∘ f)
    allocs(h, T)
    @test allocs(h, T) == 0
  end
end

@testset "angvec2r, angvec2tr" begin
  for a in (0, π / 4, -π / 4, π), (k, R) in enumerate((Rx, Ry, Rz))
    v = [i == k for i = 1:3]
    @test angvec2r(a, v) ≈ R(a) atol = 1e-15
    @test angvec2r(a, 5v) ≈ R(a) atol = 1e-15
    @test angvec2tr(a, v) ≈ hom(R(a)) atol = 1e-15
    @test angvec2tr(rad2deg(a), v; unit = :deg) ≈ hom(R(a)) atol = 1e-15
  end
  # Python reference
  @test angvec2r(40, [1, 2, 3]; unit = :deg) ≈ [
    0.7827555543247653 -0.4819544221406551 0.3937177633188482
    0.5487988669638042 0.8328888879421271 -0.07152554761601948
    -0.2934510960841245 0.2720588820854669 0.9164444439710635
  ] atol = 1e-15
  @test angvec2r(1e-10, [2, 0, 0])[3, 2] == 1e-10
  @test angvec2r(0, [0, 0, 0]) == I
  @test angvec2r(0, [0, 0, 0]; unit = :deg) == I
  @test angvec2tr(0, [0, 0, 0]) == I
  @test_throws DomainError angvec2r(0.5, [0, 0, 0])
  @test_throws DomainError angvec2r(90, [0, 0, 0]; unit = :deg)
  @test_throws DomainError angvec2tr(0.5, [0, 0, 0])
  @test_throws ArgumentError angvec2r(0.5, [1, 0, 0]; unit = :grad)
  @test_throws DimensionMismatch angvec2r(0.5, [1, 0])
  @test last(jvp(t -> angvec2r(t[1], [0, 0, 2]), [0], [1])) == skew([0, 0, 1])
end

@testset "exp2r, exp2tr" begin
  for a in (0, π / 4, -π / 4), (k, R) in enumerate((Rx, Ry, Rz))
    w = [a * (i == k) for i = 1:3]
    @test exp2r(w) ≈ R(a) atol = 1e-15
    @test exp2tr(w) ≈ hom(R(a)) atol = 1e-15
  end
  @test_throws DimensionMismatch exp2r([1, 2])
end

@testset "tr2angvec" begin
  @test tr2angvec(I(3)) == (0, [0, 0, 0])
  @test tr2angvec(I(4)) == (0, [0, 0, 0])
  for (k, R) in enumerate((Rx, Ry, Rz)), a in (1e-10, 1.51, π / 2, π - 1e-9, π)
    for T in (R(a), hom(R(a), [1, 2, 3]))
      θ, v = tr2angvec(T; check = true)
      @test θ ≈ a rtol = 1e-15
      @test v ≈ [i == k for i = 1:3] atol = 1e-15
    end
  end
  θ, v = tr2angvec(Ry(π / 2); unit = :deg)
  @test θ ≈ 90
  @test v ≈ [0, 1, 0]
  bad = Ry(1.51) .+ 1e-8
  @test_throws DomainError tr2angvec(bad; check = true)
  θ, v = tr2angvec(bad)
  @test θ ≈ 1.51 atol = 1e-7
  @test v ≈ [0, 1, 0] atol = 1e-7
  # negative angle about v is a positive one about -v
  θ, v = tr2angvec(angvec2r(-0.4, [1, 2, 3]))
  @test θ ≈ 0.4
  @test v ≈ -normalize([1, 2, 3])
  @test_throws ArgumentError tr2angvec(I(3); unit = :grad)
  @test_throws DimensionMismatch tr2angvec(I(2))
end

@testset "trnorm, trinv" begin
  R1 = rpy((-1.1, 0.7, 2.5), :zyx)
  Rr = round.(R1; digits = 3)
  @test !isR(Rr)
  R = trnorm(Rr)
  @test isR(R)
  # Python reference
  @test R ≈ [
    -0.6130693397453257 0.18814136132550896 -0.7672996890542929
    0.4579643281453018 -0.706767712831052 -0.5392106028686622
    -0.6437504631537384 -0.6819693748682181 0.34713558292286784
  ] atol = 1e-15
  @test trnorm(hom(Rr, [3, 4, 5])) == hom(R, [3, 4, 5])
  @test trnorm(R1) ≈ R1 atol = 1e-15
  # far from orthogonal
  Rb = [0.9 0 0; 0.2 0.6 0.3; 0.1 0.2 0.4]'
  Rn = trnorm(Rb)
  @test isR(Rn)
  @test det(Rn) ≈ 1 atol = 1e-14
  @test Rn[:, 3] ≈ normalize(Rb[:, 3]) atol = 1e-15
  @test trnorm(hom(Rb, [1, 2, 3])) == hom(Rn, [1, 2, 3])
  @test_throws DomainError trnorm(zeros(3, 3))
  @test_throws DimensionMismatch trnorm(I(2))

  @test trinv(I(4)) == I
  for T in (hom(Rx(0.3)), hom(I(3), [1, 2, 3]), hom(R1, [-4, 5, 0.5]))
    @test trinv(T) * T ≈ I atol = 1e-14
    @test trinv(T) ≈ inv(T) atol = 1e-14
  end
  @test_throws DimensionMismatch trinv(I(3))
end

@testset "trinterp" begin
  R0, R1 = Rx(-0.3), Rx(0.3)
  pairs = [
    (R0, R1),
    (hom(R0), hom(R1)),
    (hom(I(3), -[1, 2, 3]), hom(I(3), [1, 2, 3])),
    (hom(R0, -[1, 2, 3]), hom(R1, [1, 2, 3])),
  ]
  for (A, B) in pairs
    @test trinterp(A, B, 0) ≈ A atol = 1e-15
    @test trinterp(A, B, 1) ≈ B atol = 1e-15
    @test trinterp(A, B, 0.5) ≈ I atol = 1e-15
  end
  for f in (identity, hom)
    @test trinterp(nothing, f(R1), 0) == I
    @test trinterp(nothing, f(R1), 1) ≈ f(R1) atol = 1e-15
    @test trinterp(nothing, f(R1), 0.5) ≈ f(Rx(0.15)) atol = 1e-15
  end

  # Python reference
  T0 = hom(rpy((0.1, 0.2, 0.3), :zyx), [1, 2, 3])
  T1 = hom(rpy((-1.1, 0.7, 2.5), :zyx), [-4, 5, 0.5])
  @test trinterp(T0, T1, 0.3) ≈ [
    0.5598371958655776 -0.7876370290935403 -0.25731347521276177 -0.5
    0.8282164571388823 0.5224314307278073 0.2027878209163813 2.9
    -0.025294549801984145 -0.326639419832325 0.944810496957944 2.25
    0.0 0.0 0.0 1.0
  ] atol = 1e-14
  @test trinterp(nothing, T1, 0.3) ≈ [
    0.6972534805321536 -0.5775118154745879 -0.4246383012318169 -1.2
    0.698823401495139 0.6795609890908407 0.2232548221845207 1.5
    0.15963532631770905 -0.4524123838856799 0.8774050361710461 0.15
    0.0 0.0 0.0 1.0
  ] atol = 1e-14

  # long way around, with the same quaternion signs as the Python reference
  A = angvec2r(0.4, [-1, 0.2, 0.1])
  B = angvec2r(2.6, [-1, -0.3, 0.2])
  @test trinterp(A, B, 0.3) ≈ [
    0.9770076836288039 -0.07466581298349308 -0.19970228466843648
    0.20920893972041538 0.5162238358433182 0.830508621778408
    0.041080477983329394 -0.8531928080327008 0.5199754096588955
  ] atol = 1e-14
  @test trinterp(A, B, 0.3; shortest = false) ≈ [
    0.8912832771228252 0.3216727105031323 0.31959472342134404
    -0.014610944927525155 0.7248187804174147 -0.6887846222459795
    -0.4532114740488398 0.609232634444167 0.6507188001884516
  ] atol = 1e-14
  @test trinterp(nothing, B, 0.3; shortest = false) ≈ [
    0.9366306497804203 0.3143332912800594 0.15465318582219062
    -0.021859367189691586 0.49304519824336257 -0.8697290385834142
    -0.34963580188243587 0.8112342537653405 0.46867237123583183
  ] atol = 1e-14
  for shortest in (true, false)
    @test trinterp(A, B, 0; shortest) ≈ A atol = 1e-14
    @test trinterp(A, B, 1; shortest) ≈ B atol = 1e-14
    @test trinterp(B, B, 0.3; shortest) ≈ B atol = 1e-14
  end
  # exactly π apart
  T0, T1 = hom(I(3), [1, 2, 3]), hom(Rx(π), [-1, -2, -3])
  for (s, T) in ((0, T0), (0.5, hom(Rx(π / 2))), (1, T1))
    @test trinterp(T0, T1, s) ≈ T atol = 1e-15
  end
  T1 = hom(Rx(π), [2, 4, 6])
  for (s, T) in ((0, I(4)), (0.5, hom(Rx(π / 2), [1, 2, 3])), (1, T1))
    @test trinterp(I(4), T1, s) ≈ T atol = 1e-15
    @test trinterp(nothing, T1, s) ≈ T atol = 1e-15
  end
  @test_throws DomainError trinterp(T0, T1, -1)
  @test_throws DomainError trinterp(T0, T1, 1.7)
  # the way chosen does not depend on the sign of the angle or on rounding, unless two
  # components of the axis tie for the largest
  for u in AXES[[1:7; 10]], a in (π, -π)
    v = u[argmax(abs.(u))] > 0 ? u : -u
    @test trinterp(A, A * angvec2r(a, u), 0.5) ≈ A * angvec2r(π / 2, v) atol = 1e-14
  end
  # half a turn, and rotations a hair apart
  @test trinterp(nothing, Rx(π), 0.5) ≈ Rx(π / 2) atol = 1e-15
  @test trinterp(I(3), Rx(1e-10), 0.5)[3, 2] ≈ 5e-11 rtol = 1e-15

  @test_throws DomainError trinterp(R0, R1, -0.1)
  @test_throws DomainError trinterp(R0, R1, 1.1)
  @test_throws DimensionMismatch trinterp(R0, hom(R1), 0.5)
  @test_throws DimensionMismatch trinterp(nothing, I(2), 0.5)
end

@testset "delta2tr, tr2delta" begin
  @test delta2tr([0.1, 0.2, 0.3, 0.4, 0.5, 0.6]) ==
        [1 -0.6 0.5 0.1; 0.6 1 -0.4 0.2; -0.5 0.4 1 0.3; 0 0 0 1]
  @test delta2tr(zeros(6)) == I
  @test_throws DimensionMismatch delta2tr(zeros(3))

  t(v...) = hom(I(3), collect(v))
  @test tr2delta(t(0.1, 0.2, 0.3)) == [0.1, 0.2, 0.3, 0, 0, 0]
  @test tr2delta(t(0.1, 0.2, 0.3), t(0.2, 0.4, 0.6)) ≈ [0.1, 0.2, 0.3, 0, 0, 0]
  @test tr2delta(hom(Rx(0.001))) ≈ [0, 0, 0, 0.001, 0, 0] atol = 1e-9
  @test tr2delta(hom(Ry(0.001))) ≈ [0, 0, 0, 0, 0.001, 0] atol = 1e-9
  @test tr2delta(hom(Rz(0.001))) ≈ [0, 0, 0, 0, 0, 0.001] atol = 1e-9
  @test tr2delta(hom(Rx(0.001)), hom(Rx(0.002))) ≈ [0, 0, 0, 0.001, 0, 0] atol = 1e-9
  T0 = hom(rpy((0.1, 0.2, 0.3), :zyx), [1, 2, 3])
  T1 = hom(rpy((-1.1, 0.7, 2.5), :zyx), [-4, 5, 0.5])
  # Python reference
  @test tr2delta(T0, T1) ≈ [
    -3.3159050580567966,
    4.000146006620778,
    -3.640550174310087,
    -0.16344103144736097,
    -0.08235376910020725,
    0.21809103129529334,
  ] atol = 1e-14
  d = [1, -2, 3, 0.5, 0.2, -0.4]
  @test tr2delta(delta2tr(d)) ≈ d atol = 1e-15
  @test tr2delta(T0, T0 * trexp(1e-6 * d)) ≈ 1e-6 * d atol = 1e-11
  @test_throws DimensionMismatch tr2delta(I(3))
end

@testset "tr2jac, tr2adjoint" begin
  R = rpy((-1.1, 0.7, 2.5), :zyx)
  T = hom(R, [-4, 5, 0.5])
  @test tr2jac(T) == [R zeros(3, 3); zeros(3, 3) R]
  @test tr2jac(hom(I(3), [1, 2, 3])) == I
  @test_throws DimensionMismatch tr2jac(R)

  # MATLAB's samebody option
  for T in (hom(I(3), [1, 2, 3]), hom(Rx(π / 2) * Rz(π / 2), [1, 2, 3]), T)
    Q, t = T[1:3, 1:3], T[1:3, 4]
    J = tr2jac(T; samebody = true)
    @test J ≈ [Q' (skew(t) * Q)'; zeros(3, 3) Q'] atol = 1e-14
    @test J ≈ inv(tr2adjoint(T)) atol = 1e-13
  end

  @test tr2adjoint(R) == R
  # Python reference
  @test tr2adjoint(T)[1:3, 4:6] ≈ [
    -3.449956808051109 -3.0546662464368106 2.004198629243482
    -2.883244966572724 -2.632283357427849 1.003983460491967
    1.2327952013183694 1.885503602784 5.993754429028183
  ] atol = 1e-14
  ξ = [1, -2, 3, 0.4, -0.5, 1.6]
  @test skewa(tr2adjoint(T) * ξ) ≈ T * skewa(ξ) * inv(T) atol = 1e-13
  @test trexp(tr2adjoint(T) * ξ) ≈ T * trexp(ξ) * trinv(T) atol = 1e-13
  @test tr2adjoint(T) * tr2adjoint(trinv(T)) ≈ I atol = 1e-14
  @test_throws DimensionMismatch tr2adjoint(I(2))
end

"World-frame angular velocity Jacobian of the rotation f(Γ), by central differences"
function numjac(f, Γ; h = 1e-5)
  cols = map(1:3) do k
    d = [h * (i == k) for i = 1:3]
    vex((f(Γ + d) - f(Γ - d)) / 2h * f(Γ)')
  end
  return reduce(hcat, cols)
end

const GAMMAS =
  [[0, 0, 0], [π / 4, 0, -π / 4], [-π / 4, π / 2, π / 4], [0.3, 0.4, 0.5], [-2, -1, 3]]

@testset "eul2jac, rpy2jac, exp2jac" begin
  for Γ in GAMMAS
    @test eul2jac(Γ) ≈ numjac(eul, Γ) atol = 1e-9
    for order in (:zyx, :xyz, :yxz)
      @test rpy2jac(Γ; order) ≈ numjac(g -> rpy(g, order), Γ) atol = 1e-9
    end
  end
  @test rpy2jac((0.3, 0.4, 0.5)) == rpy2jac([0.3, 0.4, 0.5]; order = :zyx)
  @test eul2jac(zeros(3)) == [0 0 0; 0 1 0; 1 0 1]
  @test rpy2jac(zeros(3)) == I
  @test rpy2jac(zeros(3); order = :xyz) == [0 0 1; 0 1 0; 1 0 0]
  @test rpy2jac(zeros(3); order = :yxz) == [0 1 0; 0 0 1; 1 0 0]
  @test_throws ArgumentError rpy2jac(zeros(3); order = :zzz)
  @test_throws ArgumentError rpy2jac(zeros(3); order = :eul)
  @test_throws DimensionMismatch eul2jac(zeros(2))

  for w in ([0, 0, 0], [1, 0, 0], [0.2, 0.3, 0.4], [1e-9, 0, 0], [2, 1, -1.5], [0, π, 0])
    @test exp2jac(w) ≈ numjac(exp2r, w) atol = 1e-9
  end
  @test exp2jac(zeros(3)) == I
  @test exp2jac([2e-9, 0, 0])[3, 2] == 1e-9
end

const REPS = ("rpy/xyz", "rpy/zyx", "rpy/yxz", "eul", "exp")
const ROTATIONS = Dict(
  "rpy/xyz" => g -> rpy(g, :xyz),
  "rpy/zyx" => g -> rpy(g, :zyx),
  "rpy/yxz" => g -> rpy(g, :yxz),
  "eul" => eul,
  "exp" => exp2r,
)

@testset "rotvelxform" begin
  Γ = [0.3, 0.4, 0.5]
  @test rotvelxform(Γ) == rpy2jac(Γ; order = :xyz)
  @test rotvelxform(Γ; representation = "rpy/zyx") == rpy2jac(Γ; order = :zyx)
  @test rotvelxform(Γ; representation = "rpy/yxz") == rpy2jac(Γ; order = :yxz)
  @test rotvelxform(Γ; representation = "eul") == eul2jac(Γ)
  @test rotvelxform(Γ; representation = "exp") == exp2jac(Γ)

  # Python reference
  @test rotvelxform(Γ; representation = "eul", inverse = true) ≈ [
    -2.259583282761333 -0.6989710183699915 1.0
    -0.29552020666133955 0.955336489125606 0.0
    2.453239576394715 0.758875929955842 0.0
  ] atol = 1e-14
  @test rotvelxform(Γ; representation = "exp", inverse = true) ≈ [
    0.9655451786496441 0.2600843379562017 -0.1873945775547478
    -0.23991566204379824 0.971427709124095 0.16680722992700292
    0.2126054224452522 -0.13319277007299707 0.9789909625912464
  ] atol = 1e-14

  for representation in REPS, Γ in ([0.1, 0.2, 0.3], [-0.5, 1.1, 0.7], [0.2, 0.9, -2.8])
    A = rotvelxform(Γ; representation)
    Ai = rotvelxform(Γ; representation, inverse = true)
    @test Ai * A ≈ I atol = 1e-14
    A6 = rotvelxform(Γ; representation, full = true)
    @test A6 == [I(3) zeros(3, 3); zeros(3, 3) A]
    @test rotvelxform(Γ; representation, full = true, inverse = true) * A6 ≈ I atol = 1e-14

    # from a rotation matrix
    R = ROTATIONS[representation](Γ)
    @test rotvelxform(R; representation) ≈ A atol = 2e-14
    @test rotvelxform(R; representation, inverse = true) ≈ Ai atol = 2e-14
  end

  # rotation matrix in the singular configuration: roll (or φ) is taken as zero
  for (representation, β) in
      (("rpy/xyz", π / 2), ("rpy/zyx", -π / 2), ("rpy/yxz", π / 2), ("eul", 0), ("eul", π))
    Γ = [0, β, 0.3]
    R = ROTATIONS[representation](Γ)
    @test rotvelxform(R; representation) ≈ rotvelxform(Γ; representation) atol = 1e-15
  end

  # exponential coordinates at and near zero, and at π
  @test rotvelxform(zeros(3); representation = :exp) == I
  @test rotvelxform(zeros(3); representation = :exp, inverse = true) == I
  @test rotvelxform(I(3); representation = :exp, inverse = true) == I
  for w in ([1e-9, 0, 2e-9], [1e-4, 0, 0], [π, 0, 0], [0, 2.5, 5])
    A = rotvelxform(w; representation = :exp)
    @test rotvelxform(w; representation = :exp, inverse = true) * A ≈ I atol = 1e-13
  end

  for (a, b) in (
    :arm => "rpy/xyz",
    :vehicle => "rpy/zyx",
    :camera => "rpy/yxz",
    "arm" => "rpy/xyz",
    :rpy_xyz => "rpy/xyz",
    :rpy_zyx => "rpy/zyx",
    :rpy_yxz => "rpy/yxz",
    :eul => "eul",
  )
    @test rotvelxform(Γ; representation = a) == rotvelxform(Γ; representation = b)
  end
  @test_throws ArgumentError rotvelxform(Γ; representation = "rpy/zzz")
  @test_throws DimensionMismatch rotvelxform(I(4))
  @test_throws DimensionMismatch rotvelxform([1, 2])
end

@testset "rotvelxform_inv_dot" begin
  # Python reference
  Γ, Γd = [0.3, 0.4, 0.5], [2, -3, 4]
  @test rotvelxform_inv_dot(Γ, Γd) ≈ [
    0.0 -3.1509711806525122 -3.290563863089459
    0.0 -1.917702154416812 3.510330247561491
    0.0 -0.21123064198057628 3.9141536104961645
  ] atol = 1e-14
  @test rotvelxform_inv_dot(Γ, Γd; representation = "eul") ≈ [
    -17.50131855163487 -10.365392956325504 0.0
    -1.910672978251212 -0.5910404133226791 0.0
    15.889619883536406 10.291210243468191 0.0
  ] atol = 1e-13
  @test rotvelxform_inv_dot(Γ, Γd; representation = "exp") ≈ [
    -0.13609097080473773 1.9920743747112444 1.685477016290464
    -2.0079256252887556 -0.4383422821805219 1.0092002644214109
    -1.314522983709536 -0.990799735578589 0.09984756773963072
  ] atol = 1e-13

  for representation in REPS, Γ in ([0.1, 0.2, 0.3], [-0.5, 1.1, 0.7], [0.2, 0.9, -2.8])
    f(g) = rotvelxform(g; representation, inverse = true)
    A = rotvelxform_inv_dot(Γ, Γd; representation)
    h = big"1e-20"
    @test A ≈ (f(Γ + h * Γd) - f(Γ - h * Γd)) / 2h atol = 1e-12
    @test A ≈ last(jvp(f, Γ, Γd)) atol = 1e-12
    @test rotvelxform_inv_dot(Γ, Γd; representation, full = true) ==
          [zeros(3, 6); zeros(3, 3) A]
  end
  # exponential coordinates: smooth at zero, and across the change of formula at norm 2
  fexp(g) = rotvelxform(g; representation = :exp, inverse = true)
  for w in (
    [0, 0, 0],
    [1e-9, 0, 0],
    [1e-3, 2e-3, 0],
    [1.99999, 0, 0],
    [2.00001, 0, 0],
    [0, π, 0],
    [3, 2, -3],
  )
    A = rotvelxform_inv_dot(w, Γd; representation = :exp)
    h = big"1e-20"
    @test A ≈ (fexp(w + h * Γd) - fexp(w - h * Γd)) / 2h atol = 1e-12
  end
  @test rotvelxform_inv_dot(zeros(3), Γd; representation = :exp) == -skew(Γd) / 2
  @test_throws ArgumentError rotvelxform_inv_dot(Γ, Γd; representation = :foo)
  @test_throws DimensionMismatch rotvelxform_inv_dot(Γ, [1, 2])
end

end # module
