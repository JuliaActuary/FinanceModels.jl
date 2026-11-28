using ForwardDiff

@testset "Constant-forward interpolation and bootstrap" begin
    c = ZeroRateCurve([0.02, 0.04, 0.03], [1, 4, 10], Spline.ConstantForward())
    @test c isa Yield.ConstantForward
    @test discount(c, 0) == 1
    @test rate(zero(c, 0)) == 0.02
    @test discount(c, 2) ≈ exp(-(0.02 + (0.16 - 0.02) / 3))
    @test rate(forward(c, 1.1, 3.9)) ≈ (0.16 - 0.02) / 3
    @test rate(Yield.instantaneous_forward(c, 4)) ≈ (0.3 - 0.16) / 6
    # Before the first knot the zero rate is flat, so the forward equals it.
    @test rate(Yield.instantaneous_forward(c, 0.5)) == 0.02
    @test discount(c, 0.5) ≈ exp(-0.01)
    @test rate(forward(c, 0.5, 2.0)) ≈ (0.02 * 0.5 + (0.16 - 0.02) / 3) / 1.5
    @test ForwardDiff.derivative(t -> rate(zero(c, t)), 1.0) ≈ (0.16 - 0.02) / 3 - 0.02
    @test reconstruct(c) == c
    @test (@set c.rates = [0.03, 0.04, 0.03]) == reconstruct(c; rates = [0.03, 0.04, 0.03])
    @test_throws ArgumentError ZeroRateCurve([0.01, 0.02], [0, 1], Spline.ConstantForward())
    @test_throws ArgumentError reconstruct(c; extrapolation = :extension)
    @test_throws DomainError discount(c, -1)
    for policy in (:flat_forward, :flat_zero, :linear, Yield.FlatForwardAt(Continuous(0.025)))
        tail = reconstruct(c; extrapolation = policy)
        @test discount(tail, 10) == discount(c, 10)
        @test isfinite(discount(tail, 20))
    end
    @test rate(zero(Yield.ConstantForward([0.02], [3]), 100)) ≈ 0.02
    for frequency in (1, 2), rates in ([0.02, 0.035, 0.04], [-0.01, -0.005, 0.01], [0.0, 0.0, 0.0])
        qs = ParSwapYield.(rates, [2, 5, 20]; frequency)
        full = fit(Spline.ConstantForward(), qs, Fit.Bootstrap())
        for j in eachindex(qs)
            prefix = fit(Spline.ConstantForward(), qs[1:j], Fit.Bootstrap())
            for q in qs[1:j]
                @test pv(full, q.instrument) ≈ q.price atol = 1.0e-12
                @test pv(prefix, q.instrument) ≈ q.price atol = 1.0e-12
            end
        end
    end
    valuation(r) = discount(fit(Spline.ConstantForward(), ParSwapYield.(r, [1, 5, 20]; frequency = 2), Fit.Bootstrap()), 12)
    r = [0.02, 0.03, 0.04]
    fd = [(valuation(r + 1.0e-6 * (1:3 .== k)) - valuation(r - 1.0e-6 * (1:3 .== k))) / 2.0e-6 for k in 1:3]
    @test ForwardDiff.gradient(valuation, r) ≈ fd rtol = 1.0e-7
end

@testset "Constant-forward queries at a knot that carries a derivative" begin
    D = ForwardDiff.Dual{:knot}
    # The forward at a knot is the forward of the segment on its right, whichever way the knot moves.
    at_interior(k) = rate(Yield.instantaneous_forward(Yield.ConstantForward([0.01, 0.03, 0.04], [1.0, k, 5.0]), k))
    at_first(k) = rate(Yield.instantaneous_forward(Yield.ConstantForward([0.01, 0.03], [k, 5.0]), k))
    at_last(k, extrapolation) =
        rate(Yield.instantaneous_forward(Yield.ConstantForward([0.01, 0.03], [1.0, k]; extrapolation), k))
    @test at_interior(3.0) ≈ (5 * 0.04 - 3 * 0.03) / (5 - 3)
    @test at_first(1.0) ≈ (5 * 0.03 - 1 * 0.01) / (5 - 1)
    @test at_last(5.0, :flat_zero) == 0.03
    for seed in (-1.0, 1.0)
        x = at_interior(D(3.0, seed))
        @test ForwardDiff.value(x) == at_interior(3.0)
        # d/dk of (5 * 0.04 - 0.03k) / (5 - k) at k = 3
        @test ForwardDiff.partials(x)[1] ≈ seed * (5 * 0.04 - 5 * 0.03) / (5 - 3)^2
        x = at_first(D(1.0, seed))
        @test ForwardDiff.value(x) == at_first(1.0)
        # d/dk of (5 * 0.03 - 0.01k) / (5 - k) at k = 1
        @test ForwardDiff.partials(x)[1] ≈ seed * (5 * 0.03 - 5 * 0.01) / (5 - 1)^2
        # At the last knot the tail applies: a flat zero rate has the forward 0.03 wherever the knot is.
        x = at_last(D(5.0, seed), :flat_zero)
        @test ForwardDiff.value(x) == 0.03
        @test ForwardDiff.partials(x)[1] == 0
        # The discount factor at the moving knot is exp(-0.03k).
        d = discount(Yield.ConstantForward([0.01, 0.03, 0.04], [1.0, D(3.0, seed), 5.0]), D(3.0, seed))
        @test ForwardDiff.partials(d)[1] ≈ -0.03 * exp(-0.09) * seed
        # A time derivative at a knot is from the right, also where the knot has a derivative of its
        # own: the zero rate at t beside the first knot k is (0.01k + (t - k) * forward) / t.
        t, k = D(1.0, 1.0, 0.0), D(1.0, 0.0, seed)
        z = rate(zero(Yield.ConstantForward([0.01, 0.03], [k, 5.0]), t))
        @test ForwardDiff.value(z) == 0.01
        @test ForwardDiff.partials(z)[1] ≈ at_first(1.0) - 0.01
        @test ForwardDiff.partials(z)[2] ≈ -seed * (at_first(1.0) - 0.01)
    end
end

@testset "Exponential-forward extrapolation" begin
    base = Yield.ConstantForward([0.02, 0.03], [1, 20])
    make(u, l, a) = Yield.ExponentialForward(base; start = 10, initial_forward = Continuous(l), ufr = Continuous(u), α = a)
    c = make(0.035, 0.04, 0.11)
    @test discount(c, 0) == 1
    @test discount(c, 10) == discount(base, 10)
    @test rate(Yield.instantaneous_forward(c, 10)) == 0.04
    for seed in (-1.0, 0.0, 1.0)
        t = ForwardDiff.Dual{Nothing}(10.0, seed)
        @test ForwardDiff.value(rate(Yield.instantaneous_forward(c, t))) == 0.04
        @test ForwardDiff.partials(rate(Yield.instantaneous_forward(c, t)))[1] ≈ -0.11 * 0.005 * seed
    end
    @test ForwardDiff.derivative(t -> discount(c, 20 - t), 10.0) ≈ 0.04 * discount(c, 10)
    @test ForwardDiff.derivative(t -> rate(zero(c, t)), 0.0) == 0
    changed = @set c.α = 0.12
    @test changed.α == 0.12
    @test discount(changed, 60) ≈ discount(make(0.035, 0.04, 0.12), 60)
    moved = @set c.start = 5.0
    @test discount(moved, 5) == discount(base, 5)
    @test discount(moved, 60) ≈ discount(base, 5) * discount(moved, 5, 60)
    @test discount((@set c.base = Yield.Constant(Continuous(0.02))), 10) ≈ exp(-0.2)
    @test_throws ArgumentError (@set c.α = 0.0)
    @test_throws MethodError (@set c._log_start = 0.0)
    properties = Accessors.ConstructionBase.getproperties(c)
    rebuilt = Accessors.ConstructionBase.setproperties(c, properties)
    @test discount(rebuilt, 60) == discount(c, 60)
    @test rate(Yield.instantaneous_forward(c, 20)) ≈ 0.035 + 0.005 * exp(-1.1)
    @test discount(c, 10, 20) ≈ exp(-0.035 * 10 - 0.005 * (-expm1(-1.1)) / 0.11)
    # An interval that starts after `start`: the forward has already decayed for five years.
    @test discount(c, 15, 25) ≈ exp(-0.035 * 10 - 0.005 * exp(-0.11 * 5) * (-expm1(-1.1)) / 0.11)
    @test discount(c, 0, 30) ≈ discount(c, 30)
    @test discount(c, 5, 30) * discount(c, 30, 5) ≈ 1
    @test discount(c, 10 + 1.0e-10) ≈ discount(base, 10) rtol = 1.0e-10
    @test rate(zero(c, Inf)) == 0.035
    @test discount(c, Inf) == 0
    @test rate(Yield.instantaneous_forward(c, 1000)) ≈ 0.035
    @test discount(make(-0.01, 0.02, 0.11), Inf) == Inf
    c0 = make(0.0, 0.02, 0.11)
    @test discount(c0, Inf) ≈ discount(base, 10) * exp(-0.02 / 0.11)
    @test discount(c0, 0, Inf) ≈ discount(c0, Inf)
    @test discount(c, Inf, Inf) == 1
    @test discount(make(0.03, 0.04, 1.0e-14), 10, 11) ≈ exp(-0.04)
    @test rate(forward(make(0.03, 0.04, nextfloat(0.0)), 10.0, 10.1)) ≈ 0.04
    # Small α * dt uses the series: ten years at α = 1e-9 integrate the decay to 10 * (1 - 0.5e-8).
    @test -log(discount(make(0.03, 0.04, 1.0e-9), 10, 20)) ≈ 0.3 + 0.1 * (1 - 0.5e-8) rtol = 1.0e-13
    setprecision(256) do
        high = Yield.ExponentialForward(base; start = 10, initial_forward = Continuous(big"0.04"), ufr = Continuous(big"0.035"), α = big"1e-6")
        expected = big"0.035" + big"0.005" * (-expm1(-big"1e-6")) / big"1e-6"
        @test -log(discount(high, 10, 11)) ≈ expected rtol = big"1e-70"
    end
    @test discount(c + Yield.Constant(Continuous(-0.035)), Inf) ≈ exp(-Yield.__log_tail(c).a0)
    @test isfinite(discount(c, 1.0e6, 1.0e6 + 1))
    g(x) = discount(make(x[1], x[2], x[3]), 60)
    x = [0.035, 0.04, 0.11]
    fd = [(g(x + 1.0e-6 * (1:3 .== k)) - g(x - 1.0e-6 * (1:3 .== k))) / 2.0e-6 for k in 1:3]
    @test ForwardDiff.gradient(g, x) ≈ fd rtol = 1.0e-7
    shifted_start(s) = discount((@set c.start = s), 60)
    @test ForwardDiff.derivative(shifted_start, 10.0) ≈ (shifted_start(10.000001) - shifted_start(9.999999)) / 0.000002 rtol = 1.0e-7
    @test_throws ArgumentError make(0.03, 0.04, 0)
    @test_throws DomainError discount(c, -1)
end

@testset "Exponential-forward limit sensitivities" begin
    base = Yield.Constant(Continuous(0.02))
    curve(u, a) = Yield.ExponentialForward(base; start = 10.0, initial_forward = Continuous(0.04), ufr = Continuous(u), α = a)
    for u in (-0.01, 0.03)
        @test ForwardDiff.derivative(a -> Yield.force_of_interest(curve(u, a), Inf), 0.11) == 0
        @test ForwardDiff.derivative(v -> Yield.force_of_interest(curve(v, 0.11), Inf), u) == 1
        @test ForwardDiff.derivative(v -> discount(curve(v, 0.11), Inf), u) == 0
        for t in (0.0, 5.0, 20.0)
            @test ForwardDiff.derivative(v -> discount(curve(v, 0.11), t, Inf), u) == 0
            @test ForwardDiff.derivative(v -> discount(curve(v, 0.11), Inf, t), u) == 0
        end
    end
    # A zero UFR has a finite limit; changing convergence speed changes its intercept.
    limit = exp(-0.02 * 10 - 0.04 / 0.11)
    @test ForwardDiff.derivative(a -> discount(curve(0.0, a), Inf), 0.11) ≈ limit * 0.04 / 0.11^2
    @test ForwardDiff.derivative(a -> discount(curve(0.0, a), 5.0, Inf), 0.11) ≈ limit * exp(0.02 * 5) * 0.04 / 0.11^2
    @test ForwardDiff.derivative(a -> discount(curve(0.0, a), Inf, 5.0), 0.11) ≈ -exp(-0.02 * 5) / limit * 0.04 / 0.11^2
    @test_throws "no derivative" ForwardDiff.derivative(u -> discount(curve(u, 0.11), Inf), 0.0)
    @test_throws "no derivative" ForwardDiff.derivative(u -> discount(curve(u, 0.11), 5.0, Inf), 0.0)
end
