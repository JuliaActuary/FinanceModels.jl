using ForwardDiff

@testset "implied_quote" begin
    flat = Yield.Constant(0.04)

    @testset "flat-curve closed forms" begin
        @test implied_quote(flat, ZCBYield, 5.0) ≈ 0.04 atol = 1.0e-14
        @test implied_quote(flat, ZCBPrice, 2.0) ≈ 1.04^-2 atol = 1.0e-14
        @test implied_quote(flat, (r, t) -> ParYield(r, t; frequency = 1), 5.0) ≈ 0.04 atol = 1.0e-14
        # Semiannual par yield of an annual-effective 4% curve.
        @test implied_quote(flat, CMTYield, 5.0) ≈ 2 * (sqrt(1.04) - 1) atol = 1.0e-14
        @test implied_quote(flat, OISYield, 0.5) ≈ 0.04 atol = 1.0e-14
        continuous = Yield.Constant(Continuous(0.03))
        @test implied_quote(continuous, ZCBYield, 2.0) ≈ exp(0.03) - 1 atol = 1.0e-14
    end

    @testset "round trip on fitted curves" begin
        tenors = [0.5, 1.0, 2.0, 3.0, 5.0, 10.0]
        rates = [0.028, 0.03, 0.032, 0.035, 0.037, 0.04]
        for family in (ZCBYield, CMTYield, OISYield, (r, t) -> ParYield(r, t; frequency = 1))
            curve = fit(Spline.Linear(), family.(rates, tenors), Fit.Bootstrap())
            @test implied_quote.(curve, family, tenors) ≈ rates atol = 1.0e-12
        end
    end

    @testset "agrees with par" begin
        curve = fit(Spline.Linear(), CMTYield.([0.03, 0.035, 0.04], [1.0, 3.0, 7.0]), Fit.Bootstrap())
        for t in (2.0, 2.3, 5.0), f in (1, 2, 4)
            @test implied_quote(curve, (r, T) -> ParYield(r, T; frequency = f), t) ≈ FinanceCore.rate(par(curve, t; frequency = f)) atol = 1.0e-9
        end
    end

    @testset "exact first-order derivatives through the curve" begin
        # ZCBYield on a continuous curve: r = exp(x) - 1, dr/dx = exp(x).
        dr = ForwardDiff.derivative(x -> implied_quote(Yield.Constant(Continuous(x)), ZCBYield, 2.0), 0.03)
        @test dr ≈ exp(0.03) rtol = 1.0e-14
        # Against central differences of a parallel continuous-zero bump.
        curve = fit(Spline.Linear(), CMTYield.([0.03, 0.032, 0.035, 0.037], [1.0, 2.0, 3.0, 5.0]), Fit.Bootstrap())
        bumped(s) = Yield.TenorShift(curve, (z, t) -> Continuous(s) + z)
        for t in (1.0, 2.0, 5.0)
            ad = ForwardDiff.derivative(s -> implied_quote(bumped(s), CMTYield, t), 0.0)
            h = 1.0e-6
            fd = (implied_quote(bumped(h), CMTYield, t) - implied_quote(bumped(-h), CMTYield, t)) / (2h)
            @test ad ≈ fd rtol = 1.0e-8
        end
        # The value is the primal root exactly.
        d = implied_quote(bumped(ForwardDiff.Dual(0.0, 1.0)), CMTYield, 5.0)
        @test ForwardDiff.value(d) == implied_quote(curve, CMTYield, 5.0)
        # Chunked gradients and an outer tag created before the call.
        g = ForwardDiff.gradient(s -> implied_quote(bumped(s[1] + s[2]), CMTYield, 5.0), [0.0, 0.0])
        @test g[1] ≈ g[2]
    end

    @testset "the derivative does not depend on the notional" begin
        curve(z) = Yield.Constant(Continuous(z))
        unit = ForwardDiff.derivative(z -> implied_quote(curve(z), ZCBPrice, 2.0), 0.03)
        @test unit ≈ -2 * exp(-0.06) rtol = 1.0e-12
        for n in (1.0e-10, 1.0, 1.0e10)
            family(q, t) = Quote(n * q, Cashflow(n, t))
            @test ForwardDiff.derivative(z -> implied_quote(curve(z), family, 2.0), 0.03) ≈ unit rtol = 1.0e-10
        end
    end

    @testset "nonlinear quotes do not depend on the notional" begin
        # An annual-effective zero-coupon yield and a deposit-style quote, both scaled by a
        # notional n: the implied rate is expm1(z) and its derivative exp(z) at every n. The
        # solve used to stop on an absolute residual, so at n = 1e-10 the rate was about 1e-5
        # off and at n = 1e-14 it was the starting guess.
        curve(z) = Yield.Constant(Continuous(z))
        families = (
            n -> ((q, t) -> Quote(n * (1 + q)^-t, Cashflow(n, t))),
            n -> ((q, t) -> Quote(n, Cashflow(n * (1 + q)^t, t))),
        )
        for make in families, n in (1.0e-14, 1.0e-10, 1.0, 1.0e10)
            family = make(n)
            @test implied_quote(curve(0.035), family, 0.1) ≈ expm1(0.035) rtol = 1.0e-12
            @test ForwardDiff.derivative(z -> implied_quote(curve(z), family, 0.1), 0.035) ≈ exp(0.035) rtol = 1.0e-12
        end
    end

    @testset "payment dates that depend on the quote" begin
        # A unit payment at τ(q) = t(1 + q)/3, priced q, on a flat curve r: q = exp(-r τ(q)), so
        # dq/dr = -q τ / (1 + q r t/3). The slope of the solve needs the date's own derivative in
        # the quote; without it the denominator was 1 and the derivative -0.6054 instead of -0.5871.
        dated(q, t) = Quote(q, Cashflow(1.0, t * (1 + q) / 3))
        level(r) = Yield.Constant(Continuous(r))
        q = implied_quote(level(0.1), dated, 1.0)
        τ = (1 + q) / 3
        @test q ≈ exp(-0.1τ) rtol = 1.0e-14
        @test ForwardDiff.derivative(r -> implied_quote(level(r), dated, 1.0), 0.1) ≈ -q * τ / (1 + q * 0.1 / 3) rtol = 1.0e-12

        # Coupons on quote-dependent dates, on a curve with a slope, against central differences
        # in each knot rate.
        coupons(q, t) = Quote(q, [Cashflow(0.05, t * (1 + q) / 6), Cashflow(1.05, t * (1 + q) / 3)])
        knots = [0.5, 1.0, 2.0, 5.0]
        sloped(z) = ZeroRateCurve(z, knots, Spline.Linear())
        z0 = [0.02, 0.025, 0.03, 0.04]
        price(z) = implied_quote(sloped(z), coupons, 4.0)
        h = 1.0e-6
        fd = map(eachindex(z0)) do i
            e = zeros(length(z0))
            e[i] = h
            (price(z0 .+ e) - price(z0 .- e)) / 2h
        end
        @test ForwardDiff.gradient(price, z0) ≈ fd rtol = 1.0e-7
    end

    @testset "a secant search that stalls beside the root" begin
        # For a 50-year zero-coupon yield near -4.335% the secant search stops on its relaxed
        # test, at a yield whose price is off by 9e-7 of the quote's size. The root is inside the
        # bracket, and the bracketed search finds it. (The call used to throw "did not converge".)
        # `ZCBYield` itself has a closed form, so the solve is reached through a closure.
        solved(r, t) = ZCBYield(r, t)
        for r in -0.04338:0.00001:-0.0433
            @test implied_quote(Yield.Constant(r), solved, 50.0) ≈ r atol = 1.0e-13
            @test implied_quote(Yield.Constant(r), ZCBYield, 50.0) ≈ r atol = 1.0e-13
        end
        dr = ForwardDiff.derivative(r -> implied_quote(Yield.Constant(r), solved, 50.0), -0.04335)
        @test dr ≈ 1 rtol = 1.0e-10
        # A point whose residual is not a number is not a root, from either search: this
        # family's price jumps from 0 to 2 at a quote of 2, where it is `NaN`.
        gap(q, t) = ZCBPrice(q == 2 ? NaN : q < 2 ? 0.0 : 2.0, t)
        @test_throws ArgumentError implied_quote(Yield.Constant(Continuous(0.0)), gap, 1.0; bracket = (1.0, 3.0))
    end

    @testset "closed forms: the solved quote, to rounding" begin
        # The standard families have their quotes in closed form, except a par yield whose maturity
        # leaves a short first stub, which is solved. Through a closure, a family is solved.
        neg = ZeroRateCurve([-0.006, -0.003, 0.0, 0.004, 0.012], [0.25, 1.0, 2.0, 5.0, 30.0], Spline.Linear())
        mc = ZeroRateCurve([0.03, 0.032, 0.035, 0.037, 0.04], [1.0, 2.0, 5.0, 10.0, 30.0], Spline.MonotoneConvex())
        nss = Yield.NelsonSiegelSvensson(1.2, 9.0, 0.035, -0.02, 0.01, 0.015)
        closed = Yield.__closed_form_quote
        for curve in (Yield.Constant(-0.01), neg, mc, nss, mc + Yield.Constant(0.01)),
                family in (ZCBPrice, ZCBYield, CMTYield, OISYield, ParYield),
                t in (0.1, 0.25, 0.5, 1, 1.0, 1.5, 2, 2.25, 5.0, 10, 30.0)
            stub = (family === ParYield && !Bond.__regular_schedule(t, 2)) ||
                (family === CMTYield && t > 1 && !Bond.__regular_schedule(t, 2)) ||
                (family === OISYield && t > 1 && !Bond.__regular_schedule(t, 1))
            @test (closed(curve, family, t) === nothing) == stub
            solve(q, T) = family(q, T)
            @test implied_quote(curve, family, t) ≈ implied_quote(curve, solve, t) rtol = 1.0e-12 atol = 1.0e-14
        end
        # The conventions of the constructors: a CMT or OIS quote of a year or less is an
        # annual-effective zero-coupon yield, and a longer one a par yield, semiannual for a CMT
        # quote and annual for an OIS quote.
        for t in (0.25, 0.5, 1, 1.0)
            @test implied_quote(mc, CMTYield, t) === implied_quote(mc, ZCBYield, t)
            @test implied_quote(mc, OISYield, t) === implied_quote(mc, ZCBYield, t)
        end
        @test implied_quote(mc, CMTYield, 7.0) === implied_quote(mc, ParYield, 7.0)
        @test implied_quote(mc, OISYield, 7.0) ≈ implied_quote(mc, (r, t) -> ParYield(r, t; frequency = 1), 7.0) rtol = 1.0e-12
        # exact on a flat curve, where the solve is accurate to a few times eps
        @test implied_quote(Yield.Constant(0.03), ZCBYield, 0.1) ≈ 0.03 atol = 1.0e-15
        @test implied_quote(Yield.Constant(Periodic(0.03, 2)), ParYield, 30.0) ≈ 0.03 atol = 1.0e-15
        # first-order derivatives agree with those of the solve, by the implicit function theorem
        curve(z) = ZeroRateCurve(z, [1.0, 2.0, 5.0, 10.0, 30.0], Spline.MonotoneConvex())
        z0 = [0.03, 0.032, 0.035, 0.037, 0.04]
        for family in (ZCBPrice, ZCBYield, CMTYield, OISYield, ParYield), t in (0.5, 1.0, 5.0, 30.0)
            solve(q, T) = family(q, T)
            @test ForwardDiff.gradient(z -> implied_quote(curve(z), family, t), z0) ≈
                ForwardDiff.gradient(z -> implied_quote(curve(z), solve, t), z0) rtol = 1.0e-12 atol = 1.0e-14
        end
        # a maturity that is a dual number is solved, as before
        @test ForwardDiff.derivative(t -> implied_quote(mc, ZCBPrice, t), 5.0) ==
            ForwardDiff.derivative(t -> implied_quote(mc, (q, T) -> ZCBPrice(q, T), t), 5.0)
    end

    @testset "loud errors" begin
        # nested dual numbers, solved and in closed form
        for family in (ZCBYield, (q, t) -> ZCBYield(q, t))
            @test_throws ArgumentError ForwardDiff.derivative(
                x -> ForwardDiff.derivative(y -> implied_quote(Yield.Constant(Continuous(x + y)), family, 2.0), 0.0), 0.03
            )
        end
        @test_throws ArgumentError ForwardDiff.derivative(x -> implied_quote(flat, (q, t) -> ZCBYield(q * x, t), 2.0), 1.0)
        # A quote whose value does not depend on the rate has no implied rate.
        @test_throws Exception implied_quote(flat, (r, t) -> Quote(0.5, Cashflow(1.0, t)), 2.0)
    end
end
