using ForwardDiff

# A `fit` without a method to one zero-coupon quote per knot computes the knot rates directly.
@testset "fits to zero-coupon quotes" begin
    splines = (
        Spline.Linear(), Spline.Quadratic(), Spline.Cubic(), Spline.BSpline(3), Spline.PCHIP(),
        Spline.Akima(), Spline.ConstantForward(), Spline.MonotoneConvex(),
    )
    tenors = [0.5, 1.0, 2.0, 5.0, 10.0, 30.0]
    continuous = [0.031, 0.03, 0.034, 0.041, 0.043, 0.04]
    zcbs = ZCBYield.(Continuous.(continuous), tenors)
    squares = Fit.Loss(x -> x^2)   # a loss from the caller, so the solver runs
    knots(c) = rate.(knot_rates(c))

    @testset "$spline" for spline in splines
        c = fit(spline, zcbs)
        @test knots(c) ≈ continuous rtol = 1.0e-14
        @test all(q -> present_value(c, q.instrument) ≈ q.price, zcbs)
        solved = fit(spline, zcbs, squares)
        @test typeof(c) == typeof(solved)
        @test knots(c) ≈ knots(solved) atol = 1.0e-6
        # in any order, and with the caller's extrapolation
        flat = fit(spline, reverse(zcbs); extrapolation = :flat_zero)
        @test knots(flat) == knots(c)
        @test flat == ZeroRateCurve(knots(c), tenors, spline; extrapolation = :flat_zero)
        # a refit at the curve's own knots
        @test fit(ZeroRateCurve(fill(0.05, 6), tenors, spline), zcbs) == c
    end

    @testset "amounts and number types" begin
        dfs = exp.(-continuous .* tenors)
        # A squared price error of 1e-14 is below the solver's tolerances at its starting rates.
        for amount in (1.0e-6, 100.0, 1.0e9, -1.0)
            @test knots(fit(Spline.Linear(), Quote.(amount .* dfs, Cashflow.(amount, tenors)))) ≈ continuous rtol = 1.0e-13
        end
        @test knots(fit(Spline.Linear(), ZCBPrice.([1.01, 1.0, 0.8], [1, 2, 3]))) ≈ -log.([1.01, 1.0, 0.8]) ./ [1, 2, 3]
        thirds = [1 // 3, 5 // 3, 3 // 1]
        @test knots(fit(Spline.Linear(), ZCBPrice.([0.99, 0.95, 0.9], thirds))) ≈ -log.([0.99, 0.95, 0.9]) ./ thirds
        f32 = fit(Spline.Linear(), ZCBPrice.(Float32[0.9, 0.8], Float32[1, 2]))
        @test typeof(f32) == typeof(fit(Spline.Linear(), ZCBPrice.(Float32[0.9, 0.8], Float32[1, 2]), squares))
        # quotes of different types: `OISYield` is a single cashflow up to one year
        @test knots(fit(Spline.Linear(), [ZCBPrice(0.97, 1), ZCBPrice(0.9, 2.5)])) ≈ [-log(0.97), -log(0.9) / 2.5]
    end

    @testset "the solver still runs" begin
        same(model, quotes) = @test isequal(fit(model, quotes), fit(model, quotes, squares))
        same(Spline.Linear(), OISYield.([0.03, 0.035, 0.04], [0.5, 1.0, 5.0]))        # a coupon bond
        same(Spline.Linear(), ZCBPrice.([1.0, 0.9], [0.0, 2.0]))                      # a maturity of zero
        same(ZeroRateCurve(fill(0.05, 3), [1.0, 5.0, 30.0], Spline.Linear()), zcbs)   # fewer knots than quotes
        same(ZeroRateCurve(fill(0.05, 6), tenors .+ 0.1, Spline.Linear()), zcbs)      # knots between the quotes
        # a loss that is not smallest at a price error of zero
        c = fit(Spline.Linear(), zcbs, Fit.Loss(x -> (x - 0.01)^2))
        @test all(q -> present_value(c, q.instrument) ≈ q.price + 0.01, zcbs)
        # solver settings
        @test_throws FinanceModels.FitConvergenceError fit(Spline.MonotoneConvex(), zcbs; solve_kwargs = (; maxiters = 1))
        @test_throws ArgumentError fit(Spline.Linear(), [zcbs; zcbs[1]])
        @test_throws ArgumentError fit(Spline.PCHIP(), zcbs[1:2])
    end

    @testset "FX outrights" begin
        pair = FX.Pair(:EUR, :USD)
        usd = Yield.Constant(Continuous(0.04))
        eur = ZeroRateCurve(continuous, tenors, Spline.Cubic())
        fx = FX.Forwards(pair, 1.1, usd, eur)
        quotes = [FX.Outright(pair, forward(fx, t), t) for t in tenors]
        fitted = fit(FX.Forwards(pair, 1.1, usd, Spline.Cubic()), quotes)
        @test knots(fitted.foreign) ≈ continuous rtol = 1.0e-12
    end

    @testset "derivatives" begin
        at(c) = discount(c, 3.7) + discount(c, 12.0)
        for spline in splines
            fitted = ForwardDiff.gradient(z -> at(fit(spline, ZCBYield.(Continuous.(z), tenors))), continuous)
            @test fitted ≈ ForwardDiff.gradient(z -> at(ZeroRateCurve(z, tenors, spline)), continuous) rtol = 1.0e-10
        end
        # flat quotes put a monotone convex curve on a kink, as they do for a solved fit
        @test_throws "switches shape" ForwardDiff.gradient(
            z -> at(fit(Spline.MonotoneConvex(), ZCBYield.(z, tenors))), fill(0.03, 6)
        )
    end
end
