using ForwardDiff

# a reference model that refuses to be queried before issue — guards the floating
# stub coupon against regressing to a negative-time lookback (issue #281)
struct NoLookbackCurve <: FinanceModels.Yield.AbstractYieldModel end
function FinanceCore.discount(::NoLookbackCurve, t)
    t < 0 && error("reference curve queried at negative time $t")
    return exp(-0.03 * t)
end

@testset "constant curve and rate -> Constant" begin
    yield = Yield.Constant(0.05)

    @test zero(yield, 1) ≈ Periodic(0.05, 1)
    @test zero(Yield.Constant(Periodic(0.05, 2)), 10) ≈ Periodic(0.05, 2)

    @testset "constant discount time: $time" for time in [0, 0.5, 1, 10]
        @test discount(yield, time) ≈ 1 / (1.05)^time
        @test discount(yield, 0, time) ≈ 1 / (1.05)^time
        @test discount(yield, 3, time + 3) ≈ 1 / (1.05)^time
    end
    @testset "constant discount scalar time: $time" for time in [0, 0.5, 1, 10]
        @test discount(0.05, time) ≈ 1 / (1.05)^time
    end

    @testset "constant accumulation scalar time: $time" for time in [0, 0.5, 1, 10]
        @test accumulation(0.05, time) ≈ 1 * (1.05)^time
    end

    @testset "broadcasting" begin
        @test all(discount.(yield, [1, 2, 3]) .≈ 1 ./ 1.05 .^ (1:3))
        @test all(accumulation.(yield, [1, 2, 3]) .≈ 1.05 .^ (1:3))
    end

    @testset "constant accumulation time: $time" for time in [0, 0.5, 1, 10]
        @test accumulation(yield, time) ≈ 1 * 1.05^time
        @test accumulation(yield, 0, time) ≈ 1 * 1.05^time
        @test accumulation(yield, 3, time + 3) ≈ 1 * 1.05^time
    end


    yield_2x = yield + yield
    yield_add = yield + 0.05
    add_yield = 0.05 + yield
    @testset "constant discount added" for time in [0, 0.5, 1, 10]
        # + operates in continuous zero-rate space: z_total = z_a + z_b
        # equivalent to multiplicative discount factors
        @test discount(yield_2x, time) ≈ discount(yield, time)^2
        @test discount(yield_add, time) ≈ discount(yield, time) * discount(Yield.Constant(0.05), time)
        @test discount(add_yield, time) ≈ discount(Yield.Constant(0.05), time) * discount(yield, time)
    end

    yield_1bps = yield - Yield.Constant(0.04)
    yield_minus = yield - 0.01
    minus_yield = 0.05 - Yield.Constant(0.01)
    @testset "constant discount subtraction" for time in [0, 0.5, 1, 10]
        # - operates in continuous zero-rate space: z_total = z_a - z_b
        # equivalent to dividing discount factors
        @test discount(yield_1bps, time) ≈ discount(yield, time) / discount(Yield.Constant(0.04), time)
        @test discount(yield_minus, time) ≈ discount(yield, time) / discount(Yield.Constant(0.01), time)
        @test discount(minus_yield, time) ≈ discount(Yield.Constant(0.05), time) / discount(Yield.Constant(0.01), time)
    end
end

@testset "bootstrapped curves" begin


    @testset "short curve" begin
        zs = ZCBYield.([0.0, 0.05], [1, 2])
        z = fit(Spline.BSpline(1), zs, Fit.Bootstrap())

        @test isapprox(zero(z, 1), Periodic(0.0, 1); atol = 1.0e-12)
        @test discount(z, 1) ≈ 1.0
        @test zero(z, 2) ≈ Periodic(0.05, 1)

        # test no times constructor
        zs = ZCBYield([0.0, 0.05])
        z = fit(Spline.BSpline(1), zs, Fit.Bootstrap())
        @test zero(z, 1) ≈ Periodic(0.0, 1)
        @test discount(z, 1) ≈ 1.0
        @test zero(z, 2) ≈ Periodic(0.05, 1)
    end

    @testset "Salomon Understanding the Yield Curve Pt 1 Figure 9" begin
        maturity = collect(1:10)

        par = [6.0, 8.0, 9.5, 10.5, 11.0, 11.25, 11.38, 11.44, 11.48, 11.5] ./ 100
        spot = [6.0, 8.08, 9.72, 10.86, 11.44, 11.71, 11.83, 11.88, 11.89, 11.89] ./ 100

        # the forwards for 7+ have been adjusted from the table - perhaps rounding issues are exacerbated
        # in the text? forwards for <= 6 matched so reasonably confident that the algo is correct
        # fwd = [6.,10.2,13.07,14.36,13.77,13.1,12.55,12.2,11.97,11.93] ./ 100 # from text
        fwd = [6.0, 10.2, 13.07, 14.36, 13.77, 13.1, 12.61, 12.14, 12.05, 11.84] ./ 100  # modified

        rs = FinanceModels.ParYield.(Periodic(1).(par), maturity)
        m = fit(Spline.BSpline(1), rs, Fit.Bootstrap())
        @testset "linear B-spline UTYC Figure 9 par -> spot : $mat" for mat in maturity
            @test zero(m, mat) ≈ Periodic(spot[mat], 1) atol = 0.0001
            @test forward(m, mat - 1) ≈ FinanceModels.Periodic(fwd[mat], 1) atol = 0.0001
        end

        m = fit(Spline.Linear(), rs, Fit.Bootstrap())

        @testset "linear UTYC Figure 9 par -> spot : $mat" for mat in maturity
            @test zero(m, mat) ≈ Periodic(spot[mat], 1) atol = 0.0001
            @test forward(m, mat - 1) ≈ FinanceModels.Periodic(fwd[mat], 1) atol = 0.0001
        end

    end

    @testset "Hull" begin
        # Par Yield, pg 85

        c = ParYield.(FinanceModels.Periodic.([0.0687, 0.0687], 2), [2, 3])

        m = fit(Spline.Linear(), c, Fit.Bootstrap())
        @test FinanceModels.par(m, 2) ≈ FinanceModels.Periodic(0.0687, 2) atol = 0.00001

    end

    @testset "ParYield sub-period maturity" begin
        r = 0.04

        # Semi-annual, 3-month stub: compound-accrued coupon
        q = ParYield(Periodic(r, 2), 1 // 4)
        @test q.price == 1.0  # still a par bond
        @test q.instrument isa FinanceModels.Bond.Fixed
        expected_coupon = accumulation(Periodic(r, 2), 1 // 4) - 1
        @test only(collect(q.instrument)).amount ≈ 1.0 + expected_coupon

        # PV at par yield should be exactly 1.0
        @test pv(Yield.Constant(Periodic(r, 2)), q.instrument) ≈ 1.0

        # Plain number and Rate methods should agree
        q_num = ParYield(r, 1 // 4)
        q_rate = ParYield(Periodic(r, 2), 1 // 4)
        @test q_num.price == q_rate.price
        @test pv(Yield.Constant(Periodic(r, 2)), q_num.instrument) ≈ 1.0

        # 3m and 6m discount factors should differ when fitting
        qs = ParYield.(Periodic(r, 2), [1 // 4, 1 // 2, 1, 2])
        m = fit(Spline.Linear(), qs, Fit.Bootstrap())
        @test discount(m, 0.25) > discount(m, 0.5)

        # Above the coupon period: unchanged behavior
        q_1y = ParYield(Periodic(r, 2), 1)
        @test q_1y.price == 1.0
        @test rate(q_1y.instrument.frequency(q_1y.instrument.coupon_rate)) ≈ r
    end

    @testset "front-stub schedules (true accrual)" begin
        # a maturity that is not a whole number of periods anchors the schedule at
        # maturity and leaves a short first stub, which accrues its actual length
        # (issue #281): coupon_rate * t₁ for fixed coupons, the discount-factor
        # ratio over [0, t₁] plus spread * t₁ for floating ones

        @testset "Bond.Fixed stub cashflows" begin
            cfs = Bond.Fixed(0.04, Periodic(4), 2.3) |> collect
            @test [cf.time for cf in cfs] ≈ [0.05; 0.3:0.25:2.3]
            @test cfs[1].amount == 0.04 * 0.05      # 0.05y of accrual, not a full quarter
            @test all(cf.amount == 0.01 for cf in cfs[2:(end - 1)])
            @test cfs[end].amount == 1.01

            # a sub-period maturity is the single-coupon case of the same rule
            @test only(collect(Bond.Fixed(0.04, Periodic(4), 0.05))).amount == 1.0 + 0.04 * 0.05
        end

        @testset "whole-period schedules unchanged" begin
            cfs = Bond.Fixed(0.05, Periodic(2), 3) |> collect
            @test all(cf.amount == 0.025 for cf in cfs[1:(end - 1)])
            @test cfs[end].amount == 1.025
            # non-representable period length (1/3): still the exact legacy amounts
            cfs3 = Bond.Fixed(0.06, Periodic(3), 2) |> collect
            @test all(cf.amount == 0.06 / 3 for cf in cfs3[1:(end - 1)])
        end

        @testset "Bond.Floating stub accrues [0, t₁], never a negative lookback" begin
            # NoLookbackCurve (defined above) errors on any negative-time query —
            # the old convention asked for forward(model, -0.2, 0.05) here
            p = Projection(Bond.Floating(0.01, Periodic(4), 2.3, "k"), Dict("k" => NoLookbackCurve()), CashflowProjection())
            cfs = collect(p)
            @test cfs[1].amount ≈ exp(0.03 * 0.05) - 1 + 0.01 * 0.05
            @test cfs[2].amount ≈ exp(0.03 * 0.25) - 1 + 0.01 * 0.25
        end

        @testset "whole periods in a rounded maturity" begin
            # `5 * (1 / 12)` and `10 - 25 / 12` miss a whole number of months by a few ulps. The
            # first floating coupon then looked back to before issue, and the schedule could open
            # with a payment of about 1e-17 just after it.
            m = fit(Spline.Linear(), ZCBYield.([0.03, 0.035, 0.041, 0.045, 0.0475], [0.5, 1.0, 2.0, 5.0, 10.0]), Fit.Bootstrap())
            for months in 1:120, T in (months * (1 / 12), 10 - (120 - months) / 12, 30 - (360 - months) * (1 / 12))
                fixed = collect(Bond.Fixed(0.06, Periodic(12), T))
                @test length(fixed) == months
                @test all(cf.amount == 0.06 / 12 for cf in fixed[1:(end - 1)])
                floater = Bond.Floating(0.0, Periodic(12), T, "k")
                @test pv(Models(m, Dict("k" => m)), floater) ≈ 1.0 atol = 1.0e-13
                @test length(collect(Projection(floater, Dict("k" => NoLookbackCurve()), CashflowProjection()))) == months
            end
            @test ParYield(0.06, 5 * (1 / 12); frequency = 12).instrument.coupon_rate == 0.06
            # the schedule and the coupons agree on what is whole at the edge of the tolerance, and
            # for other number types: the payments are level, or the first one accrues its short period
            for (T, f) in (
                    (0.1666666675, 12), (0.16666666750001, 12), (Float32(1 / 12), 12), (Float32(5 / 12), 12),
                    (30 + 1 // 100000001, 1), (30 + 1 // 99999999, 1), (big"30.000000000039682", 252), (1.0e-9, 1), (1.0e-12, 12),
                )
                fixed = collect(Bond.Fixed(0.06, Periodic(f), T))
                t = first(fixed).time
                @test first(fixed).amount - (length(fixed) == 1) ≈ 0.06 * (Bond.__regular_schedule(T, f) ? 1 / f : t) atol = 1.0e-14
                @test Bond.__regular_schedule(T, f) ? t > 0.99 / f : t < 1.0e-7
            end
            # a day past a whole number of months is still a stub
            stub = collect(Bond.Fixed(0.06, Periodic(12), 1 + 1 / 365))
            @test length(stub) == 13
            @test stub[1].amount ≈ 0.06 / 365
            # a longer bond opens with a stub, so the derivative in a whole-period maturity includes
            # the accrual of a stub of length zero
            fixed_price(T) = pv(Continuous(0.03), Bond.Fixed(0.06, Periodic(12), T))
            @test ForwardDiff.derivative(fixed_price, 5.0) ≈ (fixed_price(5.0 + 1.0e-6) - fixed_price(5.0)) / 1.0e-6 rtol = 1.0e-4
            # a floater without a spread is worth par at every maturity
            ns = Yield.NelsonSiegel(1.0, 0.05, -0.02, 0.0)
            floater_price(T) = pv(Models(ns), Bond.Floating(0.0, Periodic(12), T, :index))
            @test maximum(abs(ForwardDiff.derivative(floater_price, months / 12)) for months in 1:120) < 1.0e-13
        end

        @testset "zero-spread floating leg telescopes to par on any schedule" begin
            m = fit(Spline.Linear(), ZCBYield.([0.03, 0.035, 0.041, 0.045, 0.0475], [0.5, 1.0, 2.0, 5.0, 10.0]), Fit.Bootstrap())
            for T in [0.05, 0.6, 2.3, 5.0, 5.3]
                @test pv(Models(m, Dict("k" => m)), Bond.Floating(0.0, Periodic(4), T, "k")) ≈ 1.0 atol = 1.0e-14
            end
        end

        @testset "par quotes are exactly par on stub schedules" begin
            y = Periodic(0.04, 2)
            flat = Yield.Constant(y)
            for T in [1 // 4, 2.3, 5.3]
                q = ParYield(y, T)
                @test q.price == 1.0
                @test pv(flat, q.instrument) ≈ 1.0 atol = 1.0e-14
            end
            # the quoted yield comes back as the bond's internal rate of return
            @test internal_rate_of_return(ParYield(y, 2.3)) ≈ y atol = 1.0e-6
            # CMT and OIS par quotes share the convention
            @test pv(Yield.Constant(Periodic(0.045, 2)), CMTYield(0.045, 2.3).instrument) ≈ 1.0 atol = 1.0e-14
            @test pv(Yield.Constant(Periodic(0.045, 1)), Bond.OISYield(0.045, 2.3).instrument) ≈ 1.0 atol = 1.0e-14

            # bootstrap through a stub-tenor quote alongside whole tenors
            qs = ParYield.(y, [1.0, 2.3, 4.0])
            ms = fit(Spline.Linear(), qs, Fit.Bootstrap())
            @test all(pv(ms, q.instrument) ≈ q.price for q in qs)
        end

        @testset "par and InterestRateSwap on stub tenors" begin
            c = Yield.Constant(0.04)
            # par is the IRR of the par-priced true-accrual schedule, so a flat
            # curve's rate is recovered at any maturity, stub or not
            @test par(c, 0.6; frequency = 4) ≈ Periodic(0.04, 1)
            @test par(c, 2.3; frequency = 4) ≈ Periodic(0.04, 1)
            # sub-period and whole-period behavior unchanged
            @test par(c, 0.2; frequency = 4) ≈ Periodic(0.039374942589460726, 5)
            @test par(c, 4) ≈ Periodic(0.03960780543711406, 2)
            # the annualized par *coupon* is a different quantity on a stub
            # schedule (no single compounding frequency reproduces a mixed-length
            # schedule); it is what prices the fixed leg to par
            cpn = FinanceModels.Bond.__par_coupon(c, 0.6, 4)
            @test pv(c, Bond.Fixed(cpn, Periodic(4), 0.6)) ≈ 1.0 atol = 1.0e-14

            m = fit(Spline.Linear(), ZCBYield.([0.03, 0.041, 0.045], [0.5, 2.0, 5.0]), Fit.Bootstrap())
            for T in [0.6, 2.3, 10], frequency in (1, 4)
                swap = InterestRateSwap(m, T; frequency)
                @test abs(pv(Models(m, Dict("OIS" => m)), swap)) < 1.0e-12
            end
        end

        @testset "par on whole periods is the par bond's coupon" begin
            # with a whole number of periods (or one payment at maturity) the par yield is the
            # level coupon that prices the bond at par, and needs no root search
            m = fit(Spline.Linear(), ZCBYield.([0.03, 0.041, 0.045, 0.05], [0.5, 2.0, 5.0, 30.0]), Fit.Bootstrap())
            for T in (0.25, 0.5, 1, 2, 7.5, 30), frequency in (1, 2, 4, 12)
                isinteger(T * frequency) || continue
                y = par(m, T; frequency)
                @test y.compounding == Periodic(frequency)
                @test pv(m, Bond.Fixed(rate(y), Periodic(frequency), T)) ≈ 1.0 atol = 1.0e-13
            end
            # a flat curve gives back its own rate
            c = Yield.Constant(0.04)
            for T in (1, 2, 10, 30)
                @test rate(par(c, T; frequency = 1)) ≈ 0.04 atol = 1.0e-15
            end
            @test rate(par(c, 0.2; frequency = 4)) ≈ 5 * (1.04^0.2 - 1) atol = 1.0e-15
            # a first-period maturity whose reciprocal rounds to an integer is quoted at that
            # frequency over the maturity itself, so the flat curve's rate still comes back
            y = par(Yield.Constant(0.1), 0.333333333; frequency = 1)
            @test y.compounding == Periodic(3)
            @test rate(y) ≈ 3 * (1.1^(1 / 3) - 1) atol = 1.0e-15
            # derivatives through the curve
            slope = ForwardDiff.derivative(x -> rate(par(Yield.Constant(Continuous(x)), 1 // 2; frequency = Periodic(1))), 0.0)
            @test slope ≈ 1.0 atol = 1.0e-15
            # zero and negative rates
            @test rate(par(Yield.Constant(0.0), 10)) == 0.0
            @test rate(par(Yield.Constant(-0.01), 10; frequency = 1)) ≈ -0.01 atol = 1.0e-15
        end
    end

    @testset "simple rate and forward" begin
        # Risk Managment and Financial Institutions, 5th ed. Appendix B

        maturity = [0.5, 1.0, 1.5, 2.0]
        zero = [5.0, 5.8, 6.4, 6.8] ./ 100
        zs = ZCBYield.(zero, maturity)
        variants = [
            Spline.Cubic(),
            Spline.Linear(),
            Spline.Quadratic(),
            Spline.BSpline(5),
            Spline.BSpline(3),
            Spline.BSpline(1),
            Spline.PolynomialSpline(1),
            Spline.PolynomialSpline(2),
            Spline.PolynomialSpline(3),
        ]
        @testset "Constructor $i" for (i, m) in enumerate(variants)
            # Interpolate the known zero rates to exercise every spline constructor.
            curve = Yield.Spline(m, maturity, log1p.(zero))
            @test discount(curve, 1) ≈ 1 / 1.058
            @test discount(curve, 1.5) ≈ 1 / 1.064^1.5
            @test discount(curve, 2) ≈ 1 / 1.068^2

            @test discount(curve, 0) ≈ 1
            @test discount(curve, 1) ≈ 1 / (1 + zero[2])
            @test discount(curve, 2) ≈ 1 / (1 + zero[4])^2

            @test forward(curve, 0.5, 1.0) ≈ FinanceModels.Periodic(6.6 / 100, 1) atol = 0.001
            @test forward(curve, 1.0, 1.5) ≈ FinanceModels.Periodic(7.6 / 100, 1) atol = 0.001
            @test forward(curve, 1.5, 2.0) ≈ FinanceModels.Periodic(8.0 / 100, 1) atol = 0.001
            @testset "broadcasting" begin
                @test all(discount.(curve, [1, 2]) .≈ [1 / 1.058, 1 / 1.068^2])
                @test all(accumulation.(curve, [1, 2]) .≈ [1.058, 1.068^2])
            end
        end

    end

    @testset "Forward Rates" begin
        # Risk Managment and Financial Institutions, 5th ed. Appendix B
        forwards = [0.05, 0.04, 0.03, 0.08]
        qs = ForwardYield(forwards, [1, 2, 3, 4])
        curve = fit(Spline.BSpline(1), qs, Fit.Bootstrap())


        @testset "discounts: $t" for (t, r) in enumerate(forwards)
            @test discount(curve, t) ≈ reduce((v, r) -> v / (1 + r), forwards[1:t]; init = 1.0)
        end

        # test from ActuaryUtilities

        @testset "pv with vector discount rates" begin
            cf = [100, 100]
            f(rates) = fit(Spline.Linear(), ForwardYield(rates), Fit.Bootstrap())
            f(rates, times) = fit(Spline.Linear(), ForwardYield(rates, times), Fit.Bootstrap())
            @test pv(f([0.0, 0.05]), cf) ≈ 100 / 1.0 + 100 / 1.05
            @test pv(f([0.0, 0.05]), cf) ≈ 100 / 1.0 + 100 / 1.05
            @test pv(f([0.05, 0.0]), cf) ≈ 100 / 1.05 + 100 / 1.05
            @test pv(f([0.05, 0.1]), cf) ≈ 100 / 1.05 + 100 / 1.05 / 1.1

            ts = [0.5, 1]
            @test pv(f([0.0, 0.05], ts), cf, ts) ≈ 100 / 1.0 + 100 / 1.05^0.5
            @test pv(f([0.05, 0.0], ts), cf, ts) ≈ 100 / 1.05^0.5 + 100 / 1.05^0.5
            @test pv(f([0.05, 0.1], ts), cf, ts) ≈ 100 / 1.05^0.5 + 100 / (1.05^0.5) / (1.1^0.5)

        end


        # test constructor without times
        qs = ForwardYield(forwards)

        @testset "discounts: $t" for (t, r) in enumerate(forwards)
            @test discount(curve, t) ≈ reduce((v, r) -> v / (1 + r), forwards[1:t]; init = 1.0)
        end

        @test accumulation(curve, 0, 1) ≈ 1.05
        @test accumulation(curve, 1, 2) ≈ 1.04
        @test accumulation(curve, 0, 2) ≈ 1.04 * 1.05

        @testset "broadcasting" begin
            @test all(accumulation.(curve, [1, 2]) .≈ [1.05, 1.04 * 1.05])
            @test all(discount.(curve, [1, 2]) .≈ 1 ./ [1.05, 1.04 * 1.05])
        end

        # test construction using vector of reals and of Rates
        curve_c = let
            qs = ForwardYield(Continuous.(forwards), [1, 2, 3, 4])
            fit(Spline.BSpline(1), qs, Fit.Bootstrap())
        end
        @test discount(curve, 1) > discount(curve_c, 1)


        # addition / subtraction (continuous zero-rate space → multiplicative DFs)
        @test discount(curve + 0.1, 1) ≈ discount(curve, 1) * discount(Yield.Constant(0.1), 1)
        @test discount(curve - 0.03, 1) ≈ discount(curve, 1) / discount(Yield.Constant(0.03), 1)


        @testset "with specified non integer timepoints" begin
            i = [0.0, 0.05]
            times = [0.5, 1.5]
            qs = ForwardYield(i, times)
            m = fit(Spline.Linear(), qs, Fit.Bootstrap())
            @test discount(m, 0.5) ≈ 1 / 1.0^0.5
            @test discount(m, 1.5) ≈ 1 / 1.0^0.5 / 1.05^1

        end

    end

    @testset "forwardcurve" begin
        maturity = [0.5, 1.0, 1.5, 2.0]
        zeros = [5.0, 5.8, 6.4, 6.8] ./ 100
        qs = ZCBYield.(zeros, maturity)
        curve = fit(Spline.BSpline(1), qs, Fit.Bootstrap())

        fwd = Yield.ForwardStarting(curve, 1.0)
        @test discount(fwd, 0) ≈ 1
        @test discount(fwd, 0.5) ≈ discount(curve, 1, 1.5)
        @test discount(fwd, 1) ≈ discount(curve, 1, 2)
        @test accumulation(fwd, 1) ≈ accumulation(curve, 1, 2)

        @test zero(fwd, 1) ≈ forward(curve, 1, 2)
    end


    @testset "actual cmt treasury" begin
        # Fabozzi 5-5,5-6
        cmt = [5.25, 5.5, 5.75, 6.0, 6.25, 6.5, 6.75, 6.8, 7.0, 7.1, 7.15, 7.2, 7.3, 7.35, 7.4, 7.5, 7.6, 7.6, 7.7, 7.8] ./ 100
        mats = collect(0.5:0.5:10.0)
        qs = CMTYield.(cmt, mats)
        target_raw = [5.25, 5.5, 5.76, 6.02, 6.28, 6.55, 6.82, 6.87, 7.09, 7.2, 7.26, 7.31, 7.43, 7.48, 7.54, 7.67, 7.8, 7.79, 7.93, 8.07] ./ 100
        targets = Periodic(2).(target_raw)   # semiannual bond-equivalent, as the quotes are

        curves = [
            fit(Spline.Linear(), qs, Fit.Bootstrap()),
            fit(Spline.BSpline(1), qs, Fit.Bootstrap()),
        ]

        @testset "curve bootstrapping choices" for curve in curves
            @testset "Fabozzi bootstrapped rates" for (r, mat, target) in zip(cmt, mats, targets)
                @test zero(curve, mat) ≈ target atol = 0.00005
            end
        end

        # Hull, problem 4.34
        cmt = [4.0816, 5.1813, 5.4986, 5.862] ./ 100
        mats = [0.5, 1.0, 1.5, 2.0]
        curve = fit(Spline.Linear(), CMTYield.(cmt, mats), Fit.Bootstrap())
        targets = Continuous.([4.0405, 5.1293, 5.4429, 5.8085] ./ 100)
        @testset "Hull bootstrapped rates" for (r, mat, target) in zip(cmt, mats, targets)
            @test zero(curve, mat) ≈ target atol = 1.0e-6
        end

        # test that showing the curve doesn't error
        @test length(repr(curve)) > 0

    end

    @testset "CMT quotes of six months or less" begin
        # 5% three months before the last coupon: 1.025 is due and 0.0125 has accrued on par
        @test CMTYield(0.05, 0.25).price ≈ 1.0125 / 1.025
        @test CMTYield(0.05, 0.5).price ≈ 1 / 1.025
        @test CMTYield(Continuous(0.05), 0.25).price == CMTYield(Periodic(2)(Continuous(0.05)), 0.25).price
        # one basis at every maturity: a flat curve has one yield at whole periods, and the quote
        # just after six months is the quote at six months
        flat = Yield.Constant(Periodic(0.05, 2))
        @test all(implied_quote(flat, CMTYield, t) ≈ 0.05 for t in (0.5, 1, 1.5, 10))
        @test implied_quote(flat, CMTYield, 0.5 + 1.0e-9) ≈ implied_quote(flat, CMTYield, 0.5 - 1.0e-9) atol = 1.0e-9
        @test CMTYield(0.05, 1) == ParYield(0.05, 1)
        # one element type for a curve's quotes
        @test isconcretetype(eltype(CMTYield.([0.05, 0.05, 0.05], [1 / 12, 0.5, 10.0])))
        # Treasury quotes published before December 2021: simple interest, the same at six months
        @test ZCBPrice(1 / (1 + 0.05 * 0.5), 0.5).price == CMTYield(0.05, 0.5).price
    end

    @testset "OIS" begin
        ois = [1.8, 2.0, 2.2, 2.5, 3.0, 4.0] ./ 100
        mats = [1 / 12, 1 / 4, 1 / 2, 1, 2, 5]
        qs = OISYield.(ois, mats)
        targets = Continuous.([0.017987, 0.01995, 0.02188, 0.024693, 0.029994, 0.040401])

        curve = fit(Spline.Linear(), qs, Fit.Bootstrap())
        @testset "bootstrapped rates" for (mat, target) in zip(mats, targets)
            @test zero(curve, mat) ≈ target atol = 0.001
        end
        curve = fit(Spline.BSpline(1), qs, Fit.Bootstrap())
        @testset "bootstrapped rates" for (mat, target) in zip(mats, targets)
            @test zero(curve, mat) ≈ target atol = 0.001
        end
    end

    @testset "par" begin
        @testset "first payment logic" begin
            ct = Bond.coupon_times
            @test ct(0.5, 1) ≈ 0.5:1:0.5
            @test ct(1.5, 1) ≈ 0.5:1:1.5
            @test ct(0.75, 1) ≈ 0.75:1:0.75
            @test ct(1, 1) ≈ 1:1:1
            @test ct(1, 2) ≈ 0.5:0.5:1.0
            @test ct(0.5, 2) ≈ 0.5:0.5:0.5
            @test ct(1.5, 2) ≈ 0.5:0.5:1.5
        end

        # https://quant.stackexchange.com/questions/57608/how-to-compute-par-yield-from-zero-rate-curve
        c = fit(Spline.BSpline(1), ZCBYield.(Continuous.([0.02, 0.025, 0.03, 0.035]), 0.5:0.5:2), Fit.Bootstrap())
        @test FinanceModels.par(c, 2) ≈ Periodic(0.03508591, 2) atol = 0.000001

        c = Yield.Constant(0.04)
        @testset "misc combinations" for t in 0.5:0.5:5
            @test FinanceModels.par(c, t; frequency = 1) ≈ FinanceModels.Periodic(0.04, 1)
            @test FinanceModels.par(c, t) ≈ FinanceModels.Periodic(0.04, 1)
            @test FinanceModels.par(c, t, frequency = 4) ≈ FinanceModels.Periodic(0.04, 1)
        end

        @test FinanceModels.par(c, 0.6) ≈ FinanceModels.Periodic(0.04, 1)

        @testset "round trip" begin
            maturity = collect(1:10)

            pars = [6.0, 8.0, 9.5, 10.5, 11.0, 11.25, 11.38, 11.44, 11.48, 11.5] ./ 100

            curve = fit(Spline.BSpline(1), ParYield.(pars, maturity), Fit.Bootstrap())

            for (p, m) in zip(pars, maturity)
                @test par(curve, m) ≈ Periodic(p, 2) atol = 0.001
            end
        end


    end

    @testset "negative rate bootstrapping" begin
        # EUR/CHF/JPY-style negative rates: discount factors > 1
        neg_rates = [-0.005, -0.003, -0.001, 0.002, 0.005]
        mats = [1.0, 2.0, 3.0, 5.0, 10.0]
        qs = ZCBYield.(neg_rates, mats)

        curve = fit(Spline.Linear(), qs, Fit.Bootstrap())

        @testset "negative rate round-trip at t=$m" for (r, m) in zip(neg_rates, mats)
            @test zero(curve, m) ≈ Periodic(r, 1) atol = 0.0001
        end

        # discount factors should be > 1 for negative rates
        @test discount(curve, 1.0) > 1.0
        @test discount(curve, 2.0) > 1.0
    end

end


@testset "spline fit curves" begin


    @testset "short curve" begin
        # exact to 1e-12 only when asked: the default stopping rule (gradient norm 1e-8)
        # leaves about 1e-9 in the zero rate, and where in that band a solve stops
        # depends on the optimizer's iterates
        tight = (; g_tol = 1.0e-14)
        zs = ZCBYield.([0.0, 0.05], [1, 2])
        z = fit(Spline.Cubic(), zs; solve_kwargs = tight)

        @test isapprox(zero(z, 1), Periodic(0.0, 1); atol = 1.0e-12)
        @test discount(z, 1) ≈ 1.0
        @test zero(z, 2) ≈ Periodic(0.05, 1)

        # test no times constructor
        zs = ZCBYield([0.0, 0.05])
        z = fit(Spline.Cubic(), zs; solve_kwargs = tight)
        @test isapprox(zero(z, 1), Periodic(0.0, 1); atol = 1.0e-12)
        @test discount(z, 1) ≈ 1.0
        @test zero(z, 2) ≈ Periodic(0.05, 1)
    end

    @testset "Salomon Understanding the Yield Curve Pt 1 Figure 9" begin
        maturity = collect(1:10)

        par = [6.0, 8.0, 9.5, 10.5, 11.0, 11.25, 11.38, 11.44, 11.48, 11.5] ./ 100
        spot = [6.0, 8.08, 9.72, 10.86, 11.44, 11.71, 11.83, 11.88, 11.89, 11.89] ./ 100

        # the forwards for 7+ have been adjusted from the table - perhaps rounding issues are exacerbated
        # in the text? forwards for <= 6 matched so reasonably confident that the algo is correct
        # fwd = [6.,10.2,13.07,14.36,13.77,13.1,12.55,12.2,11.97,11.93] ./ 100 # from text
        fwd = [6.0, 10.2, 13.07, 14.36, 13.77, 13.1, 12.61, 12.14, 12.05, 11.84] ./ 100  # modified

        rs = FinanceModels.ParYield.(Periodic(1).(par), maturity)
        m = fit(Spline.Cubic(), rs)
        @testset "quadratic UTYC Figure 9 par -> spot : $mat" for mat in maturity
            @test zero(m, mat) ≈ Periodic(spot[mat], 1) atol = 0.0001
            @test forward(m, mat - 1) ≈ FinanceModels.Periodic(fwd[mat], 1) atol = 0.0001
        end

        m = fit(Spline.Linear(), rs)

        @testset "linear UTYC Figure 9 par -> spot : $mat" for mat in maturity
            @test zero(m, mat) ≈ Periodic(spot[mat], 1) atol = 0.0001
            @test forward(m, mat - 1) ≈ FinanceModels.Periodic(fwd[mat], 1) atol = 0.0001
        end

    end

    @testset "Hull" begin
        # Par Yield, pg 85

        c = ParYield.(FinanceModels.Periodic.([0.0687, 0.0687], 2), [2, 3])

        m = fit(Spline.Linear(), c)
        @test FinanceModels.par(m, 2) ≈ FinanceModels.Periodic(0.0687, 2) atol = 0.00001

    end

    @testset "simple rate and forward" begin
        # Risk Managment and Financial Institutions, 5th ed. Appendix B

        maturity = [0.5, 1.0, 1.5, 2.0]
        zero = [5.0, 5.8, 6.4, 6.8] ./ 100
        zs = ZCBYield.(zero, maturity)
        variants = [
            Spline.Cubic(),
            Spline.Linear(),
            Spline.Quadratic(),
            Spline.BSpline(5),
            Spline.BSpline(3),
            Spline.BSpline(1),
            Spline.PolynomialSpline(1),
            Spline.PolynomialSpline(2),
            Spline.PolynomialSpline(3),
        ]
        @testset "Constructor $i" for (i, m) in enumerate(variants)
            curve = fit(m, zs)
            @test discount(curve, 1) ≈ 1 / 1.058
            @test discount(curve, 1.5) ≈ 1 / 1.064^1.5
            @test discount(curve, 2) ≈ 1 / 1.068^2

            @test discount(curve, 0) ≈ 1
            @test discount(curve, 1) ≈ 1 / (1 + zero[2])
            @test discount(curve, 2) ≈ 1 / (1 + zero[4])^2

            @test forward(curve, 0.5, 1.0) ≈ FinanceModels.Periodic(6.6 / 100, 1) atol = 0.001
            @test forward(curve, 1.0, 1.5) ≈ FinanceModels.Periodic(7.6 / 100, 1) atol = 0.001
            @test forward(curve, 1.5, 2.0) ≈ FinanceModels.Periodic(8.0 / 100, 1) atol = 0.001
            @testset "broadcasting" begin
                @test all(discount.(curve, [1, 2]) .≈ [1 / 1.058, 1 / 1.068^2])
                @test all(accumulation.(curve, [1, 2]) .≈ [1.058, 1.068^2])
            end
        end

    end

    @testset "Forward Rates" begin
        # Risk Managment and Financial Institutions, 5th ed. Appendix B
        forwards = [0.05, 0.04, 0.03, 0.08]
        qs = ForwardYield(forwards, [1, 2, 3, 4])
        curve = fit(Spline.Cubic(), qs)


        @testset "discounts: $t" for (t, r) in enumerate(forwards)
            @test discount(curve, t) ≈ reduce((v, r) -> v / (1 + r), forwards[1:t]; init = 1.0)
        end

        # test from ActuaryUtilities

        @testset "pv with vector discount rates" begin
            cf = [100, 100]
            f(rates) = fit(Spline.Linear(), ForwardYield(rates))
            f(rates, times) = fit(Spline.Linear(), ForwardYield(rates, times))
            @test pv(f([0.0, 0.05]), cf) ≈ 100 / 1.0 + 100 / 1.05
            @test pv(f([0.0, 0.05]), cf) ≈ 100 / 1.0 + 100 / 1.05
            @test pv(f([0.05, 0.0]), cf) ≈ 100 / 1.05 + 100 / 1.05
            @test pv(f([0.05, 0.1]), cf) ≈ 100 / 1.05 + 100 / 1.05 / 1.1

            ts = [0.5, 1]
            @test pv(f([0.0, 0.05], ts), cf, ts) ≈ 100 / 1.0 + 100 / 1.05^0.5
            @test pv(f([0.05, 0.0], ts), cf, ts) ≈ 100 / 1.05^0.5 + 100 / 1.05^0.5
            @test pv(f([0.05, 0.1], ts), cf, ts) ≈ 100 / 1.05^0.5 + 100 / (1.05^0.5) / (1.1^0.5)

        end


        # test constructor without times
        qs = ForwardYield(forwards)

        @testset "discounts: $t" for (t, r) in enumerate(forwards)
            @test discount(curve, t) ≈ reduce((v, r) -> v / (1 + r), forwards[1:t]; init = 1.0)
        end

        @test accumulation(curve, 0, 1) ≈ 1.05
        @test accumulation(curve, 1, 2) ≈ 1.04
        @test accumulation(curve, 0, 2) ≈ 1.04 * 1.05

        @testset "broadcasting" begin
            @test all(accumulation.(curve, [1, 2]) .≈ [1.05, 1.04 * 1.05])
            @test all(discount.(curve, [1, 2]) .≈ 1 ./ [1.05, 1.04 * 1.05])
        end

        # test construction using vector of reals and of Rates
        curve_c = let
            qs = ForwardYield(Continuous.(forwards), [1, 2, 3, 4])
            fit(Spline.Cubic(), qs)
        end
        @test discount(curve, 1) > discount(curve_c, 1)


        # addition / subtraction (continuous zero-rate space → multiplicative DFs)
        @test discount(curve + 0.1, 1) ≈ discount(curve, 1) * discount(Yield.Constant(0.1), 1)
        @test discount(curve - 0.03, 1) ≈ discount(curve, 1) / discount(Yield.Constant(0.03), 1)


        @testset "with specified non integer timepoints" begin
            i = [0.0, 0.05]
            times = [0.5, 1.5]
            qs = ForwardYield(i, times)
            m = fit(Spline.Linear(), qs)
            @test discount(m, 0.5) ≈ 1 / 1.0^0.5
            @test discount(m, 1.5) ≈ 1 / 1.0^0.5 / 1.05^1

        end

    end

    @testset "forwardcurve" begin
        maturity = [0.5, 1.0, 1.5, 2.0]
        zeros = [5.0, 5.8, 6.4, 6.8] ./ 100
        qs = ZCBYield.(zeros, maturity)
        curve = fit(Spline.Cubic(), qs)

        fwd = Yield.ForwardStarting(curve, 1.0)
        @test discount(fwd, 0) ≈ 1
        @test discount(fwd, 0.5) ≈ discount(curve, 1, 1.5)
        @test discount(fwd, 1) ≈ discount(curve, 1, 2)
        @test accumulation(fwd, 1) ≈ accumulation(curve, 1, 2)

        @test zero(fwd, 1) ≈ forward(curve, 1, 2)
    end


    @testset "actual cmt treasury" begin
        # Fabozzi 5-5,5-6
        cmt = [5.25, 5.5, 5.75, 6.0, 6.25, 6.5, 6.75, 6.8, 7.0, 7.1, 7.15, 7.2, 7.3, 7.35, 7.4, 7.5, 7.6, 7.6, 7.7, 7.8] ./ 100
        mats = collect(0.5:0.5:10.0)
        qs = CMTYield.(cmt, mats)
        target_raw = [5.25, 5.5, 5.76, 6.02, 6.28, 6.55, 6.82, 6.87, 7.09, 7.2, 7.26, 7.31, 7.43, 7.48, 7.54, 7.67, 7.8, 7.79, 7.93, 8.07] ./ 100
        targets = Periodic(2).(target_raw)   # semiannual bond-equivalent, as the quotes are

        curves = [
            fit(Spline.Linear(), qs),
            fit(Spline.Quadratic(), qs),
            fit(Spline.Cubic(), qs),
        ]

        @testset "curve bootstrapping choices" for curve in curves
            @testset "Fabozzi bootstrapped rates" for (r, mat, target) in zip(cmt, mats, targets)
                @test zero(curve, mat) ≈ target atol = 0.00005
            end
        end

        # Hull, problem 4.34
        cmt = [4.0816, 5.1813, 5.4986, 5.862] ./ 100
        mats = [0.5, 1.0, 1.5, 2.0]
        curve = fit(Spline.Linear(), CMTYield.(cmt, mats))
        targets = Continuous.([4.0405, 5.1293, 5.4429, 5.8085] ./ 100)
        @testset "Hull bootstrapped rates" for (r, mat, target) in zip(cmt, mats, targets)
            @test zero(curve, mat) ≈ target atol = 1.0e-6
        end

        # test that showing the curve doesn't error
        @test length(repr(curve)) > 0

    end

    @testset "OIS" begin
        targets = Continuous.([0.017987, 0.01995, 0.02188, 0.024693, 0.029994, 0.040401])
        ois = [1.8, 2.0, 2.2, 2.5, 3.0, 4.0] ./ 100
        mats = [1 / 12, 1 / 4, 1 / 2, 1, 2, 5]
        qs = OISYield.(ois, mats)

        curve = fit(Spline.Linear(), qs)
        @testset "bootstrapped rates" for (mat, target) in zip(mats, targets)
            @test zero(curve, mat) ≈ target atol = 0.001
        end
        curve = fit(Spline.Cubic(), qs)
        @testset "bootstrapped rates" for (mat, target) in zip(mats, targets)
            @test zero(curve, mat) ≈ target atol = 0.001
        end
    end

    @testset "par" begin
        @testset "first payment logic" begin
            ct = Bond.coupon_times
            @test ct(0.5, 1) ≈ 0.5:1:0.5
            @test ct(1.5, 1) ≈ 0.5:1:1.5
            @test ct(0.75, 1) ≈ 0.75:1:0.75
            @test ct(1, 1) ≈ 1:1:1
            @test ct(1, 2) ≈ 0.5:0.5:1.0
            @test ct(0.5, 2) ≈ 0.5:0.5:0.5
            @test ct(1.5, 2) ≈ 0.5:0.5:1.5
        end

        # https://quant.stackexchange.com/questions/57608/how-to-compute-par-yield-from-zero-rate-curve
        c = fit(Spline.Cubic(), ZCBYield.(Continuous.([0.02, 0.025, 0.03, 0.035]), 0.5:0.5:2))
        @test FinanceModels.par(c, 2) ≈ Periodic(0.03508591, 2) atol = 0.000001

        c = Yield.Constant(0.04)
        @testset "misc combinations" for t in 0.5:0.5:5
            @test FinanceModels.par(c, t; frequency = 1) ≈ FinanceModels.Periodic(0.04, 1)
            @test FinanceModels.par(c, t) ≈ FinanceModels.Periodic(0.04, 1)
            @test FinanceModels.par(c, t, frequency = 4) ≈ FinanceModels.Periodic(0.04, 1)
        end

        @test FinanceModels.par(c, 0.6) ≈ FinanceModels.Periodic(0.04, 1)

        @testset "round trip" begin
            maturity = collect(1:10)

            pars = [6.0, 8.0, 9.5, 10.5, 11.0, 11.25, 11.38, 11.44, 11.48, 11.5] ./ 100

            curve = fit(Spline.Cubic(), ParYield.(pars, maturity))

            for (p, m) in zip(pars, maturity)
                @test par(curve, m) ≈ Periodic(p, 2) atol = 0.001
            end
        end


    end

end
