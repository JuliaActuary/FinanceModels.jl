using Random
using ForwardDiff

include("helpers/black_reference.jl")   # `black_reference`, also used in Equity.jl

struct TestStochasticModel <: AbstractStochasticModel
    initial::Float64
end

FinanceModels.__sim_initial_rate(m::TestStochasticModel) = m.initial
FinanceModels.__step(::TestStochasticModel, r, dt, sqrt_dt, Z, t, ::Nothing, j) = r

# A custom model whose cache is defined on the step length and count, and whose state is the calendar
# time its step ends at: the step's start time, as the simulation passes it, plus the step length.
struct ClockStochasticModel <: AbstractStochasticModel end

FinanceModels.__sim_initial_rate(::ClockStochasticModel) = 0.0
FinanceModels.__sim_cache(::ClockStochasticModel, dt, n_steps) = (; dt, n_steps)
FinanceModels.__step(::ClockStochasticModel, r, dt, sqrt_dt, Z, t, cache, j) = t + cache.dt

# A 2% curve with a spread that applies only between two times. Its forward is a plain number
# outside them, whatever the spread's type; its discount factors past `from` carry the spread's.
struct SpreadCurve{S} <: FinanceModels.Yield.AbstractYieldModel
    spread::S
    from::Float64
    to::Float64
end
FinanceCore.discount(c::SpreadCurve, t) = exp(-(0.02 * t + c.spread * (clamp(t, c.from, c.to) - c.from)))
FinanceModels.Yield.force_of_interest(c::SpreadCurve, t) = c.from <= t < c.to ? 0.02 + c.spread : 0.02

@testset "Stochastic Models" begin

    @testset "Vasicek" begin
        # Vasicek parameters from Brigo & Mercurio example
        a, b, σ, r0 = 0.136, 0.0168, 0.0119, 0.01
        v = ShortRate.Vasicek(a, b, σ, Continuous(r0))

        @testset "discount (closed-form ZCB)" begin
            # Verify against hand-computed values
            # B(T) = (1 - exp(-a*T))/a
            # lnA = (B-T)*(a^2*b - 0.5*σ^2)/a^2 - σ^2*B^2/(4a)
            # P = exp(lnA - B*r0)
            T = 5.0
            B = (1 - exp(-a * T)) / a
            lnA = (B - T) * (a^2 * b - 0.5 * σ^2) / a^2 - σ^2 * B^2 / (4a)
            expected = exp(lnA - B * r0)
            @test discount(v, T) ≈ expected

            # discount at time 0 should be 1
            @test discount(v, 0.0) ≈ 1.0

            # discount should be positive and ≤ 1 for reasonable rates
            @test 0 < discount(v, 10.0) < 1
        end

        @testset "zero, forward, par derived from discount" begin
            z = zero(v, 5.0)
            @test z isa FinanceCore.Rate
            @test FinanceCore.rate(z) > 0

            f = forward(v, 2.0, 3.0)
            @test f isa FinanceCore.Rate

            p = par(v, 5.0)
            @test p isa FinanceCore.Rate
        end

        @testset "present_value with fixed bond" begin
            bond = Bond.Fixed(0.05, Periodic(2), 10)
            pv_val = present_value(v, bond)
            @test pv_val > 0

            # A bond paying 5% coupons discounted at ~1-2% should be worth more than par
            @test pv_val > 1.0
        end

        @testset "simulate" begin
            rng = Random.MersenneTwister(42)
            scenarios = simulate(v; n_scenarios = 50, timestep = 1 / 12, horizon = 10.0, rng)
            @test length(scenarios) == 50
            @test scenarios[1] isa RatePath

            # Each scenario should function as a yield model
            @test discount(scenarios[1], 5.0) > 0
            @test discount(scenarios[1], 0.0) ≈ 1.0

            # PV per scenario should work
            bond = Bond.Fixed(0.05, Periodic(2), 5)
            pv1 = present_value(scenarios[1], bond)
            @test pv1 > 0
        end

        @testset "pv_mc" begin
            rng = Random.MersenneTwister(123)
            bond = Bond.Fixed(0.05, Periodic(2), 5)
            mc_pv = pv_mc(v, bond; n_scenarios = 500, timestep = 1 / 12, rng)
            analytical_pv = present_value(v, bond)

            # MC estimate should be in the ballpark of analytical
            @test mc_pv ≈ analytical_pv rtol = 0.05
        end

        @testset "mean reversion" begin
            # With high mean reversion, long-term rate should approach b
            v_strong = ShortRate.Vasicek(2.0, 0.05, 0.01, Continuous(0.1))
            z_long = zero(v_strong, 30.0)
            @test abs(FinanceCore.rate(z_long) - 0.05) < 0.01
        end
    end

    @testset "CoxIngersollRoss" begin
        a, b, σ, r0 = 0.3, 0.05, 0.1, 0.03
        cir = ShortRate.CoxIngersollRoss(a, b, σ, Continuous(r0))

        @testset "discount (closed-form ZCB)" begin
            # Verify against CIR formula
            T = 5.0
            γ = sqrt(a^2 + 2σ^2)
            expγT = exp(γ * T)
            denom = (γ + a) * (expγT - 1) + 2γ
            B = 2(expγT - 1) / denom
            A = (2γ * exp((a + γ) * T / 2) / denom)^(2a * b / σ^2)
            expected = A * exp(-B * r0)
            @test discount(cir, T) ≈ expected

            @test discount(cir, 0.0) ≈ 1.0
            @test 0 < discount(cir, 10.0) < 1
        end

        @testset "zero, forward, par" begin
            @test zero(cir, 5.0) isa FinanceCore.Rate
            @test forward(cir, 2.0, 3.0) isa FinanceCore.Rate
            @test par(cir, 5.0) isa FinanceCore.Rate
        end

        @testset "present_value with fixed bond" begin
            bond = Bond.Fixed(0.04, Periodic(2), 10)
            pv_val = present_value(cir, bond)
            @test pv_val > 0
        end

        @testset "simulate" begin
            rng = Random.MersenneTwister(42)
            scenarios = simulate(cir; n_scenarios = 50, timestep = 1 / 12, horizon = 10.0, rng)
            @test length(scenarios) == 50

            # CIR rates should stay non-negative (with Feller condition: 2ab > σ²)
            # We just check the paths produce valid discounts
            @test discount(scenarios[1], 5.0) > 0
        end

        @testset "pv_mc" begin
            rng = Random.MersenneTwister(456)
            bond = Bond.Fixed(0.04, Periodic(2), 5)
            mc_pv = pv_mc(cir, bond; n_scenarios = 500, timestep = 1 / 12, rng)
            analytical_pv = present_value(cir, bond)
            @test mc_pv ≈ analytical_pv rtol = 0.1
        end
    end

    @testset "HullWhite" begin
        curve = Yield.Constant(0.03)
        hw = ShortRate.HullWhite(0.1, 0.01, curve)

        @testset "discount matches initial curve" begin
            # Hull-White should match the initial term structure
            for T in [1.0, 5.0, 10.0, 20.0]
                @test discount(hw, T) ≈ discount(curve, T)
            end
        end

        @testset "zero, forward, par" begin
            @test zero(hw, 5.0) isa FinanceCore.Rate
            @test forward(hw, 2.0, 3.0) isa FinanceCore.Rate
            @test par(hw, 5.0) isa FinanceCore.Rate
        end

        @testset "present_value" begin
            bond = Bond.Fixed(0.04, Periodic(2), 10)
            pv_hw = present_value(hw, bond)
            pv_curve = present_value(curve, bond)
            @test pv_hw ≈ pv_curve
        end

        @testset "simulate" begin
            rng = Random.MersenneTwister(42)
            scenarios = simulate(hw; n_scenarios = 50, timestep = 1 / 12, horizon = 10.0, rng)
            @test length(scenarios) == 50
            @test discount(scenarios[1], 0.0) ≈ 1.0
        end
    end

    @testset "fit" begin
        # Fit Vasicek to ZCB yields
        quotes = ZCBYield.([0.02, 0.025, 0.03], [1, 5, 10])
        v0 = ShortRate.Vasicek(0.1, 0.02, 0.01, Continuous(0.01))
        v_fit = fit(v0, quotes)

        @test v_fit isa ShortRate.Vasicek
        # The fitted model should reprice the quotes reasonably well
        for q in quotes
            pv_fit = present_value(v_fit, q.instrument)
            @test pv_fit ≈ q.price rtol = 0.01
        end
    end

    @testset "Hull-White ZCB options" begin
        # Reference: Hull "Options, Futures, and Other Derivatives" Technical Note 31
        # a=0.08, σ=0.01, flat 10% continuous, T=1, S=5, L=100, K=68
        hw_hull = ShortRate.HullWhite(0.08, 0.01, Yield.Constant(Continuous(0.1)))

        @testset "Hull textbook example" begin
            call_price = present_value(hw_hull, Option.ZCBCall(1.0, 5.0, 0.68))
            # Hull gives call ≈ 0.00439 per unit (0.439 per 100 face)
            @test call_price ≈ 0.00439 atol = 0.0005
        end

        @testset "tf-quant-finance reference (a=0.03, σ=0.02, flat 1%)" begin
            # Reference: google/tf-quant-finance zero_coupon_bond_option_test.py
            hw_tf = ShortRate.HullWhite(0.03, 0.02, Yield.Constant(Continuous(0.01)))

            # T=1, S=5, K = P(0,5)/P(0,1) (ATM forward)
            K1 = exp(-0.01 * 5) / exp(-0.01 * 1)
            call1 = present_value(hw_tf, Option.ZCBCall(1.0, 5.0, K1))
            @test call1 ≈ 0.02817777 atol = 1.0e-5

            # T=2, S=4, K = P(0,4)/P(0,2) (ATM forward)
            K2 = exp(-0.01 * 4) / exp(-0.01 * 2)
            call2 = present_value(hw_tf, Option.ZCBCall(2.0, 4.0, K2))
            @test call2 ≈ 0.02042677 atol = 1.0e-5
        end

        @testset "put-call parity" begin
            # Call - Put = P(0,S) - K·P(0,T) for ZCB options
            hw_pcp = ShortRate.HullWhite(0.1, 0.015, Yield.Constant(Continuous(0.05)))
            T, S, K = 1.0, 5.0, 0.75
            call = present_value(hw_pcp, Option.ZCBCall(T, S, K))
            put = present_value(hw_pcp, Option.ZCBPut(T, S, K))
            P0S = discount(hw_pcp, S)
            P0T = discount(hw_pcp, T)
            @test call - put ≈ P0S - K * P0T atol = 1.0e-10
        end
    end

    @testset "Hull-White caps and floors" begin
        # Reference: google/tf-quant-finance cap_floor_test.py
        # a=0.03, σ=0.02, flat 1% continuous, quarterly, 1-year cap, notional=1 (per unit)
        hw_cap = ShortRate.HullWhite(0.03, 0.02, Yield.Constant(Continuous(0.01)))

        @testset "tf-quant-finance cap reference values" begin
            # Strike 1%, quarterly, 1-year cap
            # tf-quant-finance expected: 0.4072088281493774 for notional=100
            # Our Cap is per unit notional, so expected = 0.004072088...
            cap_1pct = present_value(hw_cap, Option.Cap(0.01, 4, 1.0))
            @test cap_1pct * 100 ≈ 0.40720883 atol = 0.001

            # Strike 2%
            cap_2pct = present_value(hw_cap, Option.Cap(0.02, 4, 1.0))
            @test cap_2pct * 100 ≈ 0.14283513 atol = 0.001

            # Strike 3%
            cap_3pct = present_value(hw_cap, Option.Cap(0.03, 4, 1.0))
            @test cap_3pct * 100 ≈ 0.03980642 atol = 0.001
        end

        @testset "cap-floor parity" begin
            # Cap(K) - Floor(K) = forward swap value
            # = P(0,τ) - P(0,Nτ) - K·τ·Σ_{i=2}^{N} P(0,iτ)
            hw_cf = ShortRate.HullWhite(0.1, 0.015, Yield.Constant(Continuous(0.05)))
            strike = 0.05
            freq = 2
            mat = 5.0
            τ = 1.0 / freq
            n_periods = round(Int, mat * freq)

            cap = present_value(hw_cf, Option.Cap(strike, freq, mat))
            flr = present_value(hw_cf, Option.Floor(strike, freq, mat))

            # Compute the forward swap value from the curve
            annuity = sum(discount(hw_cf, i * τ) for i in 2:n_periods)
            swap_value = discount(hw_cf, τ) - discount(hw_cf, n_periods * τ) - strike * τ * annuity
            @test cap - flr ≈ swap_value atol = 1.0e-8
        end

        @testset "cap increases with volatility" begin
            hw_lo = ShortRate.HullWhite(0.1, 0.005, Yield.Constant(Continuous(0.03)))
            hw_hi = ShortRate.HullWhite(0.1, 0.02, Yield.Constant(Continuous(0.03)))
            cap_lo = present_value(hw_lo, Option.Cap(0.03, 4, 2.0))
            cap_hi = present_value(hw_hi, Option.Cap(0.03, 4, 2.0))
            @test cap_hi > cap_lo
        end
    end

    @testset "Hull-White swaptions" begin
        # Reference: google/tf-quant-finance swaption_test.py
        # a=0.03, σ=0.02, flat 1% continuous, 1y into 1y quarterly, fixed rate 1.1%
        hw_sw = ShortRate.HullWhite(0.03, 0.02, Yield.Constant(Continuous(0.01)))

        @testset "tf-quant-finance swaption reference values" begin
            # Payer swaption: expiry=1, swap maturity=2, strike=0.011, quarterly
            # tf-quant-finance expected: 0.7163243383624043 for notional=100
            payer = Option.Swaption(1.0, 2.0, 0.011, 4; payer = true)
            payer_price = present_value(hw_sw, payer)
            @test payer_price * 100 ≈ 0.71632434 atol = 0.01

            # Receiver swaption
            # tf-quant-finance expected: 0.813482544626056 for notional=100
            receiver = Option.Swaption(1.0, 2.0, 0.011, 4; payer = false)
            receiver_price = present_value(hw_sw, receiver)
            @test receiver_price * 100 ≈ 0.81348254 atol = 0.01
        end

        @testset "put-call parity for swaptions" begin
            # Payer - Receiver = PV of forward swap
            hw_pcp = ShortRate.HullWhite(0.1, 0.015, Yield.Constant(Continuous(0.05)))
            expiry = 1.0
            swap_mat = 6.0
            strike = 0.05
            freq = 2
            τ = 1.0 / freq

            payer = present_value(hw_pcp, Option.Swaption(expiry, swap_mat, strike, freq; payer = true))
            receiver = present_value(hw_pcp, Option.Swaption(expiry, swap_mat, strike, freq; payer = false))

            # Compute the forward swap value from the curve
            n_payments = round(Int, (swap_mat - expiry) * freq)
            payment_times = [expiry + i * τ for i in 1:n_payments]
            annuity = sum(discount(hw_pcp, Ti) for Ti in payment_times)
            fwd_swap = discount(hw_pcp, expiry) - discount(hw_pcp, swap_mat) - strike * τ * annuity
            @test payer - receiver ≈ fwd_swap atol = 1.0e-6
        end

        @testset "swaption increases with volatility" begin
            hw_lo = ShortRate.HullWhite(0.1, 0.005, Yield.Constant(Continuous(0.03)))
            hw_hi = ShortRate.HullWhite(0.1, 0.02, Yield.Constant(Continuous(0.03)))
            sw_lo = present_value(hw_lo, Option.Swaption(1.0, 6.0, 0.03, 2))
            sw_hi = present_value(hw_hi, Option.Swaption(1.0, 6.0, 0.03, 2))
            @test sw_hi > sw_lo
        end
    end

    @testset "Hull-White fit to swaptions" begin
        # Demonstrate that fit() works for Hull-White with derivative quotes
        hw0 = ShortRate.HullWhite(0.05, 0.01, Yield.Constant(Continuous(0.03)))

        # Generate "market" swaption prices from a known model
        hw_true = ShortRate.HullWhite(0.1, 0.015, Yield.Constant(Continuous(0.03)))
        instruments = [
            Option.Swaption(1.0, 6.0, 0.03, 2),
            Option.Swaption(2.0, 7.0, 0.03, 2),
            Option.Swaption(3.0, 8.0, 0.03, 2),
        ]
        quotes = [Quote(present_value(hw_true, inst), inst) for inst in instruments]

        hw_fit = fit(hw0, quotes)
        @test hw_fit isa ShortRate.HullWhite

        # Fitted model should reprice the quotes
        for q in quotes
            @test present_value(hw_fit, q.instrument) ≈ q.price rtol = 0.05
        end
    end

    @testset "RatePath as yield model" begin
        # Construct a RatePath manually and verify it works
        import DataInterpolations
        ts = [0.0, 1.0, 2.0, 3.0]
        cum = [0.0, 0.03, 0.065, 0.1]  # cumulative integral of rates
        interp = DataInterpolations.LinearInterpolation(
            cum, ts;
            extrapolation = DataInterpolations.ExtrapolationType.Extension
        )
        rp = RatePath(interp)

        @test discount(rp, 0.0) ≈ 1.0
        @test discount(rp, 1.0) ≈ exp(-0.03)
        @test discount(rp, 2.0) ≈ exp(-0.065)
        @test zero(rp, 2.0) isa FinanceCore.Rate
        # built from an integral alone, it records no simulated rates
        @test_throws ArgumentError short_rate(rp, 1.0)
        @test FinanceModels.simulation_times(rp) == ts
        # its forward is the slope of a step, so it takes a linear interpolant only
        @test_throws MethodError RatePath(DataInterpolations.CubicSpline(cum, ts))
        # simulate's constructor takes one rate per grid time
        @test_throws DimensionMismatch RatePath(interp, [0.03, 0.035])
        # its grid starts at t = 0, where ∫₀ᵗ r = 0: discount(path, 0) is 1 and an interval from 0
        # is the point discount factor
        @test_throws ArgumentError RatePath(DataInterpolations.LinearInterpolation(cum, ts .+ 0.1))
        @test_throws ArgumentError RatePath(DataInterpolations.LinearInterpolation(cum .+ 0.01, ts))
    end

    @testset "simulated RatePath domain" begin
        # A path is defined on its grid [0, 1] only: every evaluation outside it throws rather
        # than extending the last step (a 1-year simulation used to price a year-10 payment).
        import DataInterpolations
        Left, Right = DataInterpolations.LeftExtrapolationError, DataInterpolations.RightExtrapolationError
        v = ShortRate.Vasicek(0.1, 0.05, 0.0, Continuous(0.03))
        path = only(simulate(v; n_scenarios = 1, timestep = 0.25, horizon = 1.0))
        @test discount(path, 0.0) == 1.0
        @test discount(path, 1.0) == exp(-last(path.interp.u))
        @test discount(path, 0.5, 1.0) ≈ discount(path, 1.0) / discount(path, 0.5)
        # with σ = 0 the recorded rate is the deterministic Vasicek rate at each grid time
        @test short_rate(path, 0.0) == Continuous(0.03)
        @test rate(short_rate(path, 0.25)) ≈ 0.05 - 0.02 * exp(-0.025) rtol = 1.0e-12
        @test rate(short_rate(path, 1.0)) ≈ 0.05 - 0.02 * exp(-0.1) rtol = 1.0e-12
        # The path's forward is right-continuous: at a grid time the slope of the step that starts
        # there, the average of its two rates, and at the horizon the last step's
        ts, L = path.interp.t, path.interp.u
        slope(i) = (L[i + 1] - L[i]) / (ts[i + 1] - ts[i])
        @test Yield.instantaneous_forward(path, ts[2]) == Continuous(slope(2))
        @test Yield.instantaneous_forward(path, 1.0) == Continuous(slope(length(ts) - 1))
        @test slope(2) ≈ (rate(short_rate(path, ts[2])) + rate(short_rate(path, ts[3]))) / 2 rtol = 1.0e-12
        @test ForwardDiff.derivative(s -> -log(discount(path, s)), ts[2]) ≈ slope(2) rtol = 1.0e-12
        @test Yield.instantaneous_forward(path, 0.0) == zero(path, 0.0)
        for t in (nextfloat(1.0), 2.0)
            @test_throws Right discount(path, t)
            @test_throws Right Yield.__log_discount(path, t)
            @test_throws Right discount(path, 0.5, t)
            @test_throws Right Yield.instantaneous_forward(path, t)
            @test_throws Right present_value(path, Cashflow(1.0, t))
            @test_throws Right ForwardDiff.derivative(s -> discount(path, s), t)
        end
        @test_throws Left discount(path, -0.5)
        @test_throws Left discount(path, -0.5, 0.5)
        # short_rate reads the recorded rates: a time within roundoff of the last one is that time,
        # and a time genuinely outside the grid has no simulated rate
        @test short_rate(path, nextfloat(1.0)) == short_rate(path, 1.0)
        @test_throws DomainError short_rate(path, 2.0)
        @test_throws DomainError short_rate(path, -0.5)

        # pv_mc: the default horizon (maturity + 1) covers the contract, a shorter one throws
        cf = Cashflow(1.0, 10.0)
        @test_throws Right pv_mc(v, cf; n_scenarios = 1, horizon = 1.0)
        @test pv_mc(v, cf; n_scenarios = 1, horizon = 10.0) ≈ discount(v, 10.0) rtol = 1.0e-6
        @test pv_mc(v, cf; n_scenarios = 1) ≈ discount(v, 10.0) rtol = 1.0e-6

        # The grid covers the requested horizon where n·timestep rounds below it (3 × 0.3 is
        # 0.8999999999999999), and the domain still ends there
        for (step, h) in ((0.3, 0.9), (1 / 365, 38 * 0.1), (0.1, 0.7))
            p = only(simulate(v; n_scenarios = 1, timestep = step, horizon = h))
            @test last(p.interp.t) >= h
            @test isfinite(discount(p, h))
            @test_throws Right discount(p, nextfloat(last(p.interp.t)))
        end
    end

    @testset "Degenerate parameters" begin
        @testset "σ = 0 (deterministic)" begin
            # Vasicek with σ=0: deterministic, r(t) = b + (r0-b)exp(-at)
            # Discount: exp(-(bT + (r0-b)(1-exp(-aT))/a))
            v0 = ShortRate.Vasicek(0.5, 0.04, 0.0, Continuous(0.02))
            T = 5.0
            a, b, r0 = 0.5, 0.04, 0.02
            expected = exp(-(b * T + (r0 - b) * (1 - exp(-a * T)) / a))
            @test discount(v0, T) ≈ expected rtol = 1.0e-8

            # CIR with σ=0: same deterministic formula
            cir0 = ShortRate.CoxIngersollRoss(0.5, 0.04, 0.0, Continuous(0.02))
            @test discount(cir0, T) ≈ expected rtol = 1.0e-8

            # With no mean reversion as well the rate stays r: b is irrelevant, at every horizon
            cir_det(a, b, r = 0.03) = ShortRate.CoxIngersollRoss(a, b, 0.0, Continuous(r))
            for b in (0.05, 1.0e16, -1.0)
                @test discount(cir_det(0.0, b), 10.0) == exp(-0.3)
                @test discount(cir_det(0.0, b), Inf) == 0.0
            end
            @test discount(cir_det(1.0e-300, 1.0e16), 10.0) ≈ exp(-0.3) rtol = 4eps()
            @test discount(cir_det(0.5, 0.05), Inf) == 0.0
            # σ = 0 is not a case of its own: at τ = ∞ with b = 0 the price is exp(-r/a) for a > 0
            # (it was NaN), the explosive a < 0 rate prices to 0 (it was NaN), and σ → 0 is continuous
            @test discount(cir_det(0.1, 0.0), Inf) ≈ exp(-0.3) rtol = 4eps()
            @test discount(cir_det(0.1, -0.05), Inf) == Inf
            @test discount(cir_det(-0.1, 0.0), Inf) == 0.0
            @test discount(cir_det(-0.1, 0.0), 1.0e4) == 0.0
            # (an explosive a < 0 with b ≠ 0 over thousands of years prices outside Float64's range,
            # the documented limit, so it is checked at τ = 10 only)
            cases = [
                ((0.1, 0.0), (10.0, 1.0e4, Inf)), ((0.1, 0.05), (10.0, 1.0e4, Inf)), ((0.1, -0.05), (10.0, 1.0e4, Inf)),
                ((-0.1, 0.0), (10.0, 1.0e4, Inf)), ((-0.1, 0.02), (10.0,)),
            ]
            for ((a, b), τs) in cases, τ in τs
                @test discount(cir_det(a, b), τ) ≈ discount(ShortRate.CoxIngersollRoss(a, b, 1.0e-300, Continuous(0.03)), τ) rtol = 4eps()
            end
            # against ∫₀ᵗ (b + (r - b)e^{-as}) ds in high precision, across the series threshold
            det_ref(a, b, r, τ) = exp(-(b * τ + (r - b) * (a == 0 ? τ : -expm1(-a * τ) / a)))
            for a in (1.0e-300, 1.0e-8, 1.0e-3, 0.019, 0.021, 0.05, 1.0), τ in (0.5, 10.0), b in (0.05, -0.01)
                @test discount(cir_det(a, b), τ) ≈ det_ref(big(a), big(b), big(0.03), big(τ)) rtol = 4eps()
            end
            # the zero-mean-reversion derivative: ∂P/∂a = -(b - r)τ²/2 · P at a = 0
            dP = ForwardDiff.derivative(a -> discount(cir_det(a, 0.05), 10.0), 0.0)
            @test dP ≈ -(0.05 - 0.03) * 10.0^2 / 2 * exp(-0.3) rtol = 1.0e-13
        end

        @testset "a = 0 (no mean reversion)" begin
            # Vasicek with a=0: dr = σdW, r(t) = r0 + σW(t)
            # P(0,T) = E[exp(-∫r ds)] = exp(-r0*T + σ²T³/6)  (MGF of normal)
            v_a0 = ShortRate.Vasicek(0.0, 0.04, 0.01, Continuous(0.03))
            T = 5.0
            expected = exp(-0.03 * T + 0.01^2 * T^3 / 6)
            @test discount(v_a0, T) ≈ expected rtol = 1.0e-8

            # Larger σ makes the convexity correction more visible
            v_a0_bigσ = ShortRate.Vasicek(0.0, 0.04, 0.1, Continuous(0.03))
            expected_bigσ = exp(-0.03 * T + 0.1^2 * T^3 / 6)
            @test discount(v_a0_bigσ, T) ≈ expected_bigσ rtol = 1.0e-8
            # P > 1 because convexity adjustment dominates the short rate
            @test expected_bigσ > 1.0

            # Convergence: tiny a should match a=0 limit
            v_tiny = ShortRate.Vasicek(1.0e-8, 0.04, 0.1, Continuous(0.03))
            @test discount(v_tiny, T) ≈ expected_bigσ rtol = 1.0e-4

            # CIR with a=0: formula should still work (γ = σ√2)
            cir_a0 = ShortRate.CoxIngersollRoss(0.0, 0.04, 0.05, Continuous(0.03))
            @test discount(cir_a0, 1.0) > 0
            @test discount(cir_a0, 0.0) ≈ 1.0
        end

        @testset "large a (instant mean reversion)" begin
            # With very large a, long-term rate ≈ b
            v_big = ShortRate.Vasicek(50.0, 0.05, 0.01, Continuous(0.1))
            z = zero(v_big, 10.0)
            @test abs(FinanceCore.rate(z) - 0.05) < 0.005
        end

        @testset "negative b in Vasicek" begin
            # Vasicek supports negative long-term mean
            v_neg = ShortRate.Vasicek(0.5, -0.01, 0.01, Continuous(0.02))
            @test discount(v_neg, 5.0) > 0
            # discount factor can exceed 1 when rates go negative
            z = zero(v_neg, 30.0)
            @test FinanceCore.rate(z) < 0
        end

        @testset "very short maturity" begin
            v = ShortRate.Vasicek(0.136, 0.0168, 0.0119, Continuous(0.01))
            @test discount(v, 1.0e-15) ≈ 1.0 atol = 1.0e-10

            cir = ShortRate.CoxIngersollRoss(0.3, 0.05, 0.1, Continuous(0.03))
            @test discount(cir, 1.0e-15) ≈ 1.0 atol = 1.0e-10

            hw = ShortRate.HullWhite(0.1, 0.01, Yield.Constant(0.03))
            @test discount(hw, 1.0e-15) ≈ 1.0 atol = 1.0e-10
        end
    end

    @testset "Continuous(b) constructors" begin
        # Vasicek: Continuous(b) should be equivalent to passing the float
        v1 = ShortRate.Vasicek(0.5, 0.04, 0.01, Continuous(0.02))
        v2 = ShortRate.Vasicek(0.5, Continuous(0.04), 0.01, Continuous(0.02))
        @test discount(v1, 5.0) ≈ discount(v2, 5.0)

        # CIR: same
        c1 = ShortRate.CoxIngersollRoss(0.3, 0.05, 0.1, Continuous(0.03))
        c2 = ShortRate.CoxIngersollRoss(0.3, Continuous(0.05), 0.1, Continuous(0.03))
        @test discount(c1, 5.0) ≈ discount(c2, 5.0)
    end

    @testset "ZCB option validation" begin
        hw = ShortRate.HullWhite(0.1, 0.01, Yield.Constant(Continuous(0.05)))
        # S must be > T
        @test_throws ArgumentError present_value(hw, Option.ZCBCall(5.0, 3.0, 0.8))
        @test_throws ArgumentError present_value(hw, Option.ZCBPut(5.0, 3.0, 0.8))
        # S == T should also fail
        @test_throws ArgumentError present_value(hw, Option.ZCBCall(5.0, 5.0, 0.8))
    end

    @testset "HW drift consistency" begin
        # Under risk-neutral measure, E[discount(scenario, T)] should ≈ discount(curve, T)
        curve = Yield.Constant(Continuous(0.05))
        hw = ShortRate.HullWhite(0.1, 0.02, curve)
        rng = Random.MersenneTwister(42)
        scenarios = simulate(hw; n_scenarios = 5000, timestep = 1 / 12, horizon = 11.0, rng)
        for T in [1.0, 5.0, 10.0]
            expected_disc = sum(discount(sc, T) for sc in scenarios) / 5000
            curve_disc = discount(curve, T)
            @test expected_disc ≈ curve_disc rtol = 0.01
        end
    end

    @testset "MC convergence (multi-rep RMSE)" begin
        # Use multiple repetitions to robustly test that MC error ∝ 1/√N.
        # Single-run error comparisons are unreliable because the ratio of
        # two half-normal random variables has enormous variance.
        v = ShortRate.Vasicek(0.136, 0.0168, 0.0119, Continuous(0.01))
        bond = Bond.Fixed(0.05, Periodic(2), 5)
        analytical_pv = present_value(v, bond)

        M = 30  # independent repetitions
        N_small = 500
        N_large = 2000  # 4× more scenarios → RMSE should be ~2× smaller

        errors_small = Vector{Float64}(undef, M)
        errors_large = Vector{Float64}(undef, M)
        for rep in 1:M
            rng_s = Random.MersenneTwister(1000 + rep)
            mc_s = pv_mc(v, bond; n_scenarios = N_small, timestep = 1 / 12, rng = rng_s)
            errors_small[rep] = (mc_s - analytical_pv)^2

            rng_l = Random.MersenneTwister(2000 + rep)
            mc_l = pv_mc(v, bond; n_scenarios = N_large, timestep = 1 / 12, rng = rng_l)
            errors_large[rep] = (mc_l - analytical_pv)^2
        end
        rmse_small = sqrt(sum(errors_small) / M)
        rmse_large = sqrt(sum(errors_large) / M)
        ratio = rmse_small / rmse_large

        # Expect ratio ≈ 2.0 (= √4); allow generous range for finite-sample noise
        @test 1.2 < ratio < 3.5
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Literature-validated ZCB prices
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Literature reference: Vasicek ZCB prices" begin
        @testset "Reuvers (2020): a=0.86, b=0.08, σ=0.01, r₀=0.06" begin
            # Source: hannoreuvers.github.io/post/vasicek/ (MC-validated)
            v = ShortRate.Vasicek(0.86, 0.08, 0.01, Continuous(0.06))
            @test discount(v, 1.0) ≈ 0.935591823311 atol = 1.0e-8
            @test discount(v, 5.0) ≈ 0.686027543267 atol = 1.0e-8
            @test discount(v, 10.0) ≈ 0.460155726152 atol = 1.0e-8
            @test discount(v, 30.0) ≈ 0.093029933048 atol = 1.0e-8

            # Asymptotic long rate: R∞ = b − σ²/(2a²)
            R_inf = 0.08 - 0.01^2 / (2 * 0.86^2)
            z_100 = FinanceCore.rate(zero(v, 100.0))
            @test z_100 ≈ R_inf atol = 0.001
        end

        @testset "R-bloggers: a=0.3, b=0.10, σ=0.03, r₀=0.03" begin
            # Source: r-bloggers.com/2010/04/fun-with-the-vasicek-interest-rate-model/
            v = ShortRate.Vasicek(0.3, 0.1, 0.03, Continuous(0.03))
            @test discount(v, 1.0) ≈ 0.961362489229 atol = 1.0e-8
            @test discount(v, 5.0) ≈ 0.732195597561 atol = 1.0e-8
            @test discount(v, 10.0) ≈ 0.471590272742 atol = 1.0e-8
            @test discount(v, 30.0) ≈ 0.071240674775 atol = 1.0e-8
        end

        @testset "dpicone1: a=3.0, b=0.02, σ=0.15, r₀=0.05" begin
            # Source: github.com/dpicone1/Vasicek_CIR_HoLee_HullWhite_Models_Python
            v = ShortRate.Vasicek(3.0, 0.02, 0.15, Continuous(0.05))
            @test discount(v, 5.0) ≈ 0.90088740428 atol = 1.0e-8
            @test discount(v, 10.0) ≈ 0.820267313315 atol = 1.0e-8
        end
    end

    @testset "CIR ZCB analytical regression" begin
        # Closed-form CIR ZCB prices (Cox, Ingersoll & Ross, 1985, Econometrica,
        # Eq. 23), verified against two independent implementations:
        # - Feller-satisfied sets: QuantLib 1.42.1 `CoxIngersollRoss::discountBond`
        #   reproduces every value below to all 12 printed decimals.
        # - Feller-boundary/violated sets (QuantLib rejects such parameters at
        #   construction): numerical integration of the affine Riccati ODEs
        #   B' = 1 - aB - σ²B²/2, (ln A)' = -abB with scipy solve_ivp at
        #   rtol=1e-12 matches to ~1e-13.

        @testset "Feller satisfied: a=0.3, b=0.08, σ=0.15, r₀=0.05" begin
            # 2ab = 0.048 > σ² = 0.0225. Independent source: QuantLib 1.42.1
            cir = ShortRate.CoxIngersollRoss(0.3, 0.08, 0.15, Continuous(0.05))
            @test discount(cir, 1.0) ≈ 0.947503053857 atol = 1.0e-8
            @test discount(cir, 5.0) ≈ 0.731755780942 atol = 1.0e-8
            @test discount(cir, 10.0) ≈ 0.514277221058 atol = 1.0e-8
            @test discount(cir, 30.0) ≈ 0.122202611804 atol = 1.0e-8
        end

        @testset "Higher vol: a=0.5, b=0.10, σ=0.20, r₀=0.05" begin
            # 2ab = 0.10 > σ² = 0.04. Independent source: QuantLib 1.42.1
            cir = ShortRate.CoxIngersollRoss(0.5, 0.1, 0.2, Continuous(0.05))
            @test discount(cir, 1.0) ≈ 0.941394105702 atol = 1.0e-8
            @test discount(cir, 5.0) ≈ 0.673617793268 atol = 1.0e-8
            @test discount(cir, 10.0) ≈ 0.424642886353 atol = 1.0e-8
            @test discount(cir, 30.0) ≈ 0.066027931612 atol = 1.0e-8
        end

        @testset "Feller boundary: σ = √(2ab)" begin
            # At the exact Feller boundary: 2ab = σ², process can touch zero.
            # Independent source: Riccati ODE integration (see testset header)
            a, b = 0.5, 0.1
            σ_bdy = sqrt(2 * a * b)  # ≈ 0.3162
            cir = ShortRate.CoxIngersollRoss(a, b, σ_bdy, Continuous(0.05))
            @test discount(cir, 1.0) ≈ 0.941755369937 atol = 1.0e-8
            @test discount(cir, 5.0) ≈ 0.685261321235 atol = 1.0e-8
            @test discount(cir, 10.0) ≈ 0.447811827223 atol = 1.0e-8
        end

        @testset "Feller violated: σ=0.50 > √(2ab)=0.316" begin
            # 2ab = 0.10 < σ² = 0.25 — formula still valid, higher convexity.
            # Independent source: Riccati ODE integration (see testset header)
            cir = ShortRate.CoxIngersollRoss(0.5, 0.1, 0.5, Continuous(0.05))
            @test discount(cir, 1.0) ≈ 0.942631527602 atol = 1.0e-8
            @test discount(cir, 5.0) ≈ 0.708602161384 atol = 1.0e-8
            @test discount(cir, 10.0) ≈ 0.491497678238 atol = 1.0e-8

            # Higher vol → more convexity → higher bond prices
            cir_lo = ShortRate.CoxIngersollRoss(0.5, 0.1, 0.1, Continuous(0.05))
            @test discount(cir, 5.0) > discount(cir_lo, 5.0)
        end

        @testset "Feller strongly violated: a=0.1, b=0.10, σ=0.50, r₀=0.05" begin
            # 2ab = 0.02 ≪ σ² = 0.25 — the truth standard for the Feller-violated
            # martingale test below. Independent source: Riccati ODE integration
            # (see testset header); matches to ~1e-13.
            cir = ShortRate.CoxIngersollRoss(0.1, 0.1, 0.5, Continuous(0.05))
            @test discount(cir, 1.0) ≈ 0.950729464416 atol = 1.0e-9
            @test discount(cir, 5.0) ≈ 0.82165641627 atol = 1.0e-9
            @test discount(cir, 10.0) ≈ 0.723687625316 atol = 1.0e-9
        end

        @testset "QuantLib near-deterministic: a=1.0, b=0.1, σ≈0, r₀=0.1" begin
            # Source: QuantLib test-suite/shortratemodels.cpp
            # testExtendedCoxIngersollRossDiscountFactor
            cir = ShortRate.CoxIngersollRoss(1.0, 0.1, 1.0e-4, Continuous(0.1))
            @test discount(cir, 1.0) ≈ exp(-0.1 * 1.0) atol = 1.0e-6
            @test discount(cir, 5.0) ≈ exp(-0.1 * 5.0) atol = 1.0e-5
            @test discount(cir, 10.0) ≈ exp(-0.1 * 10.0) atol = 1.0e-5
        end

        @testset "CIR asymptotic long rate" begin
            # R∞ = 2ab/(a + γ) where γ = √(a² + 2σ²)
            # Source: Cox, Ingersoll & Ross (1985), Eq. 23
            a, b, σ = 0.3, 0.08, 0.15
            γ = sqrt(a^2 + 2σ^2)
            R_inf = 2a * b / (a + γ)
            cir = ShortRate.CoxIngersollRoss(a, b, σ, Continuous(0.05))
            z_long = FinanceCore.rate(zero(cir, 500.0))
            @test z_long ≈ R_inf atol = 0.0005

            # Higher σ → lower R∞ (more convexity drag)
            γ_hi = sqrt(a^2 + 2 * 0.5^2)
            R_inf_hi = 2a * b / (a + γ_hi)
            @test R_inf_hi < R_inf
        end

        @testset "CIR prices against high precision" begin
            # the textbook formula in 4096-bit BigFloat, where neither e^{γτ} nor the power 2ab/σ²
            # loses anything; -log P for the derivatives
            quiet(f) = Base.CoreLogging.with_logger(f, Base.CoreLogging.NullLogger())
            cir(a, b, σ, r = 0.04) = quiet(() -> ShortRate.CoxIngersollRoss(a, b, σ, r))
            function log_reference(a, b, σ, r, τ)
                return setprecision(BigFloat, 8192) do
                    a, b, σ, r, τ = big.((a, b, σ, r, τ))
                    iszero(σ) && return b * τ + (r - b) * (iszero(a) ? τ : -expm1(-a * τ) / a)
                    γ = sqrt(a^2 + 2σ^2)
                    D = (γ + a) * expm1(γ * τ) + 2γ
                    B = 2expm1(γ * τ) / D
                    iszero(a * b) && return B * r
                    return B * r - 2a * b / σ^2 * log(2γ * exp((a + γ) * τ / 2) / D)
                end
            end
            reference(a, b, σ, r, τ) = Float64(exp(-log_reference(a, b, σ, r, τ)))
            # σ from 0 through values whose σ² underflows; negative, zero and positive mean reversion;
            # maturities to 10,000 years; b = 0 drops log A. Compared in -log P, wherever that is finite
            # in Float64 (the explosive a < 0 can push the price itself out of range at 10,000 years).
            L(a, b, σ, τ) = FinanceModels.__cir_log_zcb(a, b, σ, 0.04, τ)
            for a in (-0.3, -0.1, -1.0e-3, 0.0, 1.0e-6, 1.0e-3, 0.1, 1.0),
                    σ in (0.0, 1.0e-300, 1.0e-200, 1.0e-150, 1.0e-12, 1.0e-10, 1.0e-8, 1.0e-4, 0.01, 0.1, 1.0),
                    τ in (0.5, 10.0, 100.0, 1.0e3, 1.0e4), b in (0.03, 0.0, -0.01)
                ref = Float64(log_reference(a, b, σ, 0.04, τ))
                isfinite(ref) || continue
                @test L(a, b, σ, τ) ≈ ref rtol = 1.0e-12 atol = 1.0e-14
            end
            # the explosive branch at 10,000 years, where e^{γτ} overflowed to NaN
            @test discount(cir(-0.1, 0.0, 0.1), 1.0e4) ≈ 0.3352695905014037 rtol = 1.0e-13
            # No drift towards b (a = 0): r is a martingale absorbed at 0, so P(∞) = exp(-2r/γ) > 0
            # (0·∞ in the log A term was NaN). And a σ whose σ² underflows, with a = 0.
            @test discount(cir(0.0, 0.03, 0.1), Inf) ≈ exp(-2 * 0.04 / (sqrt(2) * 0.1)) rtol = 1.0e-14
            @test discount(cir(0.0, 0.03, 1.0e-200), 10.0) ≈ exp(-0.4) rtol = 1.0e-15
            # σ = 1e-10 gave 5.6e57 and σ = 1e-12 Inf; 1e4 years at σ = 0.01 gave NaN
            for σ in (1.0e-4, 1.0e-6, 1.0e-8, 1.0e-10, 1.0e-12, 1.0e-14)
                @test discount(cir(0.1, 0.03, σ), 10.0) ≈ reference(0.1, 0.03, σ, 0.04, 10.0) rtol = 1.0e-14
            end
            @test discount(cir(0.1, 0.03, 0.01), 1.0e4) ≈ reference(0.1, 0.03, 0.01, 0.04, 1.0e4) rtol = 1.0e-12
            # the inner exponential of the direct formula underflowed here, and it returned 0.0
            @test discount(cir(0.001, 0.001, 1.0, 0.03), 1.0e4) ≈ 0.9450408057277 rtol = 1.0e-10

            # Interval factors are differences of -log P, so they stay finite where both point
            # factors are ~1e-130, and compose
            c = cir(0.1, 0.03, 0.01)
            @test discount(c, 1.0e4, 1.0e4 + 1) ≈ exp(log_reference(0.1, 0.03, 0.01, 0.04, 1.0e4) - log_reference(0.1, 0.03, 0.01, 0.04, 1.0e4 + 1)) rtol = 1.0e-12
            @test discount(c, 0.0, 3.0) * discount(c, 3.0, 7.0) ≈ discount(c, 7.0) rtol = 1.0e-14
            @test discount(c, 0.0, 7.0) == discount(c, 7.0)

            # Derivatives in every argument against differences of the reference
            function reference_gradient(x)
                return setprecision(BigFloat, 4096) do
                    h = big"1.0e-40"
                    e(i) = h .* (1:5 .== i)
                    return [Float64((log_reference((x .+ e(i))...) - log_reference((x .- e(i))...)) / 2h) for i in 1:5]
                end
            end
            for x in (
                    [0.1, 0.03, 1.0e-12, 0.04, 10.0], [1.0, 0.03, 0.3, 0.04, 100.0], [-0.2, 0.03, 0.01, 0.04, 10.0],
                    [1.0e-3, 0.03, 1.0e-6, 0.04, 0.5], [-0.1, 0.03, 0.1, 0.04, 1000.0],
                )
                @test ForwardDiff.gradient(x -> FinanceModels.__cir_log_zcb(x...), x) ≈ reference_gradient(x) rtol = 1.0e-7 atol = 1.0e-15
            end
            # A dual zero volatility takes the kernel, so second derivatives in σ exist at σ = 0, for
            # either sign of a; -log P is even in σ, so d²/dσ² there is the limit of (∂/∂σ)/σ
            Lx(x) = FinanceModels.__cir_log_zcb(x...)
            for a in (0.1, -0.1)
                H = ForwardDiff.hessian(Lx, [a, 0.03, 0.0, 0.04, 10.0])
                @test all(isfinite, H)
                @test H[3, 3] ≈ ForwardDiff.gradient(Lx, [a, 0.03, 1.0e-7, 0.04, 10.0])[3] / 1.0e-7 rtol = 1.0e-8
            end

            # The time derivative at 0 is -r for every sign of a
            for a in (-0.2, 0.0, 0.1)
                @test ForwardDiff.derivative(t -> discount(cir(a, 0.03, 0.05), t), 0.0) ≈ -0.04 rtol = 1.0e-14
            end
            @test discount(ShortRate.CoxIngersollRoss(0.1f0, 0.03f0, 1.0f-6, 0.04f0), 10.0f0) isa Float32
            # Overflow is detected, not assumed from Float64's range: e^{γτ} overflows Float32 at γτ ≈ 89
            # (a 512-bit reference gives 0.12695157031533033)
            @test discount(ShortRate.CoxIngersollRoss(-0.1f0, -0.03f0, 0.5f0, 0.04f0), 200.0f0) ≈ 0.12695157031533033 rtol = 1.0e-5
            # a < 0 at τ = ∞: -log P → +∞ (it was ∞ - ∞)
            @test discount(cir(-0.1, -0.03, 0.1), Inf) == 0.0

            # At a = σ = 0 the closed form divides by γ = 0; the small-γτ series give the derivatives:
            # -log P = rτ - rσ²τ³/6 + O(σ⁴) at a = 0, and (r - b)τ³/3 is ∂²/∂a² of Vasicek's at σ = 0
            f(σ) = discount(cir(0.0, 0.03, σ), 10.0)
            @test ForwardDiff.derivative(f, 0.0) == 0
            @test ForwardDiff.derivative(s -> ForwardDiff.derivative(f, s), 0.0) ≈ exp(-0.4) * 0.04 * 10.0^3 / 3 rtol = 1.0e-13
            Haσ = ForwardDiff.hessian(x -> FinanceModels.__cir_log_zcb(x[1], 0.03, x[2], 0.04, 10.0), [0.0, 0.0])
            @test Haσ ≈ [(0.04 - 0.03) * 10.0^3 / 3 0.0; 0.0 -0.04 * 10.0^3 / 3] rtol = 1.0e-13
            # The series form only dimensionless powers: a long time with small rates, or a short one with
            # large rates, overflowed one factor and underflowed the other in Float32 (references from
            # 512-bit evaluations)
            @test discount(ShortRate.CoxIngersollRoss(1.0f-4, 1.0f-4, 1.0f-5, 1.0f-4), 2000.0f0) ≈ 0.8187401780607745 rtol = 1.0e-6
            @test discount(ShortRate.CoxIngersollRoss(100.0f0, 0.03f0, 0.01f0, 0.04f0), 0.001f0) ≈ 0.9999604845215898 rtol = 1.0e-6
            # Prices don't depend on the time unit: (a, b, σ, r, τ) → (λa, λb, λσ, λr, τ/λ) is the same
            # model, inside the series band and outside it, for either sign of a
            for (a, b, σ, r, τ) in ((0.1, 0.03, 0.01, 0.04, 1.0), (0.3, 0.05, 0.2, 0.03, 10.0), (-0.1, 0.02, 0.1, 0.04, 20.0)),
                    λ in (1.0e-3, 1.0e3, 1.0e6), T in (Float32, Float64)
                p = discount(ShortRate.CoxIngersollRoss(T(a), T(b), T(σ), T(r)), T(τ))
                @test discount(ShortRate.CoxIngersollRoss(T(λ * a), T(λ * b), T(λ * σ), T(λ * r)), T(τ / λ)) ≈ p rtol = 50eps(T)
            end
            # the series and the closed form meet at the band's edge, (γτ)² = 0.16
            for a in (0.0, 0.1, -0.1), b in (0.03, -0.01)
                σ = sqrt((0.16 - a^2 * 4) / 2) / 2      # (γτ)² = 0.16 at τ = 2
                for τ in (prevfloat(2.0), nextfloat(2.0))
                    @test L(a, b, σ, τ) ≈ Float64(log_reference(a, b, σ, 0.04, τ)) rtol = 1.0e-14
                end
            end
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Vasicek yield curve shapes
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Vasicek yield curve shapes" begin
        @testset "Normal (upward sloping): r₀ < b" begin
            # r₀=0.03 < b=0.10, low σ → monotonically increasing toward R∞≈0.0992
            v = ShortRate.Vasicek(0.5, 0.1, 0.02, Continuous(0.03))
            tenors = [1.0, 5.0, 10.0, 20.0, 30.0]
            rates = [FinanceCore.rate(zero(v, T)) for T in tenors]
            for i in 1:(length(rates) - 1)
                @test rates[i + 1] > rates[i]  # monotonically increasing
            end
            @test rates[1] > 0.03  # above initial short rate
        end

        @testset "Inverted (downward sloping): r₀ > b" begin
            v = ShortRate.Vasicek(0.5, 0.03, 0.02, Continuous(0.1))
            tenors = [1.0, 5.0, 10.0, 20.0, 30.0]
            rates = [FinanceCore.rate(zero(v, T)) for T in tenors]
            for i in 1:(length(rates) - 1)
                @test rates[i + 1] < rates[i]  # monotonically decreasing
            end
            @test rates[1] < 0.1  # below initial short rate
        end

        @testset "Humped: r₀ < b but R∞ < r₀ (convexity drag)" begin
            # a=0.3, b=0.10, σ=0.08, r₀=0.08
            # R∞ = b − σ²/(2a²) = 0.10 − 0.0064/0.18 ≈ 0.0644
            v = ShortRate.Vasicek(0.3, 0.1, 0.08, Continuous(0.08))
            R_inf = 0.1 - 0.08^2 / (2 * 0.3^2)
            @test R_inf < 0.08  # R∞ < r₀ confirms hump is possible

            # Short end rises (mean reversion pulls toward b > r₀)
            z_short = FinanceCore.rate(zero(v, 1.0))
            @test z_short > 0.08

            # Long end falls below r₀ (convexity drag dominates)
            z_long = FinanceCore.rate(zero(v, 30.0))
            @test z_long < 0.08

            # Peak exists: mid-tenor rate > long-tenor rate
            z_mid = FinanceCore.rate(zero(v, 2.0))
            @test z_mid > z_long
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Hull-White additional literature references
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Hull-White additional references" begin
        @testset "Hull textbook variant: a=0.08, σ=0.02, flat 5%, K=0.70" begin
            # Source: Hull "Options, Futures, and Other Derivatives" variant
            # Also verified in github.com/Royiswho/Use-Hull-White-Model-to-Valuate-European-Call-on-Bond
            hw = ShortRate.HullWhite(0.08, 0.02, Yield.Constant(Continuous(0.05)))
            call = present_value(hw, Option.ZCBCall(1.0, 5.0, 0.7))
            # Expected: 11.3077 per 100 face (0.113077 per unit)
            @test call ≈ 0.113077 atol = 0.0005
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Analytical moment matching (simulation quality)
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Analytical moment matching" begin
        @testset "Vasicek r(T) moments (exact transition, coarse steps)" begin
            # Vasicek r(T)|r(0) ~ Normal(E[r(T)], Var[r(T)])
            # E[r(T)] = b + (r₀−b)exp(−aT)
            # Var[r(T)] = σ²(1−exp(−2aT))/(2a)
            # Source: Vasicek (1977); Brigo & Mercurio (2006) §3.2.1
            a, b, σ, r0 = 0.3, 0.1, 0.03, 0.03
            v = ShortRate.Vasicek(a, b, σ, Continuous(r0))
            T = 5.0
            E_rT = b + (r0 - b) * exp(-a * T)
            V_rT = σ^2 * (1 - exp(-2a * T)) / (2a)

            N = 10_000
            # ONE-YEAR steps: the transition is sampled from the exact Gaussian
            # density, so even absurdly coarse steps introduce no bias — only
            # sampling error remains. This step size is chosen to discriminate:
            # an Euler-Maruyama scheme at dt=1 has deterministic moment errors
            # of 2.6× the mean tolerance and +20% on the variance (vs 5% rtol),
            # so a regression to Euler fails this test decisively. (At dt=0.25
            # Euler's errors sit just inside both tolerances — too fine a step
            # proves nothing.)
            dt = 1.0
            n_steps = round(Int, T / dt)
            sqrt_dt = sqrt(dt)
            cache = FinanceModels.__sim_cache(v, dt, n_steps)
            rng = Random.MersenneTwister(42)
            rates = Vector{Float64}(undef, N)
            for i in 1:N
                r = Float64(r0)
                for j in 1:n_steps
                    r = FinanceModels.__step(v, r, dt, sqrt_dt, randn(rng), (j - 1) * dt, cache, j)
                end
                rates[i] = r
            end
            sample_mean = sum(rates) / N
            sample_var = sum((r - sample_mean)^2 for r in rates) / (N - 1)

            # Mean: 4σ/√N tolerance (99.994% pass rate)
            @test sample_mean ≈ E_rT atol = 4 * sqrt(V_rT) / sqrt(N)
            # Variance: 5% relative tolerance
            @test sample_var ≈ V_rT rtol = 0.05
        end

        @testset "Hull-White r(T) moments (exact transition, coarse steps)" begin
            # Under r(t) = x(t) + α(t), x is a zero-mean OU process, hence
            # E[r(T)] = α(T) and Var[r(T)] = σ²(1−exp(−2aT))/(2a).
            # One-year steps make this test reject the former Euler transition
            # while leaving the exact transition unaffected by the step size.
            a, σ = 0.1, 0.02
            hw = ShortRate.HullWhite(a, σ, Yield.Constant(Continuous(0.03)))
            T = 5.0
            E_rT = FinanceModels.__hw_alpha(hw, T)
            V_rT = σ^2 * (1 - exp(-2a * T)) / (2a)

            N = 10_000
            dt = 1.0
            n_steps = round(Int, T / dt)
            sqrt_dt = sqrt(dt)
            grid = FinanceModels.__sim_grid(T, dt)
            cache = FinanceModels.__sim_cache(hw, grid)
            rng = Random.MersenneTwister(42)
            rates = Vector{Float64}(undef, N)
            for i in 1:N
                r = FinanceModels.__sim_initial_rate(hw)
                for j in 1:n_steps
                    r = FinanceModels.__step(hw, r, dt, sqrt_dt, randn(rng), grid.times[j], cache, j)
                end
                rates[i] = r
            end
            sample_mean = sum(rates) / N
            sample_var = sum((r - sample_mean)^2 for r in rates) / (N - 1)

            @test sample_mean ≈ E_rT atol = 4 * sqrt(V_rT) / sqrt(N)
            @test sample_var ≈ V_rT rtol = 0.05
        end

        @testset "CIR r(T) moments" begin
            # CIR r(T)|r(0) has known moments:
            # E[r(T)] = b + (r₀−b)exp(−aT)
            # Var[r(T)] = r₀σ²exp(−aT)(1−exp(−aT))/a + bσ²(1−exp(−aT))²/(2a)
            # Source: Cox, Ingersoll & Ross (1985); Brigo & Mercurio (2006) §3.2.3
            a, b, σ, r0 = 0.3, 0.08, 0.15, 0.05
            cir = ShortRate.CoxIngersollRoss(a, b, σ, Continuous(r0))
            T = 5.0
            E_rT = b + (r0 - b) * exp(-a * T)
            V_rT = r0 * σ^2 * exp(-a * T) * (1 - exp(-a * T)) / a +
                b * σ^2 * (1 - exp(-a * T))^2 / (2a)

            N = 10_000
            dt = 1 / 52
            n_steps = ceil(Int, T / dt)
            sqrt_dt = sqrt(dt)
            rng = Random.MersenneTwister(42)
            rates = Vector{Float64}(undef, N)
            for i in 1:N
                # x is the full-truncation auxiliary state (may go negative);
                # the observed short rate is x⁺
                x = Float64(r0)
                for j in 1:n_steps
                    x = FinanceModels.__step(cir, x, dt, sqrt_dt, randn(rng), (j - 1) * dt, nothing, j)
                end
                rates[i] = FinanceModels.__observed_rate(cir, x)
            end
            sample_mean = sum(rates) / N
            sample_var = sum((r - sample_mean)^2 for r in rates) / (N - 1)

            # Wider tolerances for CIR (full truncation scheme introduces small bias)
            @test sample_mean ≈ E_rT atol = 4 * sqrt(V_rT) / sqrt(N)
            @test sample_var ≈ V_rT rtol = 0.1
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Martingale tests: E^Q[exp(−∫r ds)] = P(0,T)
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Martingale test E[D(T)] = P(0,T)" begin
        @testset "Vasicek" begin
            # Under risk-neutral measure, mean simulated discount factor
            # must equal the analytical ZCB price. The exact Gaussian
            # transition leaves only trapezoidal-integration and sampling
            # error, so the tolerance can be tight.
            v = ShortRate.Vasicek(0.3, 0.1, 0.03, Continuous(0.03))
            rng = Random.MersenneTwister(42)
            scenarios = simulate(v; n_scenarios = 10_000, timestep = 1 / 12, horizon = 11.0, rng)
            for T in [1.0, 5.0, 10.0]
                mc_disc = sum(discount(sc, T) for sc in scenarios) / 10_000
                @test mc_disc ≈ discount(v, T) rtol = 0.01
            end
        end

        @testset "CIR" begin
            cir = ShortRate.CoxIngersollRoss(0.3, 0.08, 0.15, Continuous(0.05))
            rng = Random.MersenneTwister(42)
            scenarios = simulate(cir; n_scenarios = 10_000, timestep = 1 / 12, horizon = 11.0, rng)
            for T in [1.0, 5.0, 10.0]
                mc_disc = sum(discount(sc, T) for sc in scenarios) / 10_000
                @test mc_disc ≈ discount(cir, T) rtol = 0.01
            end
        end

        @testset "CIR with Feller violation" begin
            # 2ab = 0.02 < σ² = 0.25. The absorption scheme this replaced
            # (flooring the state at zero each step) was biased by −6% to
            # −17% here and would fail this tolerance by an order of
            # magnitude; full truncation keeps the bias within tens of bp
            # at weekly steps. The closed-form truth standard is itself
            # independently verified (Riccati ODE) in the "Feller strongly
            # violated" regression testset above.
            cir_fv = ShortRate.CoxIngersollRoss(0.1, 0.1, 0.5, Continuous(0.05))
            rng = Random.MersenneTwister(42)
            scenarios = simulate(cir_fv; n_scenarios = 20_000, timestep = 1 / 52, horizon = 11.0, rng)
            for T in [5.0, 10.0]
                mc_disc = sum(discount(sc, T) for sc in scenarios) / 20_000
                @test mc_disc ≈ discount(cir_fv, T) rtol = 0.02
            end
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # 4-arg discount(model, t, T, r_t)
    # ──────────────────────────────────────────────────────────────────────────

    @testset "4-arg discount(model, t, T, r_t)" begin
        @testset "Vasicek" begin
            a, b, σ, r0 = 0.136, 0.0168, 0.0119, 0.01
            v = ShortRate.Vasicek(a, b, σ, Continuous(r0))

            # P(0, T | r₀) should match discount(v, T)
            for T in [1.0, 5.0, 10.0]
                @test discount(v, 0.0, T, r0) ≈ discount(v, T) rtol = 1.0e-12
            end

            # Time-homogeneity: P(t, T | r) = P(0, T-t | r)
            r_t = 0.03
            for (t, T) in [(1.0, 5.0), (2.0, 7.0), (0.5, 3.0)]
                @test discount(v, t, T, r_t) ≈ discount(
                    ShortRate.Vasicek(a, b, σ, Continuous(r_t)), T - t
                ) rtol = 1.0e-12
            end

            # P(t, t | r) = 1 for any r
            @test discount(v, 3.0, 3.0, 0.05) ≈ 1.0
        end

        @testset "CIR" begin
            a, b, σ, r0 = 0.3, 0.05, 0.1, 0.03
            cir = ShortRate.CoxIngersollRoss(a, b, σ, Continuous(r0))

            # P(0, T | r₀) should match discount(cir, T)
            for T in [1.0, 5.0, 10.0]
                @test discount(cir, 0.0, T, r0) ≈ discount(cir, T) rtol = 1.0e-12
            end

            # Time-homogeneity
            r_t = 0.04
            for (t, T) in [(1.0, 5.0), (2.0, 7.0)]
                @test discount(cir, t, T, r_t) ≈ discount(
                    ShortRate.CoxIngersollRoss(a, b, σ, Continuous(r_t)), T - t
                ) rtol = 1.0e-12
            end

            # P(t, t | r) = 1
            @test discount(cir, 2.0, 2.0, 0.05) ≈ 1.0
        end

        @testset "HullWhite" begin
            curve = Yield.Constant(Continuous(0.05))
            hw = ShortRate.HullWhite(0.1, 0.01, curve)

            # P(0, T | f(0,0)) should match discount(hw, T) = P(0,T)
            # For a flat continuous curve, f(0,0) = 0.05
            f00 = 0.05
            for T in [1.0, 5.0, 10.0]
                @test discount(hw, 0.0, T, f00) ≈ discount(hw, T) rtol = 1.0e-8
            end

            # P(t, t | r) = 1
            @test discount(hw, 3.0, 3.0, 0.05) ≈ 1.0

            # Non-trivial t: P(t,T|r) should be positive and < 1 for positive r
            @test 0 < discount(hw, 1.0, 5.0, 0.05) < 1
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    @testset "Custom stochastic model simulation hooks" begin
        # External AbstractStochasticModel subtypes historically needed only an
        # initial-state extractor and a step method when no cache was required.
        model = TestStochasticModel(0.03)
        scenarios = simulate(
            model; n_scenarios = 2, timestep = 0.5,
            horizon = 1.0, rng = Random.MersenneTwister(42)
        )
        @test length(scenarios) == 2
        @test all(discount(path, 1.0) ≈ exp(-0.03) for path in scenarios)
    end

    # AD forward rate correctness
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Hull-White initial-curve forward rate" begin
        @testset "Flat curve: f(0,t) = constant" begin
            # For a flat continuous rate c, f(0,t) = c for all t
            c = 0.05
            curve = Yield.Constant(Continuous(c))
            for t in [0.0, 1.0, 5.0, 10.0]
                @test rate(Yield.instantaneous_forward(curve, t)) ≈ c atol = 1.0e-8
            end
        end

        @testset "Non-flat curve: bootstrapped" begin
            # Build a non-trivial curve and verify forward rate is smooth
            quotes = ZCBYield.([0.02, 0.03, 0.04, 0.045], [1, 5, 10, 20])
            m = fit(Spline.Linear(), quotes, Fit.Bootstrap())
            # Forward rate should be positive and finite at various points
            for t in [0.5, 1.0, 2.5, 5.0, 7.5, 10.0, 15.0]
                f = rate(Yield.instantaneous_forward(m, t))
                @test isfinite(f)
                @test f > 0
            end
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Input validation
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Input validation" begin
        @testset "simulate: timestep must be positive" begin
            v = ShortRate.Vasicek(0.1, 0.05, 0.01, Continuous(0.03))
            @test_throws ArgumentError simulate(v; timestep = 0.0)
            @test_throws ArgumentError simulate(v; timestep = -0.1)
        end

        @testset "ZCB option: strike must be positive" begin
            hw = ShortRate.HullWhite(0.1, 0.01, Yield.Constant(Continuous(0.05)))
            @test_throws ArgumentError present_value(hw, Option.ZCBCall(1.0, 5.0, 0.0))
            @test_throws ArgumentError present_value(hw, Option.ZCBCall(1.0, 5.0, -0.5))
        end

        @testset "Constructor parameter validation" begin
            @test_throws ArgumentError ShortRate.Vasicek(0.1, 0.05, -0.01, 0.03)
            @test ShortRate.Vasicek(0.1, 0.05, 0.0, 0.03) isa ShortRate.Vasicek
            @test_throws ArgumentError ShortRate.Vasicek(0.1, Continuous(0.05), -0.01, Continuous(0.03))

            @test_throws ArgumentError ShortRate.CoxIngersollRoss(0.1, 0.05, -0.01, 0.03)
            @test_throws ArgumentError ShortRate.CoxIngersollRoss(0.1, 0.05, 0.01, -0.01)
            @test_throws ArgumentError ShortRate.CoxIngersollRoss(0.1, Continuous(0.05), -0.01, Continuous(0.03))
            @test_throws ArgumentError ShortRate.CoxIngersollRoss(0.1, Continuous(0.05), 0.01, Continuous(-0.01))
            @test_logs ShortRate.CoxIngersollRoss(0.1, 0.05, 0.3, 0.03)
            @test_logs ShortRate.CoxIngersollRoss(0.3, 0.05, 0.1, 0.03)

            curve = Yield.Constant(0.03)
            @test_throws ArgumentError ShortRate.HullWhite(0.1, -0.01, curve)
            @test ShortRate.HullWhite(0.1, 0.0, curve) isa ShortRate.HullWhite
        end

        @testset "Constructor types and rate normalization" begin
            v32 = ShortRate.Vasicek(0.1f0, 0.05f0, 0.01f0, 0.03f0)
            @test v32.a isa Float32
            @test v32.b isa Float32
            @test v32.σ isa Float32
            @test rate(v32.initial) isa Float32

            cir32 = ShortRate.CoxIngersollRoss(0.3f0, 0.05f0, 0.01f0, 0.03f0)
            @test cir32.a isa Float32
            @test cir32.b isa Float32
            @test cir32.σ isa Float32
            @test rate(cir32.initial) isa Float32

            periodic_b = Periodic(0.04, 2)
            continuous_b = rate(Continuous(periodic_b))
            v = ShortRate.Vasicek(0.5, periodic_b, 0.01, Continuous(0.02))
            cir = ShortRate.CoxIngersollRoss(0.5, periodic_b, 0.01, Continuous(0.02))
            @test v.b === continuous_b
            @test cir.b === continuous_b
            @test isfinite(discount(v, 1.0))
            @test isfinite(discount(cir, 1.0))
        end

        @testset "ForwardDiff through simulation parameters" begin
            path_discount(model) = discount(
                only(
                    simulate(
                        model; n_scenarios = 1, timestep = 0.25, horizon = 1.0,
                        rng = MersenneTwister(1234)
                    )
                ), 1.0
            )

            for derivative in (
                    a -> path_discount(ShortRate.Vasicek(a, 0.05, 0.01, 0.03)),
                    σ -> path_discount(ShortRate.Vasicek(0.3, 0.05, σ, 0.03)),
                    a -> path_discount(ShortRate.CoxIngersollRoss(a, 0.05, 0.01, 0.03)),
                    σ -> path_discount(ShortRate.CoxIngersollRoss(0.3, 0.05, σ, 0.03)),
                    a -> path_discount(
                        ShortRate.HullWhite(
                            a, 0.01, Yield.Constant(Continuous(0.03))
                        )
                    ),
                    σ -> path_discount(
                        ShortRate.HullWhite(
                            0.3, σ, Yield.Constant(Continuous(0.03))
                        )
                    ),
                )
                @test isfinite(ForwardDiff.derivative(derivative, 0.1))
            end
        end

        @testset "Tenor validation: non-integer periods" begin
            hw = ShortRate.HullWhite(0.1, 0.01, Yield.Constant(Continuous(0.05)))
            # Cap maturity 1.3 with quarterly freq → 1.3 * 4 = 5.2, not integer
            @test_throws ArgumentError present_value(hw, Option.Cap(0.05, 4, 1.3))
            # Floor maturity 2.7 with semiannual freq → 2.7 * 2 = 5.4
            @test_throws ArgumentError present_value(hw, Option.Floor(0.05, 2, 2.7))
            # Swaption: swap tenor 1.3 with quarterly freq → 1.3 * 4 = 5.2
            @test_throws ArgumentError present_value(hw, Option.Swaption(1.0, 2.3, 0.05, 4))
            # Valid tenors should not throw
            @test present_value(hw, Option.Cap(0.05, 4, 1.0)) isa Real
            @test present_value(hw, Option.Floor(0.05, 2, 3.0)) isa Real
            @test present_value(hw, Option.Swaption(1.0, 2.0, 0.05, 4)) isa Real
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Hull-White derivatives with non-flat curve
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Hull-White derivatives with non-flat curve" begin
        # Bootstrap a non-trivial term structure
        quotes = ZCBYield.([0.02, 0.025, 0.035, 0.04], [1, 3, 7, 15])
        curve = fit(Spline.Linear(), quotes, Fit.Bootstrap())
        hw = ShortRate.HullWhite(0.1, 0.015, curve)

        @testset "ZCB options satisfy put-call parity" begin
            T, S, K = 1.0, 5.0, 0.75
            call = present_value(hw, Option.ZCBCall(T, S, K))
            put = present_value(hw, Option.ZCBPut(T, S, K))
            P0S = discount(hw, S)
            P0T = discount(hw, T)
            @test call - put ≈ P0S - K * P0T atol = 1.0e-10
        end

        @testset "Cap-floor parity" begin
            strike = 0.04
            freq = 2
            mat = 4.0
            τ = 1.0 / freq
            n_periods = round(Int, mat * freq)
            cap = present_value(hw, Option.Cap(strike, freq, mat))
            flr = present_value(hw, Option.Floor(strike, freq, mat))
            annuity = sum(discount(hw, i * τ) for i in 2:n_periods)
            swap_value = discount(hw, τ) - discount(hw, n_periods * τ) - strike * τ * annuity
            @test cap - flr ≈ swap_value atol = 1.0e-8
        end

        @testset "Simulation martingale test with non-flat curve" begin
            rng = Random.MersenneTwister(42)
            scenarios = simulate(hw; n_scenarios = 5000, timestep = 1 / 12, horizon = 11.0, rng)
            for T in [1.0, 5.0, 10.0]
                mc_disc = sum(discount(sc, T) for sc in scenarios) / 5000
                @test mc_disc ≈ discount(curve, T) rtol = 0.01
            end
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # T≈0 derivative pricing (immediate expiry)
    # ──────────────────────────────────────────────────────────────────────────

    @testset "T≈0 derivative pricing (immediate expiry)" begin
        hw = ShortRate.HullWhite(0.1, 0.01, Yield.Constant(Continuous(0.05)))
        P0S = discount(hw, 5.0)
        # ITM call at T≈0: max(P(0,5) - K, 0) = P(0,5) - K
        K_itm = P0S - 0.01
        @test present_value(hw, Option.ZCBCall(1.0e-10, 5.0, K_itm)) ≈ P0S - K_itm atol = 1.0e-6
        # OTM call at T≈0: max(P(0,5) - K, 0) = 0
        K_otm = P0S + 0.01
        @test present_value(hw, Option.ZCBCall(1.0e-10, 5.0, K_otm)) ≈ 0.0 atol = 1.0e-6
        # ITM put at T≈0
        @test present_value(hw, Option.ZCBPut(1.0e-10, 5.0, K_otm)) ≈ K_otm - P0S atol = 1.0e-6
        # OTM put at T≈0
        @test present_value(hw, Option.ZCBPut(1.0e-10, 5.0, K_itm)) ≈ 0.0 atol = 1.0e-6
    end

    # ──────────────────────────────────────────────────────────────────────────
    # HW 4-arg conditional discount with non-flat curve
    # ──────────────────────────────────────────────────────────────────────────

    @testset "HW conditional discount with non-flat curve" begin
        quotes = ZCBYield.([0.02, 0.025, 0.035, 0.04], [1, 3, 7, 15])
        curve = fit(Spline.Linear(), quotes, Fit.Bootstrap())
        hw = ShortRate.HullWhite(0.1, 0.015, curve)
        # P(t, t | r) = 1
        @test discount(hw, 2.0, 2.0, 0.05) ≈ 1.0
        # P(0, T | f(0,0)) ≈ P(0, T)
        f00 = Yield.instantaneous_forward(curve, 0.0)
        for T in [1.0, 5.0, 10.0]
            @test discount(hw, 0.0, T, f00) ≈ discount(hw, T) rtol = 1.0e-8
            @test discount(hw, 0.0, T, f00) == discount(hw, 0.0, T, rate(f00))
        end
        # The curve's log interval replaces log(P(0,T)/P(0,t)), and its forward no longer
        # differentiates log(discount): both were NaN once the point factors underflow
        flat = ShortRate.HullWhite(0.1, 0.0, Yield.Constant(Continuous(0.04)))
        @test discount(flat, 20000.0, 20001.0, 0.04) ≈ exp(-0.04) rtol = 1.0e-12
        @test Yield.instantaneous_forward(flat, 20000.0) == Continuous(0.04)
        # Through a shifted curve whose base has no zero rate of its own (it threw at t = 0)
        for base in (ShortRate.Vasicek(0.1, 0.03, 0.01, 0.04), Yield.SmithWilson(ufr = 0.03, α = 0.1))
            shifted = ShortRate.HullWhite(0.1, 0.01, Yield.TenorShift(base, (z, t) -> z))
            path = only(simulate(shifted; n_scenarios = 1, horizon = 1.0, rng = MersenneTwister(1)))
            @test FinanceModels.__sim_initial_rate(shifted) ≈ rate(Yield.instantaneous_forward(base, 0.0)) rtol = 1.0e-12
            @test 0 < discount(path, 1.0) < 1
        end
        # Float32 throughout: the forward at t = 0 floored t at the Float64 literal 1e-10
        hw32 = ShortRate.HullWhite(0.1f0, 0.01f0, Yield.Constant(Continuous(0.04f0)))
        @test discount(hw32, 1.0f0, 2.0f0, 0.04f0) isa Float32
        @test Yield.instantaneous_forward(hw32, 0.0f0) isa Rate{Float32, Continuous}
    end

    @testset "conditional prices take the short rate as a number or a Rate" begin
        curve = ZeroRateCurve([0.02, 0.03, 0.035], [1.0, 5.0, 10.0])
        models = (
            ShortRate.Vasicek(0.1, 0.03, 0.01, 0.02), ShortRate.CoxIngersollRoss(0.1, 0.03, 0.05, 0.02),
            ShortRate.HullWhite(0.1, 0.01, curve),
        )
        p = Periodic(0.03, 2)
        for m in models
            @test discount(m, 1.0, 5.0, Continuous(0.03)) == discount(m, 1.0, 5.0, 0.03)
            @test discount(m, 1.0, 5.0, p) == discount(m, 1.0, 5.0, rate(Continuous(p)))
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # CIR simulation with Feller-violating parameters
    # ──────────────────────────────────────────────────────────────────────────

    @testset "CIR simulation with Feller violation" begin
        # 2ab = 0.02 < σ² = 0.25 — Feller violated, truncation scheme needed
        cir_fv = ShortRate.CoxIngersollRoss(0.1, 0.1, 0.5, Continuous(0.05))
        rng = Random.MersenneTwister(42)
        scenarios = simulate(cir_fv; n_scenarios = 100, timestep = 1 / 52, horizon = 5.0, rng)
        # All discounts should be positive and finite
        for sc in scenarios
            @test discount(sc, 3.0) > 0
            @test isfinite(discount(sc, 3.0))
            # Only the truncated (non-negative) rate may enter the discount
            # integral, so pathwise discounts are non-increasing in T even
            # when the auxiliary state goes negative
            @test discount(sc, 4.0) <= discount(sc, 3.0)
            # short_rate reports the observed (truncated) rate
            @test rate(short_rate(sc, 2.5)) >= 0
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # pv_mc with Hull-White
    # ──────────────────────────────────────────────────────────────────────────

    @testset "pv_mc with Hull-White" begin
        curve = Yield.Constant(Continuous(0.05))
        hw = ShortRate.HullWhite(0.1, 0.02, curve)
        bond = Bond.Fixed(0.05, Periodic(2), 5)
        rng = Random.MersenneTwister(42)
        mc_pv = pv_mc(hw, bond; n_scenarios = 2000, timestep = 1 / 12, rng)
        analytical_pv = present_value(hw, bond)
        @test mc_pv ≈ analytical_pv rtol = 0.03
    end

    # ──────────────────────────────────────────────────────────────────────────
    # Vasicek derivative pricing
    # ──────────────────────────────────────────────────────────────────────────

    @testset "Vasicek derivative pricing" begin
        v = ShortRate.Vasicek(0.1, 0.05, 0.015, Continuous(0.03))

        @testset "ZCB call/put with put-call parity" begin
            T, S, K = 1.0, 5.0, 0.75
            call = present_value(v, Option.ZCBCall(T, S, K))
            put = present_value(v, Option.ZCBPut(T, S, K))
            P0S = discount(v, S)
            P0T = discount(v, T)
            @test call - put ≈ P0S - K * P0T atol = 1.0e-10
        end

        @testset "cap-floor parity" begin
            strike = 0.05
            freq = 2
            mat = 4.0
            τ = 1.0 / freq
            n_periods = round(Int, mat * freq)
            cap = present_value(v, Option.Cap(strike, freq, mat))
            flr = present_value(v, Option.Floor(strike, freq, mat))
            annuity = sum(discount(v, i * τ) for i in 2:n_periods)
            swap_value = discount(v, τ) - discount(v, n_periods * τ) - strike * τ * annuity
            @test cap - flr ≈ swap_value atol = 1.0e-8
        end

        @testset "no caplets: a positive zero in the model's type (#288)" begin
            # a one-period cap's only caplet would reset at 0, so it has none
            @test present_value(v, Option.Cap(0.05, 2, 0.5)) === 0.0
            @test present_value(v, Option.Floor(0.05, 2, 0.5)) === 0.0
            mb = ShortRate.Vasicek(big"0.1", big"0.03", big"0.01", big"0.04")
            hb = ShortRate.HullWhite(big"0.1", big"0.01", Yield.Constant(Continuous(big"0.03")))
            for m in (mb, hb), c in (Option.Cap(big"0.03", 2, big"0.5"), Option.Floor(big"0.03", 2, big"0.5"))
                x = present_value(m, c)
                @test x isa BigFloat && iszero(x) && !signbit(x)
            end
            vd = ShortRate.Vasicek(0.1, 0.05, ForwardDiff.Dual(0.015, 1.0), Continuous(0.03))
            @test present_value(vd, Option.Cap(0.05, 2, 0.5)) === zero(present_value(vd, Option.Cap(0.05, 2, 1.0)))
        end

        @testset "swaption payer-receiver parity" begin
            expiry = 1.0
            swap_mat = 6.0
            strike = 0.05
            freq = 2
            τ = 1.0 / freq

            payer = present_value(v, Option.Swaption(expiry, swap_mat, strike, freq; payer = true))
            receiver = present_value(v, Option.Swaption(expiry, swap_mat, strike, freq; payer = false))

            n_payments = round(Int, (swap_mat - expiry) * freq)
            payment_times = [expiry + i * τ for i in 1:n_payments]
            annuity = sum(discount(v, Ti) for Ti in payment_times)
            fwd_swap = discount(v, expiry) - discount(v, swap_mat) - strike * τ * annuity
            @test payer - receiver ≈ fwd_swap atol = 1.0e-6
        end

        @testset "Vasicek matches HW with flat curve" begin
            # Vasicek(a, b, σ, r₀) should give the same ZCB option prices as
            # HullWhite(a, σ, flat_curve_at_vasicek_ZCB_prices) — but only if
            # the HW curve exactly matches Vasicek's term structure.
            # Simpler check: compare Vasicek option to HW with Vasicek as the curve.
            # Since HW discount delegates to the curve, this is self-consistent.

            # Use Vasicek itself as the "curve" for HW
            hw_equiv = ShortRate.HullWhite(v.a, v.σ, v)

            T, S, K = 1.0, 5.0, 0.75
            v_call = present_value(v, Option.ZCBCall(T, S, K))
            hw_call = present_value(hw_equiv, Option.ZCBCall(T, S, K))
            @test v_call ≈ hw_call rtol = 1.0e-8

            v_cap = present_value(v, Option.Cap(0.05, 2, 4.0))
            hw_cap = present_value(hw_equiv, Option.Cap(0.05, 2, 4.0))
            @test v_cap ≈ hw_cap rtol = 1.0e-8
        end
    end

    # ──────────────────────────────────────────────────────────────────────────
    # short_rate accessor
    # ──────────────────────────────────────────────────────────────────────────

    @testset "short_rate accessor" begin
        import DataInterpolations
        # Manual RatePath: cumulative = [0, 0.03, 0.065, 0.10] at [0, 1, 2, 3]
        # Linear interp slopes: 0.03 (0→1), 0.035 (1→2), 0.035 (2→3)
        ts = [0.0, 1.0, 2.0, 3.0]
        cum = [0.0, 0.03, 0.065, 0.1]
        interp = DataInterpolations.LinearInterpolation(
            cum, ts;
            extrapolation = DataInterpolations.ExtrapolationType.Extension
        )
        rp = RatePath(interp)

        # An integral alone records no rates; its forward is each segment's slope
        @test_throws ArgumentError short_rate(rp, 1.0)
        @test Yield.instantaneous_forward(rp, 0.5) ≈ Continuous(0.03)
        @test Yield.instantaneous_forward(rp, 1.5) ≈ Continuous(0.035)
        @test Yield.instantaneous_forward(rp, 2.5) ≈ Continuous(0.035)

        # Test with simulated paths
        v = ShortRate.Vasicek(0.3, 0.05, 0.02, Continuous(0.03))
        rng = Random.MersenneTwister(42)
        scenarios = simulate(v; n_scenarios = 10, timestep = 1 / 12, horizon = 5.0, rng)
        # short_rate should return finite positive-ish values (Vasicek can go negative)
        for sc in scenarios
            r = short_rate(sc, 2.5)
            @test r isa Rate{Float64, Continuous} && isfinite(rate(r))
        end
    end
end

@testset "swaption Greeks through the critical rate r* (#290)" begin
    # Jamshidian's decomposition strikes each bond option at P(T₀,Tᵢ;r*), and r* moves
    # with the model parameters. A root found on Float64 values dropped ∂Kᵢ/∂r*·dr*/dθ
    # from every Greek (Vasicek ∂/∂a even had the wrong sign).
    h = 1.0e-6
    central(f, x) = [(f(x .+ h .* (eachindex(x) .== i)) - f(x .- h .* (eachindex(x) .== i))) / 2h for i in eachindex(x)]
    curve = ZeroRateCurve([0.03, 0.032, 0.035, 0.037, 0.04], [1.0, 2.0, 3.0, 5.0, 10.0])
    for sw in (Option.Swaption(1.0, 6.0, 0.035, 1), Option.Swaption(2.0, 7.0, 0.03, 2; payer = false))
        vasicek(p) = pv(ShortRate.Vasicek(p[1], p[2], p[3], Continuous(p[4])), sw)
        p0 = [0.15, 0.04, 0.01, 0.03]
        @test ForwardDiff.gradient(vasicek, p0) ≈ central(vasicek, p0) rtol = 1.0e-7
        hull_white(p) = pv(ShortRate.HullWhite(p[1], p[2], curve), sw)
        q0 = [0.1, 0.01]
        @test ForwardDiff.gradient(hull_white, q0) ≈ central(hull_white, q0) rtol = 1.0e-7
        knots(z) = pv(ShortRate.HullWhite(0.1, 0.01, reconstruct(curve; rates = z)), sw)
        z0 = rate.(knot_rates(curve))
        @test ForwardDiff.gradient(knots, z0) ≈ central(knots, z0) atol = 1.0e-7
        # the value is the primal price exactly
        d = pv(ShortRate.Vasicek(ForwardDiff.Dual(0.15, 1.0), 0.04, 0.01, Continuous(0.03)), sw)
        @test ForwardDiff.value(d) == vasicek(p0)
        # the critical-rate residual and the price accumulate in the model's number type
        a = ForwardDiff.Dual(0.15, 1.0)
        @test (@inferred pv(ShortRate.Vasicek(a, 0.04, 0.01, Continuous(0.03)), sw)) isa ForwardDiff.Dual
        @test (@inferred pv(ShortRate.HullWhite(a, 0.01, curve), sw)) isa ForwardDiff.Dual
    end
    # a small mean reversion uses the series form of B in both price and slope
    small(a) = pv(ShortRate.Vasicek(a, 0.04, 0.01, Continuous(0.03)), Option.Swaption(1.0, 6.0, 0.035, 1))
    @test ForwardDiff.derivative(small, 1.0e-3) ≈ (small(1.0e-3 + 1.0e-7) - small(1.0e-3 - 1.0e-7)) / 2.0e-7 rtol = 1.0e-5
end

@testset "affine decay factor (1 - e^{-aτ})/a near a = 0" begin
    # Vasicek's and Hull-White's B(τ) and variance factors share `__decay_integral`. Hull-White's
    # closed forms returned τ for |a| < 1e-12, with no derivative in `a`, and lost digits as
    # a → 0 (relative error 8e-8 at a = 1e-10); Vasicek's four-term Taylor branch was off by
    # 1e-9 near aτ = 0.02.
    setprecision(BigFloat, 256) do
        ref(a, τ) = (x = a * τ; abs(x) < 0.01 ? τ * sum((-x)^k / factorial(big(k + 1)) for k in 0:60) : -expm1(-x) / a)
        for a in (0.0, 1.0e-300, 1.0e-12, 1.0e-10, 1.0e-6, 1.0e-3, 0.019, 0.021, 0.19, 0.21, 0.5, 2.0), s in (1, -1),
                τ in (0.25, 1.0, 10.0, 30.0)
            @test FinanceModels.__decay_integral(s * a, τ) ≈ ref(big(s * a), big(τ)) rtol = 4eps()
            @test ForwardDiff.derivative(x -> FinanceModels.__decay_integral(x, τ), s * a) ≈
                ForwardDiff.derivative(x -> ref(x, big(τ)), big(s * a)) rtol = 1.0e-13
        end
    end
    # Hull-White's swaption Greek in `a` was 0 at a = 0 and 3.6e-7 off at a = 1e-6
    hw(a) = pv(ShortRate.HullWhite(a, 0.01, Yield.Constant(Continuous(0.03))), Option.Swaption(1.0, 6.0, 0.035, 1))
    for a in (0.0, 1.0e-6)
        @test ForwardDiff.derivative(hw, a) ≈ (hw(a + 1.0e-5) - hw(a - 1.0e-5)) / 2.0e-5 rtol = 1.0e-8
    end
end

@testset "Vasicek log bond price near a = 0" begin
    # -log P = B·r + b·(τ - B) - σ²/(2a³)·g(aτ). The closed form of A cancels for small aτ, and
    # the former two-term Taylor branch below |aτ| = 0.02 was off by up to 4.5e-7 in -log P
    # (a = 0.001, τ = 19.9). Errors are measured against a 256-bit reference, relative to the
    # size of the terms.
    setprecision(BigFloat, 256) do
        function ref(a, b, σ, r, τ)
            x = a * τ
            if abs(x) < 0.01
                φ2 = sum((-x)^k / factorial(big(k + 2)) for k in 0:60)
                h = sum((-x)^k * (big(2)^(k + 2) - 2) / factorial(big(k + 3)) for k in 0:60)
                return (τ - τ * x * φ2) * r + b * τ * x * φ2 - σ^2 * τ^3 / 2 * h
            end
            m = expm1(-x)
            return -m / a * r + b * (x + m) / a - σ^2 / (2a^3) * (x + m - m^2 / 2)
        end
        logP = FinanceModels.__vasicek_log_zcb
        for a in (0.0, 1.0e-300, 1.0e-10, 1.0e-6, 1.0e-3, 0.01, 0.019, 0.021, 0.1, 0.19, 0.21, 0.5, 1.0, 2.0),
                s in (1, -1), τ in (0.25, 1.0, 5.0, 19.9, 30.0), (b, σ, r) in ((0.05, 0.01, 0.03), (0.03, 0.2, 0.05), (-0.01, 0.1, 0.0))
            x = s * a
            abs(x * τ) > 40 && continue
            R = ref(big(x), big(b), big(σ), big(r), big(τ))
            scale = max((abs(r) + abs(b)) * τ + σ^2 * τ^3, abs(Float64(R)))
            @test abs(logP(x, b, σ, r, τ) - R) <= 8eps() * scale
            da = ForwardDiff.derivative(y -> logP(y, b, σ, r, τ), x)
            dA = ForwardDiff.derivative(y -> ref(y, big(b), big(σ), big(r), big(τ)), big(x))
            @test abs(da - dA) <= 1.0e-13 * max((abs(r) + abs(b)) * τ^2 + σ^2 * τ^4, abs(Float64(dA)))
            dτ = ForwardDiff.derivative(t -> logP(x, b, σ, r, t), τ)
            dT = ForwardDiff.derivative(t -> ref(big(x), big(b), big(σ), big(r), t), big(τ))
            @test abs(dτ - dT) <= 1.0e-13 * max(abs(r) + abs(b) + σ^2 * τ^2, abs(Float64(dT)))
        end
        @test logP(0.001, 0.05, 0.01, 0.03, 19.9) ≈ ref(big(0.001), big(0.05), big(0.01), big(0.03), big(19.9)) rtol = 4eps()
    end
    # the long rate b - σ²/(2a²) decides the limit at infinity
    @test discount(ShortRate.Vasicek(0.1, 0.05, 0.01, Continuous(0.03)), Inf) == 0.0
    @test discount(ShortRate.Vasicek(0.1, 0.001, 0.05, Continuous(0.03)), Inf) == Inf
end

@testset "Vasicek with explosive mean reversion" begin
    # For aτ < -1, B = (e^{|a|τ} - 1)/|a| grows exponentially, and B·r and B·c, c = b - σ²/(2a²), cancel
    # when r is near c: a constant 3% short rate (σ = 0, r = b, a = -0.1) priced its 500-year bond at
    # P = 1 instead of e^{-15}. Errors are measured against a 2048-bit reference, relative to the
    # size of the grouped terms.
    logP, fwd = FinanceModels.__vasicek_log_zcb, FinanceModels.__vasicek_forward
    setprecision(BigFloat, 2048) do
        function ref(a, b, σ, r, τ)
            B = -expm1(-a * τ) / a
            return B * r + (τ - B) * (b - σ^2 / (2a^2)) + σ^2 * B^2 / (4a)
        end
        ref_fwd(a, b, σ, r, τ) = r * exp(-a * τ) - b * expm1(-a * τ) - σ^2 / 2 * (-expm1(-a * τ) / a)^2
        for a in (-1.0, -0.3, -0.1, -0.02), τ in (5.0, 30.0, 100.0, 500.0),
                (b, σ, r) in ((0.03, 0.0, 0.03), (0.03, 0.0, 0.05), (0.04, 0.001, 0.04), (0.05, 0.01, 0.03))
            a * τ < -1 || continue
            R = ref(big(a), big(b), big(σ), big(r), big(τ))
            abs(R) < 700 || continue   # P representable in Float64
            B, c = -expm1(-a * τ) / a, b - σ^2 / (2a^2)
            scale = abs(B * (r - c)) + abs(c * τ) + (σ * B)^2 / (4abs(a))
            @test abs(logP(a, b, σ, r, τ) - R) <= 8eps() * scale
            F = ref_fwd(big(a), big(b), big(σ), big(r), big(τ))
            @test abs(fwd(a, b, σ, r, τ) - F) <= 8eps() * (abs(r - b) * exp(-a * τ) + abs(b) + (σ * B)^2 / 2)
            # the derivatives in a and r follow the grouped form too
            da = ForwardDiff.derivative(y -> logP(y, b, σ, r, τ), a)
            dA = ForwardDiff.derivative(y -> ref(y, big(b), big(σ), big(r), big(τ)), big(a))
            @test abs(da - dA) <= 1.0e-12 * (abs(Float64(dA)) + τ * scale)
            dr = ForwardDiff.derivative(y -> logP(a, b, σ, y, τ), r)
            @test dr ≈ B rtol = 1.0e-14
        end
        # Second derivatives keep the partials of a zero weight: with σ = 0 and r = b, ∂²P/∂σ² > 0
        # comes from σ's partials alone.
        for (a, τ) in ((-1.0, 300.0), (-0.1, 500.0))
            p = [a, 0.03, 0.0, 0.03]
            H = ForwardDiff.hessian(q -> discount(ShortRate.Vasicek(q[1], q[2], q[3], Continuous(q[4])), τ), p)
            R = ForwardDiff.hessian(q -> exp(-ref(q..., big(τ))), big.(p))
            @test H[3, 3] > 0
            @test all(map((h, r) -> abs(h - r) <= 1.0e-13 * abs(r), H, R))
        end
    end
    # A constant short rate prices like a constant curve, whatever the mean reversion.
    for a in (-1.0, -0.1, 0.1)
        m = ShortRate.Vasicek(a, 0.03, 0.0, Continuous(0.03))
        @test discount(m, 500) ≈ exp(-15) rtol = 1.0e-12
        @test rate(Yield.instantaneous_forward(m, 500)) ≈ 0.03 rtol = 1.0e-12
        @test rate(zero(m, 500)) ≈ 0.03 rtol = 1.0e-12
    end
    # Also where e^{|a|τ} overflows (at a = -1, from τ ≈ 88.7 in Float32 and 709.8 in Float64) or its
    # derivative in a does (from τ ≈ 84.3 and 703): the terms with zero weights are zero.
    for T in (Float32, Float64), τ in T.((85, 100, 709, 710, 1000, Inf))
        m = ShortRate.Vasicek(-one(T), T(0.03), zero(T), Continuous(T(0.03)))
        @test discount(m, τ) isa T
        @test discount(m, τ) ≈ exp(-T(0.03) * τ)
        @test rate(Yield.instantaneous_forward(m, τ)) == T(0.03)
        isfinite(τ) && @test rate(zero(m, τ)) ≈ T(0.03)
        @test ForwardDiff.derivative(a -> discount(ShortRate.Vasicek(a, T(0.03), zero(T), Continuous(T(0.03))), τ), -one(T)) == 0
    end
    # The gradient in (a, b, σ, r) is (0, P·(B - τ), 0, -P·B), also where B is finite but ∂B/∂a is not.
    for (T, τ) in ((Float32, 85), (Float64, 709))
        P, B = exp(-big(T(0.03)) * τ), expm1(big(τ))
        g = ForwardDiff.gradient(q -> discount(ShortRate.Vasicek(q[1], q[2], q[3], Continuous(q[4])), T(τ)), T[-1, 0.03, 0, 0.03])
        @test g[1] == g[3] == 0
        @test g[2] ≈ P * (B - τ) rtol = 8eps(T)
        @test g[4] ≈ -P * B rtol = 8eps(T)
    end
end

@testset "affine series keep the working precision" begin
    # The series coefficients are exact, so Float32 inputs price in Float32 on both sides of the
    # |aτ| = 0.2 threshold, and a BigFloat limit at a = 0 is exact to its own precision.
    for a in (0.001f0, 0.5f0)   # aτ = 0.001 (series) and 0.5 (closed form)
        v = ShortRate.Vasicek(a, 0.05f0, 0.01f0, Continuous(0.03f0))
        @test discount(v, 1.0f0) isa Float32
        @test discount(v, 0.0f0, 1.0f0, 0.03f0) isa Float32
        @test FinanceModels.__decay_integral(a, 1.0f0) isa Float32
        @test ForwardDiff.derivative(x -> FinanceModels.__decay_integral(x, 1.0f0), a) isa Float32
    end
    setprecision(BigFloat, 256) do
        # a = b = r = 0: -log P = -σ²τ³/6, so P = exp(1/6) at σ = τ = 1
        v = ShortRate.Vasicek(big(0.0), big(0.0), big(1.0), Continuous(big(0.0)))
        @test discount(v, big(1.0)) ≈ exp(big(1) / 6) rtol = 4eps(BigFloat)
        @test FinanceModels.__decay_integral(big(0.0), big(3.0)) == 3
        # accurate to the type's own rounding on both sides of its narrower series band
        for x in big(10.0) .^ (-9:0.5:0)
            @test FinanceModels.__decay_integral(x, big(1.0)) ≈ setprecision(() -> -expm1(-x) / x, 1024) rtol = 4eps(BigFloat)
        end
        @test FinanceModels.__vasicek_log_zcb(big(0.0), big"0.05", big(0.0), big"0.03", big(10.0)) ≈ big"0.3" rtol = 4eps(BigFloat)
    end
end

@testset "Vasicek at an infinite horizon without drift" begin
    # with b = σ²/(2a²) the drift term vanishes; it was 0·∞ = NaN at τ = ∞ (a > 0)
    @test discount(ShortRate.Vasicek(0.1, 0.0, 0.0, Continuous(0.03)), Inf) ≈ exp(-0.3) rtol = 1.0e-14
    a, σ = 0.1, 0.01
    @test discount(ShortRate.Vasicek(a, σ^2 / (2a^2), σ, Continuous(0.03)), Inf) ≈ exp(-(0.03 / a + σ^2 / (4a^3))) rtol = 1.0e-14
    # at a finite horizon, derivatives through a coefficient whose value is zero keep its term
    τ = 10.0
    x, m = a * τ, expm1(-a * τ)
    L(v) = -log(discount(v, τ))
    @test ForwardDiff.derivative(b -> L(ShortRate.Vasicek(a, b, 0.0, Continuous(0.03))), 0.0) ≈ (x + m) / a rtol = 1.0e-12
    @test ForwardDiff.derivative(s -> ForwardDiff.derivative(σ -> L(ShortRate.Vasicek(a, 0.0, σ, Continuous(0.03))), s), 0.0) ≈
        (-(x + m) + m^2 / 2) / a^3 rtol = 1.0e-10
end

@testset "simulation_steps: the grid of a simulation" begin
    # roundoff does not add a step: 0.07 / 0.01 is 7.000000000000001
    @test FinanceModels.simulation_steps(0.07, 0.01) == (; nsteps = 7, aligned = true)
    @test FinanceModels.simulation_steps(1.0, 1 / 12) == (; nsteps = 12, aligned = true)
    @test FinanceModels.simulation_steps(0.7f0, 0.1f0) == (; nsteps = 7, aligned = true)
    # an unaligned horizon takes the first grid point beyond it
    @test FinanceModels.simulation_steps(0.9, 0.5) == (; nsteps = 2, aligned = false)
    for (h, dt) in ((0.0, 0.1), (-1.0, 0.1), (Inf, 0.1), (1.0, 0.0), (1.0, NaN))
        @test_throws ArgumentError FinanceModels.simulation_steps(h, dt)
    end
    # simulate uses that grid: 7 steps to 0.07, and the path ends there
    v = ShortRate.Vasicek(0.1, 0.03, 0.01, Continuous(0.03))
    p = only(simulate(v; n_scenarios = 1, timestep = 0.01, horizon = 0.07))
    @test length(p.interp.t) == 8
    @test last(p.interp.t) == 0.07
    @test discount(p, 0.07) isa Real
    @test_throws FinanceModels.DataInterpolations.RightExtrapolationError discount(p, 0.08)
    # a payment at the horizon is accepted, and one beyond it throws
    @test present_value(p, Cashflow(1.0, 0.07)) == discount(p, 0.07)
    @test_throws FinanceModels.DataInterpolations.RightExtrapolationError present_value(p, Cashflow(1.0, 0.08))
    # Float32 inputs give the same grid
    p32 = only(simulate(v; n_scenarios = 1, timestep = 0.1f0, horizon = 0.7f0))
    @test length(p32.interp.t) == 8
    @test present_value(p32, Cashflow(1.0, 0.7f0)) isa Real
    # an aligned path ends at its horizon, whichever side n·dt rounds to (3 · 0.1 is
    # 0.30000000000000004, 3 · 0.3 is 0.8999999999999999): a payment at the horizon is valued, and
    # one at the next representable time throws
    for (h, dt) in ((0.3, 0.1), (0.9, 0.3), (0.07, 0.01), (0.3f0, 0.1f0), (0.9f0, 0.3f0))
        ph = only(simulate(v; n_scenarios = 1, timestep = dt, horizon = h))
        @test last(ph.interp.t) == h
        @test length(ph.interp.t) == FinanceModels.simulation_steps(h, dt).nsteps + 1
        @test present_value(ph, Cashflow(1.0, h)) > 0
        @test_throws FinanceModels.DataInterpolations.RightExtrapolationError present_value(ph, Cashflow(1.0, nextfloat(h)))
    end
    # only the endpoint moves: the steps and the draws are those of a longer simulation's start
    p3 = only(simulate(v; n_scenarios = 1, timestep = 0.1, horizon = 0.3, rng = Random.MersenneTwister(7)))
    p5 = only(simulate(v; n_scenarios = 1, timestep = 0.1, horizon = 0.5, rng = Random.MersenneTwister(7)))
    @test p3.interp.u == p5.interp.u[1:4]
    @test p3._rates == p5._rates[1:4]
    @test p3.interp.t[1:3] == p5.interp.t[1:3]
    # an unaligned horizon is covered by the extra step
    q = only(simulate(v; n_scenarios = 1, timestep = 0.5, horizon = 0.9))
    @test last(q.interp.t) == 1.0
    @test length(q.interp.t) == FinanceModels.simulation_steps(0.9, 0.5).nsteps + 1
end

@testset "Hull-White drift on the published grid" begin
    # Without volatility, a Hull-White path is the initial curve's instantaneous forward at every
    # simulated time. The times are the path's own: an aligned grid ends at the horizon, while
    # n·dt can round to either side of it, and at a kink of the forward the two sides differ.
    forwards(curve, ts) = [rate(Yield.instantaneous_forward(curve, t)) for t in ts]
    function zero_vol_path(curve, timestep, horizon)
        hw = ShortRate.HullWhite(0.2, 0.0, curve)
        p = only(simulate(hw; n_scenarios = 1, timestep, horizon, rng = Random.Xoshiro(1)))
        ts = FinanceModels.simulation_times(p)
        return ts, [rate(short_rate(p, t)) for t in ts]
    end

    # Linear zero rates have a forward that jumps at each knot. Three steps of 0.3 are
    # 0.8999999999999999, left of the knot at 0.9, where the forward is 3.5%; the path ends at 0.9
    # itself, where the right-hand forward is 20%.
    curve = ZeroRateCurve([0.01, 0.02, 0.08], [0.3, 0.9, 1.2], Spline.Linear())
    @test rate(Yield.instantaneous_forward(curve, 3 * 0.3)) ≈ 0.035
    ts, rates = zero_vol_path(curve, 0.3, 0.9)
    @test last(ts) == 0.9
    @test last(rates) ≈ 0.2
    @test rates ≈ forwards(curve, ts) rtol = 1.0e-14

    # The other direction: three steps of 0.1 are 0.30000000000000004. With a knot there, the path
    # ends at 0.3, left of the knot.
    @test 3 * 0.1 == nextfloat(0.3)
    late_knot = ZeroRateCurve([0.01, 0.02, 0.08], [nextfloat(0.3), 0.9, 1.2], Spline.Linear())
    @test !(rate(Yield.instantaneous_forward(late_knot, 3 * 0.1)) ≈ rate(Yield.instantaneous_forward(late_knot, 0.3)))
    ts, rates = zero_vol_path(late_knot, 0.1, 0.3)
    @test last(ts) == 0.3
    @test rates ≈ forwards(late_knot, ts) rtol = 1.0e-14

    # An unaligned horizon is covered by an extra step, and its grid keeps its own multiples of the
    # step: 0.8999999999999999 stays left of the knot at 0.9, and the path ends on the knot at 1.2.
    ts, rates = zero_vol_path(curve, 0.3, 1.0)
    @test ts == [0.0, 0.3, 0.6, 3 * 0.3, 4 * 0.3]
    @test rates[4] ≈ 0.035
    @test rates ≈ forwards(curve, ts) rtol = 1.0e-14

    # Other grids through the same knots, aligned and not
    for (timestep, horizon) in ((0.1, 0.9), (0.1, 1.2), (0.3, 1.2), (0.25, 1.1), (0.07, 0.9))
        ts, rates = zero_vol_path(curve, timestep, horizon)
        @test rates ≈ forwards(curve, ts) rtol = 1.0e-14
    end

    # With volatility, the path is that drift plus an Ornstein-Uhlenbeck process that does not
    # depend on the curve: the same draws leave the same process around any initial curve.
    function ou_part(curve)
        hw = ShortRate.HullWhite(0.2, 0.015, curve)
        p = only(simulate(hw; n_scenarios = 1, timestep = 0.3, horizon = 0.9, rng = Random.Xoshiro(5)))
        ts = FinanceModels.simulation_times(p)
        return [rate(short_rate(p, t)) for t in ts] .- FinanceModels.__hw_alpha.(Ref(hw), ts)
    end
    @test ou_part(curve) ≈ ou_part(Yield.Constant(Continuous(0.03))) atol = 1.0e-15
    @test !iszero(last(ou_part(curve)))

    # A custom model's cache defined on the step length and count is still built, and its step
    # receives the grid's own start time.
    for (timestep, horizon) in ((0.3, 0.9), (0.1, 0.3), (0.3, 1.0))
        p = only(simulate(ClockStochasticModel(); n_scenarios = 1, timestep, horizon))
        ts = FinanceModels.simulation_times(p)
        @test [rate(short_rate(p, t)) for t in ts[2:end]] == ts[1:(end - 1)] .+ timestep
        grid = FinanceModels.__sim_grid(horizon, timestep)
        @test FinanceModels.__sim_cache(ClockStochasticModel(), grid) == (; dt = timestep, n_steps = length(ts) - 1)
    end
end

@testset "Hull-White discounting follows the initial curve" begin
    zero_vol(curve) = ShortRate.HullWhite(0.2, 0.0, curve)
    path(hw, timestep, horizon) =
        only(simulate(hw; n_scenarios = 1, timestep, horizon, rng = Random.Xoshiro(1)))

    # A payment's value does not depend on how far the simulation runs past it. The curve is flat at
    # 2% through 0.9, where its forward jumps to 20%. A path that ends at 0.9 records the 20% there,
    # and discounts the step before it at the 2% the curve has over it.
    curve = ZeroRateCurve([0.02, 0.02, 0.08], [0.3, 0.9, 1.2], Spline.Linear())
    hw = zero_vol(curve)
    payment = Cashflow(100.0, 0.9)
    @test present_value(curve, payment) ≈ 100 * exp(-0.02 * 0.9)
    for horizon in (0.9, 1.0, 1.2)
        @test pv_mc(hw, payment; n_scenarios = 1, timestep = 0.3, horizon) ≈ 100 * exp(-0.02 * 0.9) rtol = 1.0e-14
    end
    p = path(hw, 0.3, 0.9)
    @test rate(short_rate(p, 0.9)) ≈ 0.2
    # inside the last step too, where the path interpolates its integral
    @test all(t -> discount(p, t) ≈ exp(-0.02 * t), 0.6:0.05:0.9)
    # The path's forward over that step is the curve's 2%, not the 11% average of the step's two
    # short rates.
    @test rate(Yield.instantaneous_forward(p, 0.6)) ≈ 0.02
    @test (rate(short_rate(p, 0.6)) + rate(short_rate(p, 0.9))) / 2 ≈ 0.11

    # A forward too large to add to: with the last knot one rounding past 0.9, the curve is still
    # flat at 2% through 0.9 and its forward there is near 5e14. The last step keeps its discount.
    steep = ZeroRateCurve([0.02, 0.02, 0.08], [0.3, 0.9, nextfloat(0.9)], Spline.Linear())
    @test rate(Yield.instantaneous_forward(steep, 0.9)) > 1.0e14
    @test present_value(steep, payment) ≈ 100 * exp(-0.02 * 0.9)
    @test pv_mc(zero_vol(steep), payment; n_scenarios = 1, timestep = 0.3, horizon = 0.9) ≈ 100 * exp(-0.02 * 0.9) rtol = 1.0e-14

    # Without volatility the path's discount factors are the curve's at every grid time, whichever
    # grid times fall on knots. Knots at whole years lie exactly on a half-year grid.
    yearly = ZeroRateCurve([0.02, 0.02, 0.08, 0.03], [1.0, 2.0, 3.0, 5.0], Spline.Linear())
    for (c, timestep, horizon) in (
            (yearly, 0.5, 5.0), (yearly, 0.25, 4.0), (yearly, 1.0, 5.0), (yearly, 0.3, 4.1),
            (curve, 0.3, 0.9), (curve, 0.3, 1.2), (curve, 0.1, 1.2), (curve, 0.07, 0.9),
        )
        p = path(zero_vol(c), timestep, horizon)
        ts = FinanceModels.simulation_times(p)
        @test [discount(p, t) for t in ts] ≈ [discount(c, t) for t in ts] rtol = 1.0e-14
    end

    # With volatility, the expected path discount factor is the curve's: at the knots, where the
    # forward jumps by as much as 25 points, and between them. The trapezoid on the rest of the rate
    # leaves a relative bias of order σ²·t·dt²/8: 6e-6 here at t = 5, a fiftieth of the standard
    # error.
    vol = ShortRate.HullWhite(0.2, 0.01, yearly)
    n = 20_000
    paths = simulate(vol; n_scenarios = n, timestep = 0.5, horizon = 5.0, rng = Random.Xoshiro(7))
    for t in (1.0, 1.5, 2.0, 3.0, 5.0)
        d = [discount(p, t) for p in paths]
        μ = sum(d) / n
        se = sqrt(sum(abs2, d .- μ) / (n - 1) / n)
        @test abs(μ - discount(yearly, t)) < 4se
    end

    # Sensitivities to the curve's rates flow through the same integral
    tenors = [1.0, 2.0, 3.0, 5.0]
    flows = [Cashflow(10.0, 1.0), Cashflow(10.0, 2.0), Cashflow(110.0, 3.0)]
    on_curve(z) = sum(cf -> present_value(ZeroRateCurve(z, tenors, Spline.Linear()), cf), flows)
    on_paths(z) = sum(flows) do cf
        pv_mc(zero_vol(ZeroRateCurve(z, tenors, Spline.Linear())), cf; n_scenarios = 1, timestep = 0.5, horizon = 5.0)
    end
    z = [0.02, 0.02, 0.08, 0.03]
    @test ForwardDiff.gradient(on_paths, z) ≈ ForwardDiff.gradient(on_curve, z) rtol = 1.0e-12

    # A sensitivity that the curve's forward at 0 does not carry: a spread between 0.25 and 0.75.
    # With one annual step it lies inside the step, and neither end's forward has it; with half-year
    # steps the middle grid time's forward does. Each path discounts the payment at 1 by the spread
    # for half a year, so the price's derivative is minus half the price, with volatility too.
    payment = Cashflow(100.0, 1.0)
    direct(s) = present_value(SpreadCurve(s, 0.25, 0.75), payment)
    @test direct(0.01) ≈ 100 * exp(-0.025)
    for timestep in (1.0, 0.5), (σ, n) in ((0.0, 1), (0.01, 50))
        spread_pv(s) = pv_mc(
            ShortRate.HullWhite(0.2, σ, SpreadCurve(s, 0.25, 0.75)), payment;
            n_scenarios = n, timestep, horizon = 1.0, rng = Random.Xoshiro(3)
        )
        price = spread_pv(0.01)
        iszero(σ) && @test price ≈ direct(0.01) rtol = 1.0e-14
        @test ForwardDiff.derivative(spread_pv, 0.01) ≈ -price / 2 rtol = 1.0e-13
    end
    @test ForwardDiff.derivative(direct, 0.01) ≈ -direct(0.01) / 2
end

@testset "short_rate: the simulated rate at grid times" begin
    # The 7.0 simulation loop, which kept only the integral, replayed with the same internals
    function legacy(model, timestep, horizon, rng)
        grid = FinanceModels.__sim_grid(horizon, timestep)
        dt = grid.dt
        cache = FinanceModels.__sim_cache(model, grid)
        r0 = FinanceModels.__sim_initial_rate(model)
        T = FinanceModels.__sim_eltype(model, r0)
        cumulative = Vector{T}(undef, grid.nsteps + 1)
        cumulative[1] = zero(T)
        observed = Any[FinanceModels.__observed_rate(model, r0)]
        r = r0
        for j in 1:grid.nsteps
            r_new = FinanceModels.__step(model, r, dt, sqrt(dt), randn(rng), grid.times[j], cache, j)
            cumulative[j + 1] = cumulative[j] +
                0.5 * (FinanceModels.__observed_rate(model, r) + FinanceModels.__observed_rate(model, r_new)) * dt
            push!(observed, FinanceModels.__observed_rate(model, r_new))
            r = r_new
        end
        return cumulative, observed
    end
    bits(x::ForwardDiff.Dual) = (ForwardDiff.value(x), Tuple(ForwardDiff.partials(x)))
    bits(x) = x
    parts(x::ForwardDiff.Dual) = [ForwardDiff.value(x); collect(ForwardDiff.partials(x))]
    parts(x) = [x]

    curve = Yield.Constant(Continuous(0.03))
    dual = ForwardDiff.Dual{Nothing}(0.136, 1.0)
    models = (
        ShortRate.Vasicek(0.136, 0.0168, 0.0119, Continuous(0.01)),
        ShortRate.Vasicek(0.1f0, 0.03f0, 0.01f0, Continuous(0.03f0)),
        ShortRate.Vasicek(dual, 0.0168, 0.0119, Continuous(0.01)),
        # Feller violated: the auxiliary state goes negative and the observed rate clips at 0
        ShortRate.CoxIngersollRoss(0.1, 0.1, 0.5, Continuous(0.05)),
        ShortRate.CoxIngersollRoss(dual, 0.1, 0.5, Continuous(0.05)),
        ShortRate.HullWhite(0.1, 0.01, curve),
        ShortRate.HullWhite(dual, 0.01, curve),
        TestStochasticModel(0.03),
    )
    for m in models
        rng_a, rng_b = Random.Xoshiro(11), Random.Xoshiro(11)
        p = only(simulate(m; n_scenarios = 1, timestep = 0.1, horizon = 3.0, rng = rng_a))
        cumulative, observed = legacy(m, 0.1, 3.0, rng_b)
        # the integral, its type and the draws are those of the 7.0 loop
        @test eltype(p.interp.u) == eltype(cumulative)
        if m isa ShortRate.HullWhite
            # Hull-White integrates its curve's forward as the curve's log-discount and only the
            # rest of the rate by the trapezoid. A flat curve's forward integrates the same either
            # way, so here the two differ by rounding, in value and in the derivative.
            @test reduce(vcat, parts.(p.interp.u)) ≈ reduce(vcat, parts.(cumulative)) rtol = 1.0e-13
        else
            @test isequal(bits.(p.interp.u), bits.(cumulative))
        end
        @test rng_a == rng_b
        # the recorded rates are the observed states, at the precision they were integrated in (the
        # initial rate is a plain number in a model whose other parameters carry derivatives)
        @test eltype(p._rates) == promote_type(eltype(cumulative), Float64)
        @test isequal(bits.(p._rates), bits.(convert.(eltype(p._rates), observed)))
        @test all(k -> isequal(bits(rate(short_rate(p, p.interp.t[k]))), bits(p._rates[k])), eachindex(p._rates))
    end
    # a Float32 model's integral stays Float32 while its states are recorded as the Float64 values
    # it integrated
    p32 = only(simulate(models[2]; n_scenarios = 1, timestep = 0.1, horizon = 1.0, rng = Random.Xoshiro(1)))
    @test eltype(p32.interp.u) == Float32 && eltype(p32._rates) == Float64
    # the clipped CIR rate is recorded as max(x, 0), and some states clip on this path
    pc = only(simulate(models[4]; n_scenarios = 1, timestep = 1 / 52, horizon = 5.0, rng = Random.Xoshiro(3)))
    @test all(>=(0), pc._rates) && any(iszero, pc._rates)
    # a Float64 model and its ForwardDiff counterpart draw the same shocks
    rng_f, rng_d = Random.Xoshiro(5), Random.Xoshiro(5)
    pf = only(simulate(models[1]; n_scenarios = 1, timestep = 0.1, horizon = 3.0, rng = rng_f))
    pd = only(simulate(models[3]; n_scenarios = 1, timestep = 0.1, horizon = 3.0, rng = rng_d))
    @test rng_f == rng_d
    @test ForwardDiff.value.(pd._rates) == pf._rates

    # the recorded rate is the conditional discount's state
    v = models[1]
    p = only(simulate(v; n_scenarios = 1, timestep = 1 / 12, horizon = 10.0, rng = Random.Xoshiro(2)))
    r5 = short_rate(p, 5.0)
    @test discount(v, 5.0, 10.0, r5) == discount(v, 5.0, 10.0, rate(r5))
    @test short_rate(p, 5) == r5
    @test short_rate(p, 60 * (1 / 12)) == r5

    # grid lookup: an unaligned horizon of 0.95 is covered by the step to 1.0
    q = only(simulate(v; n_scenarios = 1, timestep = 0.1, horizon = 0.95, rng = Random.Xoshiro(4)))
    ts = FinanceModels.simulation_times(q)
    @test ts == q.interp.t && first(ts) == 0.0 && last(ts) ≈ 1.0
    for k in eachindex(ts)
        @test short_rate(q, ts[k]) == Continuous(q._rates[k])
        @test short_rate(q, nextfloat(ts[k])) == short_rate(q, ts[k])
        k > 1 && @test short_rate(q, prevfloat(ts[k])) == short_rate(q, ts[k])
    end
    @test short_rate(q, prevfloat(0.0)) == short_rate(q, 0.0)
    # times between grid points, the off-grid horizon itself, and times outside the grid have no
    # simulated rate
    for t in (0.05, 0.95, 0.35, last(ts) + 0.01, -0.01, 2.0, NaN)
        @test_throws DomainError short_rate(q, t)
    end
    # the times are a copy
    ts[1] = 99.0
    @test FinanceModels.simulation_times(q)[1] == 0.0
end

@testset "CIR simulation derivatives through clipped states" begin
    # √ of a state that full truncation clips to an exact zero gave 0·∞ = NaN partials, which then
    # spread through the rest of the path; the clipped state now contributes nothing
    D = ForwardDiff.Dual{Nothing}
    @test FinanceModels.__strong_zero_sqrt(4.0) == 2.0
    @test ForwardDiff.partials(FinanceModels.__strong_zero_sqrt(D(4.0, 1.0)))[1] == 0.25
    @test ForwardDiff.partials(FinanceModels.__strong_zero_sqrt(D(0.0, 0.0)))[1] == 0.0
    @test ForwardDiff.partials(FinanceModels.__strong_zero_sqrt(D(0.0, 1.0)))[1] == Inf
    # second derivative of √x at 4 is -1/(4·4^{3/2}) = -1/32
    @test ForwardDiff.derivative(x -> ForwardDiff.derivative(FinanceModels.__strong_zero_sqrt, x), 4.0) ≈ -1 / 32
    @test ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> FinanceModels.__strong_zero_sqrt(max(y, zero(y))), x), -1.0) == 0.0

    # a = 0.1, b = 0.1, σ = 0.5: 2ab = 0.02 < σ² = 0.25, so the state clips on this path
    path(a, b, σ) = only(
        simulate(
            ShortRate.CoxIngersollRoss(a, b, σ, Continuous(0.05));
            n_scenarios = 1, timestep = 0.1, horizon = 3.0, rng = Random.Xoshiro(11)
        )
    )
    @test any(iszero, path(0.1, 0.1, 0.5)._rates)
    P(θ) = discount(path(θ...), 3.0)
    θ0 = [0.1, 0.1, 0.5]
    g = ForwardDiff.gradient(P, θ0)
    @test all(isfinite, g)
    for i in 1:3
        h = zeros(3)
        h[i] = 1.0e-6
        @test g[i] ≈ (P(θ0 + h) - P(θ0 - h)) / 2.0e-6 rtol = 1.0e-5
    end
    @test g[1] ≈ -0.024368665474394646 rtol = 1.0e-5
    # second derivatives stay finite, and the values are those of a Float64 run
    @test all(isfinite, ForwardDiff.hessian(P, θ0))
    @test ForwardDiff.value(discount(path(D(0.1, 1.0), 0.1, 0.5), 3.0)) == P(θ0)

    # an integer or rational initial rate under a derivative promotes to floating point, keeping
    # its tag (the helper fixed the result to the input's dual type and threw a MethodError)
    P0(r) = discount(
        only(
            simulate(
                ShortRate.CoxIngersollRoss(0.1, 0.1, 0.5, r);
                n_scenarios = 1, timestep = 0.1, horizon = 3.0, rng = Random.Xoshiro(11)
            )
        ), 3.0
    )
    for (exact, float) in ((1 // 20, 0.05), (1, 1.0))
        d = ForwardDiff.derivative(P0, exact)
        @test d ≈ ForwardDiff.derivative(P0, float) rtol = 1.0e-12
        @test d ≈ (P0(float + 1.0e-6) - P0(float - 1.0e-6)) / 2.0e-6 rtol = 1.0e-5
    end
    s = FinanceModels.__strong_zero_sqrt(D(1 // 4, 1 // 1))
    @test s isa ForwardDiff.Dual{Nothing, Float64} && ForwardDiff.value(s) == 0.5 && ForwardDiff.partials(s)[1] == 1.0
    s32 = FinanceModels.__strong_zero_sqrt(D(4.0f0, 1.0f0))
    @test s32 isa ForwardDiff.Dual{Nothing, Float32} && ForwardDiff.partials(s32)[1] == 0.25f0
end

@testset "parameter checks read values, not derivatives" begin
    # Under ForwardDiff 1 a dual number at 0 compares by its partials, Dual(0, -1) < 0 and
    # Dual(0, 1) > 0, so a check on the whole number rejected derivatives through 0 and accepted an
    # invalid 0. The checks read the value.
    D = ForwardDiff.Dual{Nothing}
    curve = Yield.Constant(Continuous(0.03))
    for model in (
            σ -> ShortRate.Vasicek(0.1, 0.03, σ, Continuous(0.03)),
            σ -> ShortRate.CoxIngersollRoss(0.1, 0.03, σ, Continuous(0.03)),
            σ -> ShortRate.HullWhite(0.1, σ, curve),
        )
        P(σ) = discount(model(σ), 5.0)
        # a negative seed at σ = 0, and σ = (x - y)², never negative, at x = y = 0
        @test ForwardDiff.derivative(s -> P(-s), 0.0) == -ForwardDiff.derivative(P, 0.0)
        @test ForwardDiff.derivative(x -> ForwardDiff.derivative(y -> P((x - y)^2), 0.0), 0.0) == 0.0
        @test_throws ArgumentError model(D(-1.0e-3, 1.0))
    end
    # a CIR initial rate of 0, with a negative seed
    Pr(r) = discount(ShortRate.CoxIngersollRoss(0.1, 0.03, 0.02, r), 5.0)
    @test ForwardDiff.derivative(s -> Pr(-s), 0.0) == -ForwardDiff.derivative(Pr, 0.0)
    h = 1.0e-5
    @test ForwardDiff.derivative(Pr, 0.0) ≈ (-3Pr(0.0) + 4Pr(h) - Pr(2h)) / (2h) rtol = 1.0e-8
    # an invalid 0 is rejected whatever its partials
    v = ShortRate.Vasicek(0.1, 0.03, 0.01, Continuous(0.03))
    for seed in (-1.0, 0.0, 1.0)
        z = D(0.0, seed)
        @test_throws ArgumentError present_value(v, Option.ZCBCall(1.0, 2.0, z))
        @test_throws ArgumentError present_value(v, Option.ZCBCall(D(1.0, seed), 1.0, 0.9))
        @test_throws DomainError Yield.NelsonSiegel(z, 0.04, -0.02, 0.01)
        @test_throws DomainError Yield.NelsonSiegelSvensson(z, 1.0, 0.04, -0.02, 0.01, -0.005)
        @test_throws DomainError Yield.CairnsPritchard(z, 1.0, 0.0, 0.0, 0.0)
        @test_throws DomainError Yield.CairnsPritchardExtended(1.0, 2.0, z, 0.0, 0.0, 0.0, 0.0)
    end
    # a valid decay parameter retains its sensitivity after validation
    Pτ(τ) = discount(Yield.NelsonSiegel(τ, 0.04, -0.02, 0.01), 5.0)
    @test ForwardDiff.derivative(Pτ, 1.0) ≈ (Pτ(1.0 + h) - Pτ(1.0 - h)) / (2h) rtol = 1.0e-8
end

@testset "Gaussian bond options at zero and tiny volatility (#291)" begin
    # 7.0.0 switched to intrinsic values below a bond-price volatility σ_P of 1e-15: at the money the
    # σ-derivative dropped from 0.34 to 0 there, and was 0 at σ = 0.
    D(f, x) = ForwardDiff.derivative(f, x)
    a, T, S = 0.1, 1.0, 2.0
    curve = Yield.Constant(Continuous(0.03))
    hw(σ) = ShortRate.HullWhite(a, σ, curve)
    P0T, P0S = discount(curve, T), discount(curve, S)
    # a strike exactly at the money, K·P(0,T) == P(0,S)
    near(x) = [prevfloat(x, 2), prevfloat(x), x, nextfloat(x), nextfloat(x, 2)]
    atm = filter(K -> K * P0T == P0S, near(P0S / P0T))
    @test !isempty(atm)
    Katm = first(atm)
    # σ_P per unit σ, B(T,S)·√((1 - e^{-2aT})/(2a)), from 256-bit arithmetic
    vP = setprecision(BigFloat, 256) do
        A = big(a)
        Float64((1 - exp(-A * (S - T))) / A * sqrt((1 - exp(-2A * T)) / (2A)))
    end
    cutoff = 1.0e-15 / vP

    @testset "Hull-White against 256-bit references" begin
        for K in (Katm, Katm * (1 + 1.0e-12), Katm * (1 - 1.0e-12), Katm * 1.05, Katm / 1.05),
                σ in (0.0, 1.0e-300, 1.0e-200, 1.0e-160, 1.0e-20, prevfloat(cutoff), nextfloat(cutoff), 1.0e-10, 1.0e-4, 0.01)
            call(s) = pv(hw(s), Option.ZCBCall(T, S, K))
            put(s) = pv(hw(s), Option.ZCBPut(T, S, K))
            Kd = K * P0T
            if σ > 0
                ref = black_reference(P0S, Kd, σ * vP)
                @test abs(call(σ) - ref.call) <= 4eps()
                @test abs(put(σ) - ref.put) <= 4eps()
                @test abs(D(call, σ) - ref.Δcall[3] * vP) <= 1.0e-13
            else
                # the intrinsic value, and the one-sided vega: P(0,S)/√(2π) per unit σ_P at the money
                @test call(σ) == max(P0S - Kd, 0) && put(σ) == max(Kd - P0S, 0)
                @test D(call, σ) ≈ (P0S == Kd ? P0S * vP / sqrt(2π) : 0) rtol = 1.0e-14
            end
            @test abs((call(σ) - put(σ)) - (P0S - Kd)) <= 4eps()
            @test D(call, σ) == D(put, σ)
        end
        # no jump at 7.0.0's switch, or between σ = 0 and it
        f(s) = pv(hw(s), Option.ZCBCall(T, S, Katm))
        @test D(f, prevfloat(cutoff)) ≈ D(f, nextfloat(cutoff)) rtol = 1.0e-14
        @test D(f, 0.0) ≈ D(f, cutoff) rtol = 1.0e-14
    end

    @testset "Vasicek, whose forward also moves with σ" begin
        vas(σ) = ShortRate.Vasicek(a, 0.04, σ, Continuous(0.03))
        vT, vS = discount(vas(0.0), T), discount(vas(0.0), S)
        Kv = first(filter(K -> K * vT == vS, near(vS / vT)))
        for K in (Kv, Kv * 1.05, Kv / 1.05)
            call(s) = pv(vas(s), Option.ZCBCall(T, S, K))
            put(s) = pv(vas(s), Option.ZCBPut(T, S, K))
            # the derivative at σ = 0 is the limit of those at σ → 0⁺: nonzero at the money, and away
            # from it the forward's sensitivity, proportional to σ
            @test isfinite(D(call, 0.0))
            @test D(call, 0.0) ≈ D(call, 1.0e-300) rtol = 1.0e-14 atol = 1.0e-16
            @test D(call, 0.0) ≈ D(call, 1.0e-200) rtol = 1.0e-14 atol = 1.0e-16
            K == Kv && @test D(call, 0.0) ≈ vS * vP / sqrt(2π) rtol = 1.0e-14
            # at an ordinary σ, against a central difference of the same prices in 256-bit arithmetic
            fd = setprecision(BigFloat, 256) do
                cb(s) = pv(ShortRate.Vasicek(big(a), big(0.04), s, Continuous(big(0.03))), Option.ZCBCall(big(T), big(S), big(K)))
                h = big(1.0e-30)
                Float64((cb(big(0.01) + h) - cb(big(0.01) - h)) / 2h)
            end
            @test D(call, 0.01) ≈ fd rtol = 1.0e-12
            for σ in (0.0, 1.0e-300, 0.01)
                @test call(σ) - put(σ) ≈ discount(vas(σ), S) - K * discount(vas(σ), T) atol = 4eps()
            end
        end
    end

    @testset "signed and nested derivatives at σ = 0" begin
        vas(σ) = ShortRate.Vasicek(a, 0.04, σ, Continuous(0.03))
        for model in (hw, vas), K in (Katm, Katm * 1.05)
            f(s) = pv(model(s), Option.ZCBCall(T, S, K))
            @test D(s -> f(-s), 0.0) == -D(f, 0.0)
            # (x - y)² is never negative; the second derivative's term is weighted by zero
            @test D(x -> D(y -> f((x - y)^2), 0.0), 0.0) == -2D(f, 0.0)
        end
    end

    @testset "a derivative in the expiry at T = 0" begin
        # √((1 - e^{-2aT})/(2a)) has an infinite slope at T = 0, which zero volatility doesn't multiply.
        # The derivative is the one-sided limit at fixed σ_P: the discounted strike's drift times Φ(d₋),
        # 1/2 at the money, where a positive σ makes it infinite
        K0 = discount(curve, 1.0)
        for σ in (0.0, 0.01)
            θ(K) = D(t -> pv(hw(σ), Option.ZCBCall(t, 1.0, K)), 0.0)
            @test θ(K0) ≈ (σ == 0 ? 0.03 * K0 / 2 : Inf)
            @test θ(0.99 * K0) ≈ 0.03 * 0.99 * K0
            @test θ(1.01 * K0) == 0
        end
    end
end

@testset "caps, floors and swaptions at zero and tiny volatility (#291)" begin
    D(f, x) = ForwardDiff.derivative(f, x)
    curve = Yield.Constant(Continuous(0.03))
    hw(σ) = ShortRate.HullWhite(0.1, σ, curve)
    vas(σ) = ShortRate.Vasicek(0.1, 0.04, σ, Continuous(0.03))
    # the forward quarterly rate, and the 1-into-2-year forward swap rate, for at-the-money strikes
    fwd_rate = 4 * expm1(0.03 / 4)
    pays = 1.25:0.25:3.0
    swap_rate = (discount(curve, 1.0) - discount(curve, 3.0)) / (0.25 * sum(t -> discount(curve, t), pays))
    contracts = (
        (Option.Cap(K, 4, 3.0) for K in (0.02, fwd_rate, 0.04))...,
        (Option.Floor(K, 4, 3.0) for K in (0.02, fwd_rate, 0.04))...,
        (Option.Swaption(1.0, 3.0, K, 4; payer) for K in (0.02, swap_rate, 0.04), payer in (true, false))...,
    )
    for model in (hw, vas), c in contracts
        f(s) = pv(model(s), c)
        # finite down to σ = 0, where the value and derivative are the limits from above
        @test isfinite(f(0.0)) && isfinite(D(f, 0.0))
        @test f(0.0) ≈ f(1.0e-300) atol = 1.0e-16
        @test D(f, 0.0) ≈ D(f, 1.0e-300) rtol = 1.0e-12 atol = 1.0e-16
        @test D(f, 1.0e-300) ≈ D(f, 1.0e-200) rtol = 1.0e-12 atol = 1.0e-16
        # at an ordinary σ, against a central difference
        h = 1.0e-6
        @test D(f, 0.01) ≈ (f(0.01 + h) - f(0.01 - h)) / 2h rtol = 1.0e-6
        @test D(s -> f(-s), 0.0) == -D(f, 0.0)
        # a swaption's critical rate takes first-order derivatives only
        c isa Option.Swaption || @test D(x -> D(y -> f((x - y)^2), 0.0), 0.0) ≈ -2D(f, 0.0) rtol = 1.0e-14 atol = 1.0e-16
    end
    # Hull-White caps and floors against 256-bit references: each caplet is (1 + Kτ) puts on the bond
    # paying at T_pay, struck at 1/(1 + Kτ), expiring at T_reset
    A = big(0.1)
    vP(T, S) = setprecision(() -> Float64((1 - exp(-A * (S - T))) / A * sqrt((1 - exp(-2A * T)) / (2A))), BigFloat, 256)
    for K in (0.02, fwd_rate, 0.04), σ in (1.0e-300, 1.0e-16, 1.0e-15, 3.0e-15, 1.0e-14, 0.01)
        cap_value = floor_value = cap_vega = floor_vega = 0.0
        for i in 2:12
            Tr, Tp = (i - 1) * 0.25, i * 0.25
            w, v = 1.0 + K * 0.25, vP(Tr, Tp)
            ref = black_reference(discount(curve, Tp), 1.0 / w * discount(curve, Tr), σ * v)
            cap_value += w * ref.put
            floor_value += w * ref.call
            cap_vega += w * ref.Δput[3] * v
            floor_vega += w * ref.Δcall[3] * v
        end
        @test abs(pv(hw(σ), Option.Cap(K, 4, 3.0)) - cap_value) <= 1.0e-14
        @test abs(pv(hw(σ), Option.Floor(K, 4, 3.0)) - floor_value) <= 1.0e-14
        @test abs(D(s -> pv(hw(s), Option.Cap(K, 4, 3.0)), σ) - cap_vega) <= 1.0e-12
        @test abs(D(s -> pv(hw(s), Option.Floor(K, 4, 3.0)), σ) - floor_vega) <= 1.0e-12
    end
    # 7.0.0 dropped each bond option's vega below a bond-price volatility of 1e-15. At the money, a cap's
    # and a swaption's vegas are continuous through the switch of their last bond option, and a
    # swaption keeps most of its vega below every switch.
    for (c, T, S) in ((Option.Cap(fwd_rate, 4, 3.0), 2.75, 3.0), (Option.Swaption(1.0, 3.0, swap_rate, 4), 1.0, 3.0))
        f(s) = pv(hw(s), c)
        σ = 1.0e-15 / vP(T, S)
        @test D(f, σ * (1 - 1.0e-9)) ≈ D(f, σ * (1 + 1.0e-9)) rtol = 1.0e-6
    end
    swaption(s) = pv(hw(s), Option.Swaption(1.0, 3.0, swap_rate, 4))
    @test D(swaption, 5.0e-16) > D(swaption, 1.0e-10) / 2
    # parity: under Hull-White the curve is fixed, so a cap less a floor at the same strike, and a payer
    # less a receiver swaption, are worth the same at every σ, including 0
    for σ in (0.0, 1.0e-300, 0.01), K in (0.02, fwd_rate, 0.04)
        @test pv(hw(σ), Option.Cap(K, 4, 3.0)) - pv(hw(σ), Option.Floor(K, 4, 3.0)) ≈
            pv(hw(0.02), Option.Cap(K, 4, 3.0)) - pv(hw(0.02), Option.Floor(K, 4, 3.0)) atol = 1.0e-15
    end
    for σ in (0.0, 1.0e-300, 0.01), K in (0.02, swap_rate, 0.04)
        sw(p, s) = pv(hw(s), Option.Swaption(1.0, 3.0, K, 4; payer = p))
        @test sw(true, σ) - sw(false, σ) ≈ sw(true, 0.02) - sw(false, 0.02) atol = 1.0e-15
    end
end

@testset "Gaussian simulation steps are linear in σ (#291)" begin
    D(f, x) = ForwardDiff.derivative(f, x)
    # the standard deviation of an exact Ornstein-Uhlenbeck step, σ·√((1 - e^{-2a·dt})/(2a)), against
    # 256-bit arithmetic: √(σ²·…) had a NaN derivative at σ = 0, and σ² underflowed below σ = 1e-154
    setprecision(BigFloat, 256) do
        for a in (-0.5, 0.0, 1.0e-8, 0.1, 2.0), σ in (0.0, 1.0e-300, 1.0e-200, 1.0e-12, 0.01, 0.2), dt in (1 / 252, 1 / 12, 1.0)
            A, Δ = big(a), big(dt)
            w = iszero(A) ? sqrt(Δ) : sqrt((1 - exp(-2A * Δ)) / (2A))
            @test FinanceModels.__ou_step_params(a, σ, dt).sd ≈ big(σ) * w rtol = 4eps()
            @test D(s -> FinanceModels.__ou_step_params(a, s, dt).sd, σ) ≈ w rtol = 4eps()
        end
    end

    # Simulated discount factors against an independent replay of the exact transitions in 256-bit
    # arithmetic, with the same shocks. Given the shocks each rate is r_j = μ_j + σ·ξ_j (Hull-White's μ
    # also has σ²/2·B(t)²), so the pathwise derivative is known exactly, at σ = 0 too.
    a, b, r0, dt, n = 0.1, 0.04, 0.03, 1 / 12, 24
    # scalar draws, as `simulate` makes them (a vector `randn` draws a different stream)
    rng = Random.Xoshiro(11)
    Z = [randn(rng) for _ in 1:n]
    vas(s) = discount(only(simulate(ShortRate.Vasicek(a, b, s, Continuous(r0)); n_scenarios = 1, timestep = dt, horizon = n * dt, rng = Random.Xoshiro(11))), n * dt)
    hw(s) = discount(only(simulate(ShortRate.HullWhite(a, s, Yield.Constant(Continuous(r0))); n_scenarios = 1, timestep = dt, horizon = n * dt, rng = Random.Xoshiro(11))), n * dt)
    setprecision(BigFloat, 256) do
        A, Δ = big(a), big(dt)
        ϕ, w = exp(-A * Δ), sqrt((1 - exp(-2A * Δ)) / (2A))
        ξ = [big(0.0); accumulate((x, z) -> x * ϕ + w * z, big.(Z); init = big(0.0))]
        trap(x) = sum((x[j] + x[j + 1]) / 2 for j in 1:n) * Δ
        μ = [big(b) + (big(r0) - big(b)) * ϕ^j for j in 0:n]
        B² = [((1 - exp(-A * big(j * dt))) / A)^2 for j in 0:n]
        for σ in (0.0, 1.0e-300, 0.01)
            Σ = big(σ)
            I = trap(μ) + Σ * trap(ξ)
            @test vas(σ) ≈ exp(-I) rtol = 1.0e-14
            @test D(vas, σ) ≈ -exp(-I) * trap(ξ) rtol = 1.0e-13
            Ih = trap(r0 .+ Σ^2 / 2 .* B²) + Σ * trap(ξ)
            @test hw(σ) ≈ exp(-Ih) rtol = 1.0e-14
            @test D(hw, σ) ≈ -exp(-Ih) * (trap(ξ) + Σ * trap(B²)) rtol = 1.0e-13
        end
    end
    for f in (vas, hw)
        @test D(s -> f(-s), 0.0) == -D(f, 0.0)
        @test D(x -> D(y -> f((x - y)^2), 0.0), 0.0) ≈ -2D(f, 0.0) rtol = 1.0e-14
    end
    # the draws are unchanged: one standard normal per step
    rng, ref = Random.Xoshiro(11), Random.Xoshiro(11)
    simulate(ShortRate.Vasicek(a, b, 0.0, Continuous(r0)); n_scenarios = 3, timestep = dt, horizon = n * dt, rng)
    foreach(_ -> randn(ref), 1:(3n))
    @test rng == ref
end
