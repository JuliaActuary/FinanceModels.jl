# `Rational` times agree with the same times as floats. `5//3` is below `Float64(5//3)` and `1//3` is
# above `Float64(1//3)`, and Base compares them exactly, so a curve that compared them with its knots
# directly placed one of them on the wrong side of a knot at that time.
using ForwardDiff
using Random: Xoshiro

@testset "Rational times" begin
    fwd(c, t) = rate(Yield.instantaneous_forward(c, t))
    splines = (
        Spline.Linear(), Spline.Quadratic(), Spline.Cubic(), Spline.PCHIP(), Spline.Akima(),
        Spline.BSpline(3), Spline.MonotoneConvex(), Spline.ConstantForward(),
    )
    rates = [0.02, 0.05, 0.03, 0.04]

    @testset "$s with a knot at $q" for s in splines, q in (5 // 3, 1 // 3)
        T = Float64(q)
        tenors = [T / 2, T, 2T + 1, 3T + 2]
        interior = ZeroRateCurve(rates, tenors, s)
        last_knot = ZeroRateCurve(rates[1:3], [T / 3, T / 2, T], s; extrapolation = :flat_zero)
        for c in (interior, last_knot), t in (q, q / 2, 2q, 5q, 0 // 1)
            @test discount(c, t) === discount(c, Float64(t))
            @test zero(c, t) === zero(c, Float64(t))
            @test fwd(c, t) === fwd(c, Float64(t))
            @test discount(c, t, t + 1) ≈ discount(c, Float64(t), Float64(t) + 1) rtol = 4eps()
        end
        # the forward is right-continuous: the held zero rate from the last knot on
        @test fwd(last_knot, q) ≈ rates[3]
        @test ForwardDiff.derivative(t -> discount(interior, t), q) ===
            ForwardDiff.derivative(t -> discount(interior, t), T)
    end

    @testset "the forward at a knot is the right-hand piece's" begin
        T = 5 / 3
        linear = ZeroRateCurve([0.02, 0.05, 0.03], [1.0, T, 5.0], Spline.Linear())
        @test fwd(linear, 5 // 3) ≈ 0.05 + T * (0.03 - 0.05) / (5 - T)
        constant = ZeroRateCurve([0.02, 0.05, 0.03], [1.0, T, 5.0], Spline.ConstantForward())
        @test fwd(constant, 5 // 3) ≈ (0.03 * 5 - 0.05 * T) / (5 - T)
        exponential = Yield.ExponentialForward(
            linear; start = T, initial_forward = Continuous(0.07), ufr = Continuous(0.03), α = 0.1
        )
        @test fwd(exponential, 5 // 3) ≈ 0.07
    end

    # 5//3 is below Float64(5//3), so a rule given the float steps at 5//3
    @testset "a shift rule under a wrapper sees the exact time" begin
        base = ZeroRateCurve([0.02, 0.05, 0.03, 0.04], [1.0, 2.0, 5.0, 10.0], Spline.Linear())
        shifted = base + (z, t) -> z + Continuous(t <= 5 // 3 ? 0.0 : 0.01)
        q = 5 // 3
        for c in (
                Yield.ExponentialForward(shifted; start = 5.0, initial_forward = Continuous(0.04), ufr = Continuous(0.03), α = 0.1),
                shifted + Yield.Constant(Continuous(0.0)),
                ShortRate.HullWhite(0.1, 0.01, shifted),
            )
            @test rate(zero(c, q)) ≈ rate(zero(base, q))
            @test discount(c, q) ≈ discount(base, q)
            @test discount(c, 1 // 2, q) ≈ discount(base, 1 // 2, q)
            @test discount(c, q, 7 // 1) ≈ discount(c, 7 // 1) / discount(base, q)
            @test rate(zero(c, 7 // 4)) ≈ rate(zero(base, 7 // 4)) + 0.01
        end
    end

    @testset "the result type is the one arithmetic promotes to" begin
        c = ZeroRateCurve(Float32[0.02, 0.03], Float32[1, 5], Spline.Linear())
        @test discount(c, 7 // 3) isa Float32
        @test discount(c, big(7) // 3) isa BigFloat
        @test_throws DomainError(-1 // 2, "discount is only defined for t ≥ 0") discount(c, -1 // 2)
        @test discount(c, 1 // 0) == 0
    end

    @testset "Smith-Wilson, with float and Rational maturities" begin
        maturities = [1 // 3, 1 // 1, 5 // 3, 5 // 1, 10 // 1]
        quotes = ZCBYield.([0.02, 0.03, 0.035, 0.04, 0.045], maturities)
        fitted = fit(Yield.SmithWilson(ufr = 0.03, α = 0.1), quotes)
        rational = Yield.SmithWilson(maturities, collect(fitted.qb); ufr = 0.03, α = 0.1)
        float = Yield.SmithWilson(Float64.(maturities), collect(fitted.qb); ufr = 0.03, α = 0.1)
        for t in (1 // 7, maturities..., 40 // 3), c in (rational, float)
            @test discount(c, t) ≈ discount(float, Float64(t)) rtol = 4eps()
            @test discount(c, Float64(t)) ≈ discount(float, Float64(t)) rtol = 4eps()
        end
    end

    @testset "a simulated path answers at its own last time" begin
        model = ShortRate.Vasicek(0.1, 0.04, 0.01, Continuous(0.03))
        # 1//3 is after Float64(1//3), the path's last time
        path = only(simulate(model; n_scenarios = 1, timestep = 1 / 12, horizon = 1 / 3, rng = Xoshiro(1)))
        for t in (1 // 12, 1 // 6, 1 // 4, 1 // 3)
            @test discount(path, t) === discount(path, Float64(t))
            @test fwd(path, t) === fwd(path, Float64(t))
            @test short_rate(path, t) === short_rate(path, Float64(t))
        end
    end
end
