using Accessors
using ForwardDiff
using IntervalSets

# A model whose sum of squares has two valleys in its one variable: its rate
# x⁴ - x² + x/10 + 0.3 has a minimum of about -0.021 near x = -0.73 and one of about 0.118 near
# x = 0.68.
struct TwoWells{T} <: FinanceModels.Yield.AbstractYieldModel
    x::T
end
FinanceCore.discount(m::TwoWells, t) = exp(-t * (m.x^4 - m.x^2 + m.x / 10 + 0.3))
FinanceModels.default_variables(::TwoWells) = (@optic(_.x) => -2.0 .. 2.0,)

# A model whose sum of squares has a maximum at x = 0, where no price depends on x to first order,
# between minima at the x that give the quoted rate.
struct Hill{T} <: FinanceModels.Yield.AbstractYieldModel
    x::T
end
FinanceCore.discount(m::Hill, t) = exp(-t * (0.05 + m.x^2))
FinanceModels.default_variables(::Hill) = (@optic(_.x) => -2.0 .. 2.0,)

# A curve that adds its one variable to a Nelson–Siegel curve it fits, each time it prices, to
# quotes that hold no dual number: a solve that runs inside another solve's pricing.
struct OverFitted{T} <: FinanceModels.Yield.AbstractYieldModel
    spread::T
end
const OVER_FITTED_QUOTES = [Quote(exp(-t * (0.03 + 0.001 * t)), Cashflow(1.0, t)) for t in (1.0, 2.0, 5.0, 10.0, 20.0)]
function FinanceCore.discount(m::OverFitted, t)
    base = fit(Yield.NelsonSiegel(), OVER_FITTED_QUOTES)
    return discount(base, t) * exp(-t * m.spread)
end
FinanceModels.default_variables(::OverFitted) = (@optic(_.spread) => -1.0 .. 1.0,)

@testset "parametric fits from several starts" begin
    times = [1 / 12, 0.25, 0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 30.0]
    zeros_of(m, noise = zeros(length(times))) = [Quote(discount(m, t) * exp(-e * t), Cashflow(1.0, t)) for (t, e) in zip(times, noise)]
    bonds_of(m) = [(b = Bond.Fixed(0.02 + 0.002 * k, Periodic(2), t); Quote(pv(m, b), b)) for (k, t) in enumerate([0.5, 1.0, 2.0, 3.0, 5.0, 7.0, 10.0, 15.0, 20.0, 25.0, 30.0])]
    sse(m, qs) = sum(abs2, pv(m, q.instrument) - q.price for q in qs)
    rms_bp(m, qs) = 1.0e4 * sqrt(sse(m, qs) / length(qs))   # of a unit notional
    nss0, ns0 = Yield.NelsonSiegelSvensson(), Yield.NelsonSiegel()
    svensson_curves = [
        Yield.NelsonSiegelSvensson(1.2, 9.0, 0.035, -0.02, 0.01, 0.015),
        Yield.NelsonSiegelSvensson(2.9, 17.5, 0.024, -0.011, -0.015, 0.022),
        Yield.NelsonSiegelSvensson(0.7, 7.2, 0.046, -0.028, 0.012, -0.019),
        Yield.NelsonSiegelSvensson(3.3, 11.0, 0.031, 0.004, -0.008, 0.027),
        Yield.NelsonSiegelSvensson(1.8, 14.6, 0.042, -0.006, 0.018, -0.025),
        Yield.NelsonSiegelSvensson(0.9, 19.0, 0.027, -0.022, -0.004, 0.009),
    ]
    siegel_curves = [
        Yield.NelsonSiegel(0.8, 0.035, -0.02, 0.01),
        Yield.NelsonSiegel(2.5, 0.024, -0.011, -0.015),
        Yield.NelsonSiegel(5.5, 0.046, -0.028, 0.012),
        Yield.NelsonSiegel(1.4, 0.031, 0.004, 0.018),
    ]

    @testset "default_starts" begin
        @test FinanceModels.default_starts(Yield.Constant(0.03)) == (Yield.Constant(0.03),)
        @test FinanceModels.default_starts(TwoWells(0.6)) == (TwoWells(0.6),)

        m = Yield.NelsonSiegelSvensson(2.0, 9.0, 0.03, -0.01, 0.02, 0.01)
        starts = FinanceModels.default_starts(m)
        @test first(starts) === m
        @test length(starts) == 22 && allunique(starts)
        @test all(s -> s.τ₁ < s.τ₂, starts[2:end])
        @test all(s -> (s.β₀, s.β₁, s.β₂, s.β₃) == (0.0, 0.0, 0.0, 0.0), starts[2:end])
        # the model itself is not repeated
        on_grid = Yield.NelsonSiegelSvensson(0.3, 0.7, 0.0, 0.0, 0.0, 0.0)
        @test length(FinanceModels.default_starts(on_grid)) == 21

        all_variables = FinanceModels.default_variables(m)
        # a decay time that is not a variable stays the model's, and the other is swept alone
        without_τ₂ = filter(v -> first(v) != @optic(_.τ₂), all_variables)
        starts = FinanceModels.default_starts(m, without_τ₂)
        @test length(starts) == 8 && all(s -> s.τ₂ == 9.0, starts)
        # a coefficient that is not a variable stays the model's too
        without_β₃ = filter(v -> first(v) != @optic(_.β₃), all_variables)
        @test all(s -> s.β₃ == 0.01 && s.β₀ == 0.0, FinanceModels.default_starts(m, without_β₃)[2:end])
        # a decay time outside its interval is left out: five of the seven remain, ten pairs
        narrow = map(v -> first(v) in (@optic(_.τ₁), @optic(_.τ₂)) ? first(v) => 0.0 .. 10.0 : v, all_variables)
        starts = FinanceModels.default_starts(m, narrow)
        @test length(starts) == 11 && all(s -> s.τ₂ < 10, starts)
        # a coefficient whose interval does not hold zero keeps the model's value
        positive = map(v -> first(v) == @optic(_.β₀) ? first(v) => 0.01 .. 0.1 : v, all_variables)
        @test all(s -> s.β₀ == 0.03, FinanceModels.default_starts(m, positive))
        # with neither decay time a variable there is nothing to spread
        coefficients = filter(v -> !(first(v) in (@optic(_.τ₁), @optic(_.τ₂))), all_variables)
        @test FinanceModels.default_starts(m, coefficients) == [m]

        ns = Yield.NelsonSiegel(3.0, 0.04, -0.02, 0.01)
        starts = FinanceModels.default_starts(ns)
        @test first(starts) === ns && [s.τ₁ for s in starts] == [3.0, 0.5, 2.0, 8.0]
        @test all(s -> (s.β₀, s.β₁, s.β₂) == (0.0, 0.0, 0.0), starts[2:end])
        @test FinanceModels.default_starts(ns, filter(v -> first(v) != @optic(_.τ₁), FinanceModels.default_variables(ns))) == [ns]
    end

    @testset "a Svensson fit recovers a Svensson curve from the default model" begin
        for truth in svensson_curves
            qs = zeros_of(truth)
            fitted = fit(nss0, qs)
            @test rms_bp(fitted, qs) < 1.0e-6
            @test fitted.τ₁ ≈ truth.τ₁ rtol = 1.0e-6
            @test fitted.τ₂ ≈ truth.τ₂ rtol = 1.0e-6
            @test fitted.β₀ ≈ truth.β₀ atol = 1.0e-9
        end
        for truth in svensson_curves[1:2]
            qs = bonds_of(truth)
            @test rms_bp(fit(nss0, qs), qs) < 1.0e-6
        end
        # Not every fit is the best of all: these bonds, the shortest of six months, leave a second
        # minimum with a short first hump, 0.64 bp of price from the curve they were priced on, and
        # every start ends there or higher.
        qs = bonds_of(svensson_curves[3])
        local_fit = fit(nss0, qs)
        @test local_fit == fit(nss0, qs, Fit.LeastSquares())
        @test 0.5 < rms_bp(local_fit, qs) < 0.7
    end

    @testset "a Nelson–Siegel fit recovers a Nelson–Siegel curve from the default model" begin
        for truth in siegel_curves
            qs = zeros_of(truth)
            fitted = fit(ns0, qs)
            @test rms_bp(fitted, qs) < 1.0e-6
            @test fitted.τ₁ ≈ truth.τ₁ rtol = 1.0e-6
            qs = bonds_of(truth)
            @test rms_bp(fit(ns0, qs), qs) < 1.0e-6
        end
    end

    @testset "one start, and the loss fit, remain available" begin
        truth = svensson_curves[1]
        qs = zeros_of(truth)
        # A single search from the default model ends in another valley: the reason for the starts.
        single = fit(nss0, qs; starts = (nss0,))
        @test rms_bp(single, qs) > 1
        @test single == fit(nss0, qs, Fit.LeastSquares(certify = false); starts = (nss0,))
        # A search from a model in the right valley stays in it.
        near = Yield.NelsonSiegelSvensson(1.0, 8.0, 0.03, -0.02, 0.0, 0.0)
        @test fit(near, qs; starts = (near,)).τ₂ ≈ truth.τ₂ rtol = 1.0e-6
        # `optimizer` and `solve_kwargs` select the loss fit, as before this default.
        lbfgs = FinanceModels.OptimizationOptimJL.LBFGS()
        @test fit(nss0, qs; optimizer = lbfgs) == fit(nss0, qs, Fit.Loss(x -> x^2); optimizer = lbfgs)
        @test fit(ns0, qs; solve_kwargs = (; maxiters = 500)) == fit(ns0, qs, Fit.Loss(x -> x^2); solve_kwargs = (; maxiters = 500))
        @test_throws "Give one or the other" fit(nss0, qs; optimizer = lbfgs, starts = (nss0,))
        @test_throws "holds no model" fit(nss0, qs; starts = ())
    end

    @testset "starts for any model with variables" begin
        # the quoted rate is below both valleys' floors, so each valley holds a minimum
        qs = [Quote(exp(0.05 * t), Cashflow(1.0, t)) for t in (1.0, 2.0, 5.0)]
        right, left = TwoWells(0.6), TwoWells(-0.6)
        for method in (Fit.LeastSquares(), Fit.LeastSquares(certify = false))
            from_right = fit(right, qs, method)
            from_left = fit(left, qs, method)
            @test from_right.x ≈ 0.68 atol = 0.02
            @test from_left.x ≈ -0.73 atol = 0.02
            @test sse(from_left, qs) < sse(from_right, qs)
            # the lowest of the starts, whichever comes first
            @test fit(right, qs, method; starts = (right, left)) == from_left
            @test fit(right, qs, method; starts = (left, right)) == from_left
        end
        # Fields that are not variables are the fitted model's own, whatever a start holds.
        truth = svensson_curves[1]
        coefficients = filter(v -> !(first(v) in (@optic(_.τ₁), @optic(_.τ₂))), FinanceModels.default_variables(truth))
        model = Yield.NelsonSiegelSvensson(truth.τ₁, truth.τ₂, 0.0, 0.0, 0.0, 0.0)
        elsewhere = Yield.NelsonSiegelSvensson(4.0, 5.0, 0.01, 0.0, 0.0, 0.0)
        fitted = fit(model, zeros_of(truth); variables = coefficients, starts = (elsewhere,))
        @test (fitted.τ₁, fitted.τ₂) == (truth.τ₁, truth.τ₂)
        @test fitted.β₃ ≈ truth.β₃ atol = 1.0e-9
    end

    @testset "certify = false: the certified minimum where there is one" begin
        for (model, truth) in ((nss0, svensson_curves[1]), (ns0, siegel_curves[1]), (ns0, svensson_curves[2]))
            qs = zeros_of(truth)
            @test fit(model, qs) == fit(model, qs, Fit.LeastSquares())
            # and so it has derivatives: against central differences of the refit
            bumped(x) = [Quote(q.price + (k == 5) * x, q.instrument) for (k, q) in enumerate(qs)]
            value(x) = discount(fit(model, bumped(x)), 4.0)
            @test ForwardDiff.derivative(value, 0.0) ≈ (value(1.0e-6) - value(-1.0e-6)) / 2.0e-6 rtol = 1.0e-5
            @test ForwardDiff.value(discount(fit(model, bumped(ForwardDiff.Dual{:starts}(0.0, 1.0))), 4.0)) == value(0.0)
        end
    end

    @testset "certify = false: a fit the certificate declines" begin
        loose = Fit.LeastSquares(certify = false)
        truth = siegel_curves[1]
        qs = zeros_of(truth)
        # The quotes want a long rate above the end of its interval. The certificate has no minimum
        # to accept; the fit is returned with the variable on that end and the others fitted to it.
        capped = map(v -> first(v) == @optic(_.β₀) ? first(v) => -10.0 .. 0.03 : v, FinanceModels.default_variables(ns0))
        @test_throws FitConvergenceError fit(ns0, qs, Fit.LeastSquares(); variables = capped)
        bounded = fit(ns0, qs; variables = capped)
        @test bounded == fit(ns0, qs, loose; variables = capped)
        @test bounded.β₀ ≈ 0.03 atol = 1.0e-14
        @test rms_bp(bounded, qs) ≈ 24.862 atol = 0.001
        # the same fit from any one start, and none of the other variables has a slope left
        for τ in (0.5, 8.0, 20.0)
            start = Yield.NelsonSiegel(τ, 0.02, 0.0, 0.0)
            again = fit(start, qs; variables = capped, starts = (start,))
            @test again.β₀ == bounded.β₀
            @test again.τ₁ ≈ bounded.τ₁ rtol = 1.0e-8
        end
        for nudge in (@optic(_.τ₁), @optic(_.β₁), @optic(_.β₂)), h in (-1.0e-4, 1.0e-4)
            @test sse(Accessors.modify(x -> x * (1 + h), bounded, nudge), qs) > sse(bounded, qs)
        end
        @test sse(Accessors.set(bounded, @optic(_.β₀), bounded.β₀ - 1.0e-6), qs) > sse(bounded, qs)
        # no derivatives without the certificate: the plain call returns, the differentiated one throws
        @test_throws "has no derivatives" ForwardDiff.derivative(
            x -> discount(fit(ns0, [Quote(q.price + x, q.instrument) for q in qs]; variables = capped), 3.0), 0.0
        )

        # Quotes from a flat curve leave the decay times with nothing to do: no curvature in them,
        # which is not curvature downward. The same for a second hump that the quotes do not have.
        flat = [Quote(exp(-0.03 * t), Cashflow(1.0, t)) for t in times]
        for model in (ns0, nss0)
            flat_fit = fit(model, flat)
            @test rms_bp(flat_fit, flat) < 1.0e-6
            @test flat_fit.β₀ ≈ 0.03 atol = 1.0e-9
        end
        @test rms_bp(fit(nss0, qs), qs) < 1.0e-6   # a Nelson–Siegel curve, fitted by Svensson's
        # Fewer quotes than variables: a curve that reprices them.
        for few in (flat[[4]], flat[[4, 9]]), model in (ns0, nss0)
            @test rms_bp(fit(model, few), few) < 1.0e-6
        end
        # A start that is the flat curve itself: its decay time moves no price at all. The strict
        # fit asks for the variable to be removed; this one returns the start.
        flat_start = Yield.NelsonSiegel(1.0, 0.03, 0.0, 0.0)
        @test fit(flat_start, flat; starts = (flat_start,)) == flat_start
        @test_throws "does not move any quote's price" fit(flat_start, flat, Fit.LeastSquares(); starts = (flat_start,))
        @test_throws ArgumentError fit(flat_start, flat, Fit.LeastSquares(); starts = (flat_start,))

        # A search that starts on a maximum does not move: its step is zero. That is not a fit.
        hill = [Quote(exp(-0.09 * t), Cashflow(1.0, t)) for t in (1.0, 2.0, 5.0)]
        @test_throws "not positive definite" fit(Hill(0.0), hill, Fit.LeastSquares())
        @test_throws "maximum or a saddle" fit(Hill(0.0), hill, loose)
        @test fit(Hill(0.0), hill, loose; starts = (Hill(0.0), Hill(0.1))).x ≈ 0.2 rtol = 1.0e-9

        # A search that used up its iterations is not a fit either.
        qs = zeros_of(svensson_curves[1])
        @test_throws "did not converge within 10 iterations" fit(nss0, qs, Fit.LeastSquares(certify = false, maxiters = 1))
        @test_throws "did not converge within 10 iterations" fit(nss0, qs, Fit.LeastSquares(maxiters = 1))
    end

    @testset "variables that are fields: known to the compiler" begin
        Uniform = FinanceModels.AccessibleModels.Distributions.Uniform
        as_distributions(variables) = map(v -> first(v) => Uniform(minimum(last(v)), maximum(last(v))), variables)
        capped = map(v -> first(v) == @optic(_.β₀) ? first(v) => -10.0 .. 0.03 : v, FinanceModels.default_variables(ns0))
        # A distribution in place of an interval takes the description of the variables that
        # AccessibleModels builds. The fit is the same to the last bit, certified or not.
        cases = (
            (nss0, zeros_of(svensson_curves[1]), FinanceModels.default_variables(nss0)),
            (nss0, bonds_of(svensson_curves[3]), FinanceModels.default_variables(nss0)),
            (ns0, zeros_of(siegel_curves[2]), FinanceModels.default_variables(ns0)),
            (ns0, zeros_of(siegel_curves[1]), capped),
            (Yield.Constant(0.03), zeros_of(siegel_curves[1]), FinanceModels.default_variables(Yield.Constant(0.03))),
        )
        for (model, qs, variables) in cases
            @test FinanceModels.__has_field_variables(variables)
            @test !FinanceModels.__has_field_variables(as_distributions(variables))
            loose = Fit.LeastSquares(certify = false)
            starts = FinanceModels.default_starts(model, variables)
            @test fit(model, qs, loose; variables) == fit(model, qs, loose; variables = as_distributions(variables), starts)
        end
        # The default fits to zero-coupon quotes are inferred, which a fit through AccessibleModels'
        # description or with a leased owner number is not.
        qs = zeros_of(svensson_curves[1])
        @test (@inferred fit(nss0, qs)) isa Yield.NelsonSiegelSvensson{Float64}
        @test (@inferred fit(ns0, qs)) isa Yield.NelsonSiegel{Float64}
        @test (@inferred FinanceModels.default_starts(nss0)) isa Vector{Yield.NelsonSiegelSvensson{Float64}}

        # Those fits take owner number 0 without a lease. Inside the pricing of another solve, and
        # of that solve's derivatives, their dual numbers stay apart from its own.
        base = fit(ns0, OVER_FITTED_QUOTES)
        spread_quotes = [Quote(discount(base, t) * exp(-0.01 * t), Cashflow(1.0, t)) for t in (1.0, 3.0, 7.0)]
        @test fit(OverFitted(0.0), spread_quotes, Fit.LeastSquares()).spread ≈ 0.01 atol = 1.0e-10
        bumped(x) = [Quote(q.price * exp(-x * q.instrument.time), q.instrument) for q in spread_quotes]
        @test ForwardDiff.derivative(x -> fit(OverFitted(0.0), bumped(x), Fit.LeastSquares()).spread, 0.0) ≈ 1.0 rtol = 1.0e-8
    end
end
