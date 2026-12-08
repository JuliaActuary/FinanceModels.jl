# ── Differentiable knot-curve fits ─────────────────────────────────────────────────────
#
# A spline `fit` whose quotes carry ForwardDiff dual numbers (for example
# `fit(Spline.Linear(), OISYield.(dual_rates, tenors), Fit.Bootstrap())` inside a gradient)
# returns a curve whose knot rates carry the exact first-order derivatives of the
# calibration. With one knot per quote, the fitted knot rates `z` solve the square system
#
#     Rᵢ(z, p) = present_value(curve(z), qᵢ.instrument) - qᵢ.price = 0,
#
# so by the implicit function theorem `dz = -(∂R/∂z)⁻¹ (∂R/∂p) dp`. The fit itself runs on
# primal copies of the quotes, `∂R/∂z` is a ForwardDiff Jacobian taken on primal values, and
# the caller's partials enter only through one evaluation of `R` at the fitted rates with
# plain arithmetic. FinanceModels' own derivatives therefore never meet the caller's tag.

function __no_dual_time(t)
    __ad_depth(t) == 0 || throw(
        ArgumentError(
            "fit cannot differentiate with respect to quote maturities or cashflow times (got $t); " *
                "only quote prices, rates, and cashflow amounts may carry dual numbers."
        )
    )
    return nothing
end

# A copy of a contract with `f` applied to the numbers a fit differentiates: prices, rates, and
# amounts. `f` is `__primal` (dual numbers replaced by their values) for the copy a solve runs on,
# or a least-squares fit's `__Retag`. A contract that `f` leaves unchanged is returned itself
# (`===`), so primal calibrations take exactly their former path. Unknown contract types are
# returned unchanged; a dual number hidden in one reaches the primal solve, which throws
# (`__foreign_dual`).
__map_contract(f::F, x) where {F} = x
function __map_contract(f::F, c::FinanceCore.Cashflow) where {F}
    __no_dual_time(c.time)
    a = f(c.amount)
    return a === c.amount ? c : FinanceCore.Cashflow(a, c.time)
end
function __map_contract(f::F, c::FinanceCore.Composite) where {F}
    a, b = __map_contract(f, c.a), __map_contract(f, c.b)
    return (a === c.a && b === c.b) ? c : FinanceCore.Composite(a, b)
end
function __map_contract(f::F, b::Bond.Fixed) where {F}
    __no_dual_time(b.maturity)
    r = f(b.coupon_rate)
    return r === b.coupon_rate ? b : Bond.Fixed(r, b.frequency, b.maturity)
end
function __map_contract(f::F, b::Bond.Floating) where {F}
    __no_dual_time(b.maturity)
    r = f(b.coupon_rate)
    return r === b.coupon_rate ? b : Bond.Floating(r, b.frequency, b.maturity, b.key)
end
function __map_contract(f::F, c::FX.Forward) where {F}
    __no_dual_time(c.time)
    k = f(c.strike)
    return k === c.strike ? c : FX.Forward(c.pair, k, c.time)
end
function __map_contract(f::F, c::FX.BasisSwapLeg) where {F}
    cfs = __map_contract(f, c.cashflows)
    return cfs === c.cashflows ? c : FX.BasisSwapLeg(c.pair, cfs)
end
function __map_contract(f::F, v::Union{AbstractVector, Tuple}) where {F}
    p = map(x -> __map_contract(f, x), v)
    return all(((a, b),) -> a === b, zip(p, v)) ? v : p
end

function __map_quote(f::F, q::FinanceCore.Quote) where {F}
    p, i = f(q.price), __map_contract(f, q.instrument)
    return (p === q.price && i === q.instrument) ? q : FinanceCore.Quote(p, i)
end
__primal_quote(q) = __map_quote(__primal, q)

# The same for an extrapolation policy, whose only number is a `Yield.FlatForwardAt` forward.
__map_extrapolation(f::F, e) where {F} = e
function __map_extrapolation(f::F, e::Yield.FlatForwardAt) where {F}
    v = f(e.forward)
    return v === e.forward ? e : Yield.FlatForwardAt(Continuous(v))
end
__primal_extrapolation(e) = __map_extrapolation(__primal, e)

# The quotes of a knot-curve fit and their primal copies. Knots sit at the quote maturities,
# which therefore must be primal.
function __calibration_quotes(quotes)
    qs = collect(quotes)
    foreach(q -> __no_dual_time(FinanceCore.maturity(q)), qs)
    return qs, map(__primal_quote, qs)
end

# Spline fits differentiate these positions; a dual number elsewhere reaches the primal solve,
# which throws (`__foreign_dual`).
const __SPLINE_FIT_HINT = "Spline fits differentiate quote prices, the coupon rates of Bond.Fixed and " *
    "Bond.Floating, and the amounts of Cashflow and FX.BasisSwapLeg, also inside a Composite or a vector; " *
    "a dual number inside another contract type is not supported."

# The one dual type shared by `xs` (nothing when all are primal).
function __common_dual_type(xs)
    D = nothing
    for x in xs
        d = __ad_depth(x)
        d == 0 && continue
        d == 1 || throw(
            ArgumentError("fit supports first-order ForwardDiff derivatives only; nested dual numbers are not supported.")
        )
        T = typeof(x)
        if D === nothing
            D = T
        elseif D !== T
            throw(
                ArgumentError(
                    "the quotes carry dual numbers from different ForwardDiff calls ($D and $T); " *
                        "differentiate all calibration inputs in one call."
                )
            )
        end
    end
    return D
end

# A fit is differentiated only when it reprices its quotes: the conditions `R = 0` then hold
# at the fitted rates. Bootstrap and exact loss fits reprice to solver precision. The fit's error
# is estimated by one Newton correction of the knot rates (the largest absolute component), which
# does not depend on notionals.
const __IMPLICIT_FIT_RTOL = 1.0e-6

"""
    __implicit_knot_curve(curve, quotes, primal_quotes, extrapolation)

Given the knot curve `curve` fitted to `primal_quotes` (one knot per quote) under the primal
copy of `extrapolation`, return it with knot rates carrying the first-order derivatives of the
calibration with respect to the dual numbers in `quotes` and in `extrapolation`. Returns `curve`
itself when there are none.
"""
function __implicit_knot_curve(curve, quotes, primal_quotes, extrapolation)
    # The primal copies are the inputs themselves (`===`) when those carry no dual numbers.
    (extrapolation === curve.extrapolation && all(splat(===), zip(quotes, primal_quotes))) && return curve
    residuals(c, qs) = [present_value(c, q.instrument) - q.price for q in qs]
    # `reconstruct(curve; rates, extrapolation)`, built through the fitted curve's own
    # interpolation so that the curve's type is inferable.
    interpolation = Yield.__interpolation(curve)
    rebuild(rates, extrapolation) = Yield.__build_public(
        curve.spline, Yield.KnotGrid(rates, Yield.knot_tenors(curve), curve.spline; who = "ZeroRateCurve"), interpolation; extrapolation
    )
    # R at the fitted rates, carrying the caller's partials: quotes and the extrapolation
    # policy are the only places they can enter.
    dual_curve = extrapolation === curve.extrapolation ? curve : rebuild(Yield.knot_rates(curve), extrapolation)
    Rd = residuals(dual_curve, quotes)
    # (iterated, not splatted into one tuple: the length of a tuple built from a vector is known
    # only at run time, and WasmCodegen.jl does not compile a vector splatted beside a tuple)
    D = __common_dual_type(Iterators.flatten((Rd, __extrapolation_dual(extrapolation))))
    D === nothing && return curve

    # One knot per quote: a spline fit's knots are the quote maturities (duplicates rejected). A
    # refitted knot curve with another number of knots makes the solve below non-square, which
    # `\` rejects (`DimensionMismatch`): the quotes then do not determine the knot rates' derivatives.
    z0 = FinanceCore.rate.(Yield.knot_rates(curve))
    tenors = collect(Yield.knot_tenors(curve))
    # A kink of the interpolant at the fitted knots (flat quotes make adjacent forwards equal,
    # for example) leaves the refit without a derivative. Checked before the Jacobian, which is
    # built from unchecked trial curves: at a kink it would hold one side's derivative (or
    # MonotoneConvex's centered one), not the refit's.
    Yield.__near_kink(curve, z0) && throw(__fit_kink_error(curve))

    A = ForwardDiff.jacobian(z -> residuals(__trial_curve(curve.spline, interpolation, z, tenors, curve.extrapolation), primal_quotes), z0)
    # Equilibrate each residual by its sensitivity to the knot rates, so that the conditioning
    # check does not depend on the instruments' notionals.
    w = [maximum(abs, view(A, i, :)) for i in axes(A, 1)]
    singular(κ) = ArgumentError(
        "fit cannot differentiate this calibration: the quote prices do not determine the knot rates " *
            "(the repricing Jacobian is singular or ill-conditioned, condition number $κ). " *
            "Check for quotes whose cashflows do not depend on their own maturity's knot."
    )
    (all(isfinite, A) && all(>(0), w)) || throw(singular(Inf))
    As = A ./ w
    F = lu(As; check = false)
    (issuccess(F) && cond(As) <= 1.0e10) || throw(singular(cond(As)))
    r0 = residuals(curve, primal_quotes)
    # One Newton correction of the fitted knots: a local estimate of the fit's error in knot rates.
    δ = F \ (r0 ./ w)
    worst = argmax(abs.(δ))
    abs(δ[worst]) <= __IMPLICIT_FIT_RTOL || throw(
        ArgumentError(
            "fit cannot differentiate a curve that does not reprice its quotes: a Newton correction " *
                "towards the exact fit moves its knot rate at $(tenors[worst]) by $(abs(δ[worst])) " *
                "(largest quote residual $(maximum(abs, r0))), more than 1e-6. Its derivatives assume " *
                "an exact fit; tighten the optimizer with `solve_kwargs` (for example " *
                "`solve_kwargs = (; g_tol = 1e-12)`), or use Fit.Bootstrap() with Spline.Linear()."
        )
    )
    # The fitted knots must resolve which side of each kink the exact fit lies on.
    Yield.__near_kink(curve, z0, δ) && throw(__fit_kink_error(curve))

    K = ForwardDiff.npartials(D)
    P = [ForwardDiff.partials(convert(D, Rd[i]), k) / w[i] for i in eachindex(Rd), k in 1:K]
    dZ = -(F \ P)
    W = promote_type(ForwardDiff.valtype(D), eltype(z0), eltype(dZ))
    Dz = ForwardDiff.Dual{ForwardDiff.tagtype(D), W, K}
    zd = [Dz(W(z0[i]), ForwardDiff.Partials{K, W}(ntuple(k -> W(dZ[i, k]), K))) for i in eachindex(z0)]
    return rebuild(zd, extrapolation)
end

__fit_kink_error(curve) = ArgumentError(
    "fit cannot differentiate this calibration: the fitted $(nameof(typeof(curve.spline))) curve lies on, or " *
        "within the fit's precision of, a point where the interpolation switches shape (for example, flat " *
        "quotes make adjacent forwards equal), so the refitted curve has no derivative with respect to the " *
        "quotes there. Use Spline.Linear() or Spline.Cubic(), or finite bumps."
)

__extrapolation_dual(e) = ()
__extrapolation_dual(e::Yield.FlatForwardAt) = (e.forward,)
