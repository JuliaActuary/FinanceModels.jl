# A curve view that evaluates without dual numbers, so internal derivatives never mix a caller's
# ForwardDiff tag with an internal one. Like `HullWhite`, it forwards every capability in
# `__FORWARDED_CAPABILITIES`.
struct __PrimalCurve{C} <: AbstractYieldModel
    curve::C
end
FinanceCore.discount(c::__PrimalCurve, t) = __primal(FinanceCore.discount(c.curve, t))
FinanceCore.discount(c::__PrimalCurve, from, to) = __primal(FinanceCore.discount(c.curve, from, to))
__log_discount(c::__PrimalCurve, t) = __primal(__log_discount(c.curve, t))
__log_interval(c::__PrimalCurve, from, to) = __primal(__log_interval(c.curve, from, to))
function __log_tail(c::__PrimalCurve)
    t = __log_tail(c.curve)
    return __LogTail(__primal(t.a2), __primal(t.a1), __primal(t.a0))
end
Base.zero(c::__PrimalCurve, t) = Continuous(__primal(__continuous(Base.zero(c.curve, t))))
force_of_interest(c::__PrimalCurve, t) = __primal(force_of_interest(c.curve, t))

# The slope of an implicit solve is `ForwardDiff.derivative(residual, x)` on this view. Its dual
# number reaches the curve inside a time when the solved variable moves a payment date (a quote
# family whose dates depend on the quote). That part belongs to the solve, so it is kept: dropping
# it with the caller's dual numbers left the date's effect out of the slope, and every derivative
# of the root was off by that factor. In time, L has the derivative f, the forward, so each
# capability takes its time derivative from `force_of_interest` at the time's value, itself
# evaluated without the caller's dual numbers. A time without the solve's dual number adds nothing.
const __SolveTime = ForwardDiff.Dual{<:ForwardDiff.Tag{<:__PrimalResidual}}
__time_value(t) = t
__time_value(t::__SolveTime) = ForwardDiff.value(t)
__time_step(c::__PrimalCurve, t) = false
__time_step(c::__PrimalCurve, t::__SolveTime) = force_of_interest(c, ForwardDiff.value(t)) * (t - ForwardDiff.value(t))

__log_discount(c::__PrimalCurve, t::__SolveTime) = __log_discount(c, __time_value(t)) + __time_step(c, t)
function FinanceCore.discount(c::__PrimalCurve, t::__SolveTime)
    D = FinanceCore.discount(c, __time_value(t))
    return D - D * __time_step(c, t)
end
function Base.zero(c::__PrimalCurve, t::__SolveTime)
    s = __time_value(t)
    # as for any curve without its own rule, L/t has no derivative in time at t = 0
    iszero(s) && __throw_zero_rate_derivative_at_origin(t)
    z = __continuous(Base.zero(c, s))
    return Continuous(z + (__time_step(c, t) - z * (t - s)) / s)
end
# The forward's own derivative in time is the curvature of L, which no capability gives.
force_of_interest(c::__PrimalCurve, t::__SolveTime) = throw(
    ArgumentError(
        "an implicit solve cannot differentiate a curve's instantaneous forward with respect to the time it is read at " *
            "(a time that depends on the solved quote)."
    )
)
for (From, To) in ((:__SolveTime, :Any), (:Any, :__SolveTime), (:__SolveTime, :__SolveTime))
    @eval __log_interval(c::__PrimalCurve, from::$From, to::$To) =
        __log_interval(c, __time_value(from), __time_value(to)) + __time_step(c, to) - __time_step(c, from)
    @eval function FinanceCore.discount(c::__PrimalCurve, from::$From, to::$To)
        D = FinanceCore.discount(c, __time_value(from), __time_value(to))
        return D - D * (__time_step(c, to) - __time_step(c, from))
    end
end

"""
    implied_quote(curve, family, maturity; guess = 0.0, bracket = (-0.5, 1.0))

Return the quote `x` for which `family(x, maturity)` reprices on `curve`, so that
`present_value(curve, q.instrument) == q.price` for `q = family(x, maturity)`.

`family` is a quote constructor taking `(quote, maturity)`, such as
[`CMTYield`](@ref FinanceModels.Bond.CMTYield), [`OISYield`](@ref FinanceModels.Bond.OISYield),
[`ZCBYield`](@ref FinanceModels.Bond.ZCBYield), [`ZCBPrice`](@ref FinanceModels.Bond.ZCBPrice),
or a closure like `(r, t) -> ParYield(r, t; frequency = 1)`. The result is a number in the
family's own convention: for example an annual-effective rate for `ZCBYield`,
a semiannual bond-equivalent yield for `CMTYield`, or a price for `ZCBPrice`. Wrap it
when that convention is known, for example `Periodic(implied_quote(curve, CMTYield, 10.0), 2)`.
See [Rate conventions](@ref rate-conventions).

The solve starts from `guess` and falls back to a bracketed search on `bracket`.
First-order ForwardDiff derivatives with respect to curve parameters are exact:
they come from the implicit function theorem at the solution, not from solver
iterations. Nested dual numbers, or a `family` that closes over dual numbers, throw
an `ArgumentError`.

`ZCBPrice`, `ZCBYield`, `CMTYield` and `OISYield`, and `ParYield` at a maturity of whole
coupon periods, have the quote in closed form, from the curve's discount factors; for them
`guess` and `bracket` are not used. Every other family, a closure included, is solved.

# Examples

```julia-repl
julia> curve = Yield.Constant(0.04);

julia> implied_quote(curve, ZCBYield, 5.0) ≈ 0.04
true

julia> implied_quote(curve, (r, t) -> ParYield(r, t; frequency = 1), 5.0) ≈ 0.04
true
```

See also [`par`](@ref).
"""
function implied_quote(curve, family::F, maturity; guess = 0.0, bracket = (-0.5, 1.0)) where {F}
    x = __closed_form_quote(curve, family, maturity)
    if x !== nothing
        # as for a solved quote
        __ad_depth(x) <= 1 || throw(ArgumentError("implied_quote supports first-order ForwardDiff derivatives only; nested dual numbers are not supported"))
        return x
    end
    primal = __PrimalCurve(curve)
    residual(c, x) = (q = family(x, maturity); FinanceCore.present_value(c, q.instrument) - q.price)
    # the size of the quote's price and value, whatever its notional
    magnitude(x) = (q = family(x, maturity); max(abs(FinanceCore.present_value(primal, q.instrument)), abs(q.price)))
    # Solve relative to the quote's size at the guess, so the solvers' absolute tolerances do
    # not depend on units such as a notional. A zero size means the price and the value both
    # vanish at the guess, which is then an exact root.
    s0 = magnitude(float(guess))
    σ = iszero(s0) ? one(s0) : s0
    g(x) = residual(curve, x) / σ
    g_primal(x) = residual(primal, x) / σ
    scale(x) = magnitude(x) / σ
    return __implicit_root(
        g, g_primal, guess; bracket, scale, who = "implied_quote",
        hint = "implied_quote differentiates through the curve only, not through `family` or `guess`."
    )
end

# The quote of a standard family in closed form, the exact inverse of its constructor's price on
# the value of its instrument, or `nothing` where it is solved for. A maturity that is a dual number
# moves the instrument's payment dates, and is solved for, as before.
__closed_form_quote(curve, family, maturity) = nothing
function __closed_form_quote(curve, ::typeof(ZCBPrice), maturity)
    __ad_depth(maturity) == 0 || return nothing
    return FinanceCore.present_value(curve, ZCBPrice(0.0, maturity).instrument)
end
function __closed_form_quote(curve, family::typeof(ZCBYield), maturity)
    __ad_depth(maturity) == 0 && maturity > 0 || return nothing
    return __zero_coupon_yield(curve, family, maturity)
end
# A CMT quote is a semiannual par yield. In the last coupon period it is the coupon `c` that prices
# the bond at par plus accrued interest: `(1 + c/2)·D = 1 + c·(1/2 - T)`, so
# `c = (1 - D) / (T - (1 - D)/2)`.
function __closed_form_quote(curve, family::typeof(CMTYield), maturity)
    __ad_depth(maturity) == 0 && maturity > 0 || return nothing
    maturity > 1 / 2 && return __par_quote(curve, maturity, 2)
    loss = 1 - FinanceCore.present_value(curve, family(0.0, maturity).instrument)
    return loss / (maturity - loss / 2)
end
# An OIS quote of a year or less pays once at maturity, at the price `discount(yield, maturity)`, as
# `ZCBYield` does; a longer one is a par bond paying once a year.
function __closed_form_quote(curve, family::typeof(OISYield), maturity)
    __ad_depth(maturity) == 0 && maturity > 0 || return nothing
    return maturity <= 1 ? __zero_coupon_yield(curve, family, maturity) : __par_quote(curve, maturity, 1)
end
function __closed_form_quote(curve, ::typeof(ParYield), maturity)
    __ad_depth(maturity) == 0 && maturity > 0 || return nothing
    return __par_quote(curve, maturity, 2)
end

# The quoted yield `y` whose price `discount(y, T) = exp(-T·log(1 + y))` is the value `D` of the
# family's instrument, which pays 1 at `T` whatever the quote: `y = exp(-log(D) / T) - 1`.
function __zero_coupon_yield(curve, family, maturity)
    D = FinanceCore.present_value(curve, family(0.0, maturity).instrument)
    return expm1(-log(D) / maturity)
end

# The par yield, `frequency` times the coupon per period that prices the bond at 1: a bond with no
# short first stub pays `y / frequency` at each coupon time and 1 at maturity, so
# `y = frequency·(1 - D(T)) / Σᵢ D(tᵢ)`. A maturity that is not a whole number of periods has a
# stub, whose coupon `ParYield` sets from the yield itself, and is solved for.
function __par_quote(curve, maturity, frequency)
    __regular_schedule(maturity, frequency) || return nothing
    ts = coupon_times(maturity, frequency)
    return frequency * (1 - discount(curve, last(ts))) / sum(t -> discount(curve, t), ts)
end

"""
    par(curve,time;frequency=2)

Calculate the par yield for maturity `time` for the given `curve` and `frequency`, an integer or a `Periodic`. Returns a `Rate` object with periodicity corresponding to the `frequency`.

If `time` is shorter than one regular coupon period (e.g. `time=0.5` with `frequency=1`), the single stub payment implies a compounding frequency of `1/time`: the result is quoted as `Periodic(1/time)` when `1/time` is a (near-)integer, and otherwise an `ArgumentError` is thrown because the implied frequency cannot be represented as a `Periodic` rate.

If `time` is a whole number of coupon periods, the par yield is the level coupon that prices the bond at par, `(1 - DF(T)) / Σᵢ DF(tᵢ)` per period, and no root search is needed.

If `time` is longer than one coupon period but not a whole number of periods, the schedule has a short first stub which accrues its actual length (see `Bond.coupon_times`); the result is the internal rate of return of the par-priced true-accrual schedule, quoted as `Periodic(frequency)` — so `par` of a flat curve recovers the curve's rate at any maturity. On such stub schedules this yield quote differs from the annualized par *coupon* `c` solving `c·Σᵢ δᵢ·DF(tᵢ) + DF(T) = 1`, which is what `InterestRateSwap` uses for its fixed leg.

# Examples

```julia-repl
julia> c = Yield.Constant(0.04);

julia> par(c,4)
Periodic(0.03960780543711394, 2)

julia> par(c,4;frequency=1)
Periodic(0.04000000000000001, 1)

julia> par(c,0.6;frequency=4)
Periodic(0.03941362619587515, 4)

julia> par(c,0.2;frequency=4)
Periodic(0.0393749425894609, 5)

julia> par(c,2.5)
Periodic(0.03960780543711396, 2)
```
"""
function par(curve, time; frequency = 2)
    frequency = __frequency(frequency).frequency
    coup_times = coupon_times(time, frequency)
    Δt = step(coup_times)
    frequency_inner = 1 / Δt
    if !isinteger(round(frequency_inner, digits = 8))
        throw(
            ArgumentError(
                "par(curve, $time; frequency=$frequency) implies a coupon period of $Δt and a compounding frequency of 1/Δt = $frequency_inner, which is not an integer and cannot be represented as a `Periodic` rate. Choose a maturity commensurate with the coupon frequency."
            )
        )
    end
    compounding = Periodic(frequency_inner)
    if length(coup_times) > 1 && !__regular_schedule(time, frequency)
        return convert(compounding, __par_stub_yield(curve, time, frequency, coup_times))
    end
    # Whole periods (or one payment at `time`): the bond pays the same `r` at the end of every
    # period of length `Δt` and is priced at par, so `r` is its yield per period. It is quoted from
    # its force over `Δt`, because the check above accepts a `1/Δt` within 5e-9 of the frequency.
    r = (1 - discount(curve, time)) / sum(t -> discount(curve, t), coup_times)
    return convert(compounding, Continuous(log1p(r) / Δt))
end

# The yield of the par-priced bond whose maturity is not a whole number of periods. Its short
# first stub accrues its actual length: the bond pays `c·δᵢ` with the annualized coupon `c` of the
# true-accrual par condition (`__par_coupon`), and the yield is the internal rate of return of
# those payments, which has no closed form.
function __par_stub_yield(curve, time, frequency, coup_times)
    c = __par_coupon(curve, time, frequency)
    n = length(coup_times)
    cfs = Vector{typeof(c)}(undef, n + 1)
    times = Vector{eltype(coup_times)}(undef, n + 1)
    cfs[1] = -one(c)
    times[1] = zero(eltype(coup_times))
    @inbounds for i in 1:n
        coup = c * (i == 1 ? first(coup_times) : 1 / frequency)
        cfs[i + 1] = i == n ? 1 + coup : coup
        times[i + 1] = coup_times[i]
    end
    return FinanceCore.internal_rate_of_return(cfs, times)
end
