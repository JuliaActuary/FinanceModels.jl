module Fit

    abstract type FitMethod end


    """
        Fit.Loss(function)

    `function` should be a loss measure, such as `x->x^2` or `x->abs(x)`. This is used by the optimization algorithm in `fit` to determine optimal parameters as defined by this loss function.

    A subtype of FitMethod.

    # Examples
    ```julia-repl
    julia> mod0 = Yield.Constant();

    julia> quotes = ZCBPrice([0.9, 0.8, 0.7,0.6]);

    julia> fit(mod0,quotes,Fit.Loss(x->x^2))
    FinanceModels.Yield.Constant{Rate{Float64, Periodic}}(Periodic(0.12822921882254446, 1))
    ```

    (With `UnicodePlots` loaded, fitted yield models display as a zero-rate chart instead.)
    """
    struct Loss{T} <: FitMethod
        fn::T
    end

    """
        Bootstrap()

    A singleton type passed to `fit` to bootstrap a spline curve one quote at a time.
    Each step solves for the zero rate at the next quote maturity to match its price.

    Supports `Spline.Linear()` (equivalently `Spline.PolynomialSpline(1)` or
    `Spline.BSpline(1)`) and `Spline.ConstantForward()`. Bootstrapping requires that
    adding a knot on the right leaves every earlier curve segment unchanged, so earlier
    quotes stay exactly priced. Linear interpolation of zero rates and constant forwards
    between knots have this property; quadratic,
    cubic, higher-order B-spline, PCHIP, and Akima interpolation do not, because
    a later knot changes the shape of earlier segments. Fit those strategies
    across the complete quote set with `Fit.Loss(x -> x^2)`, and fit a monotone
    convex curve with `fit(Spline.MonotoneConvex(), quotes)`.

    After solving, every quote is repriced on the returned curve; a residual
    beyond root-finder precision throws an `ArgumentError` naming the quote.

    A subtype of FitMethod.

    # Examples

    ```julia
    quotes = ZCBPrice([0.99, 0.97, 0.94])
    curve = fit(Spline.Linear(), quotes, Fit.Bootstrap())
    discount(curve, 2) ≈ 0.97 # true
    ```
    """
    struct Bootstrap <: FitMethod
        # spline method
    end

    """
        Fit.LeastSquares(; weights = nothing, maxiters = 200, certify = true)

    Fit a model by weighted least squares: the parameters that minimize

        Σᵢ wᵢ (present_value(model, qᵢ.instrument) - qᵢ.price)²

    over the quotes `qᵢ`, with `wᵢ = 1` when `weights` is `nothing`. It applies to splines, knot
    curves and every model with `variables`, and to the contracts whose prices under the model
    ForwardDiff can differentiate twice:

    ```julia
    fit(model, quotes, Fit.LeastSquares())                     # the model's `variables`
    fit(Spline.Cubic(), quotes, Fit.LeastSquares())            # one knot per quote maturity
    fit(ZeroRateCurve(rates, knots, spline), quotes, Fit.LeastSquares())   # the curve's knots
    ```

    The last form fits a few knots to many quotes, whose maturities may repeat: ten knots to the
    thousand bonds of an index, for example. Like every knot-curve fit it starts from FinanceModels'
    standard initial rates, not the supplied curve's.

    `weights` holds one finite, non-negative number per quote. A weight of zero leaves its quote
    out: it is not priced, and in a spline fit it gets no knot. With
    `D` a bond's modified duration, weights of `1 / (price * D)^2` make each weighted residual
    approximately a yield error, so that long bonds do not dominate the fit.

    The solve has two phases, neither specific to a model or a contract:

    1. Levenberg–Marquardt on the Jacobian of the pricing residuals (ForwardDiff, first derivatives
       only) takes the parameters to where a Gauss–Newton step is at rounding, or no longer shrinks.
       `maxiters` limits its iterations.
    2. Newton's method with the exact Hessian of the sum of squares, which includes the residuals'
       curvature, goes on from there to a point it can certify as a local minimum, and that point
       is the fit. Its Hessian is positive definite and well conditioned, and its Newton
       correction is tested one parameter and one quote at a time. The estimated price move
       must be at most `1e-10` times the larger of the absolute quoted and current model prices,
       subject to the FX outright allowance below. A quote priced at zero also includes its
       absolute starting value in that scale. Across the full correction, the change in each
       quote's pricing gradient, multiplied by the square root of its weight, must have norm
       at most `1e-8` in the inverse Hessian metric of half the weighted sum of squares.
       The solver takes further Newton steps when the gradients change more than this.
       These local tests estimate the accuracy of the returned parameters.

    A fit that reprices its quotes is the zero-residual case of the same solve. A fit that cannot be
    certified throws a [`FitConvergenceError`](@ref FinanceModels.FitConvergenceError):

    - The quotes must determine every parameter. A parameter on which neither the prices nor their
      curvature depend throws an `ArgumentError` naming it. At an exact fit the pricing
      Jacobian must have full column rank. With nonzero residuals their curvature can also
      identify parameters.
    - `Spline.MonotoneConvex()`, `Spline.PCHIP()` and `Spline.Akima()` switch formulas as knot rates
      change, and a minimum on a switch cannot be certified by derivatives. Prefer
      `Spline.Linear()` or `Spline.Cubic()` for more quotes than knots.
    - A model's variables stay strictly inside their intervals, and each needs an interval
      (`lower .. upper`). A fit whose minimum is on or beyond a bound, or too near one to tell,
      throws rather than return the bound.
    - Where the prices cannot be resolved to that tolerance the fit throws rather than stop short:
      quotes whose sizes differ by many orders of magnitude and share a parameter, a price that
      is a small difference of large amounts, or a quote priced at zero that the starting model
      also values at zero.
    - The certificate takes second derivatives of the prices. A pricer that is differentiable only
      to first order (a Hull–White swaption, or a model that runs a `fit` of its own) throws; use
      `Fit.Loss`. A model without `variables` (`Yield.SmithWilson`, which has a closed-form
      `fit(model, quotes)`) is a `MethodError`.

    For `FX.Forwards` with a foreign spline or knot curve, the residuals are the quotes' own under
    the FX model, whatever mix of contracts they are. Derivatives with respect to the domestic
    curve are available for sets of outrights and par basis-swap legs. The tolerance on the
    Newton correction in an outright's net present value is at least four floating-point
    spacings at the size of the larger discounted leg. For a par outright the relative
    tolerance based on its starting or current value can give a larger allowance.

    ## Several starts

    A fit of a model with `variables` takes `starts`, the models whose variables the search starts
    from: `fit(model, quotes, Fit.LeastSquares(); starts = default_starts(model, variables))`. Each is
    searched for `maxiters` iterations, and the search that ended on the lowest sum of squares, the
    first of equals, goes on for up to ten times `maxiters` more. For most models the default is the
    model itself; for `Yield.NelsonSiegel` and `Yield.NelsonSiegelSvensson`, whose sum of squares
    has several valleys in the decay times, it is the model and a spread of decay times (see
    [`default_starts`](@ref FinanceModels.default_starts)). Fields that are not variables are the
    fitted model's own, whatever a start holds there.

    ## Without the certificate: `certify = false`

    `Fit.LeastSquares(certify = false)` returns the certified minimum where there is one, the same
    model as `Fit.LeastSquares()`, and otherwise the model where the search stopped, on the search's
    own evidence. It is what `fit(model, quotes)` uses for `Yield.NelsonSiegel` and
    `Yield.NelsonSiegelSvensson`, whose best fit to noisy quotes is often one the certificate
    declines: a coefficient on the end of its interval, or parameters that the quotes determine only
    together. Such a model is the best price fit found; nothing is claimed about how well the
    quotes determine its parameters, or about its rates beyond the quoted maturities. It is
    returned when:

    - the search stopped of itself: a further Gauss–Newton step moves no price by more than `1e-12`
      of its size, or the sum of squares has stopped changing. A search that used up its
      iterations (ten times `maxiters` after the first `maxiters`) throws;
    - a variable that the search took to an end of its interval can be held on that end, with the
      other variables fitted again, without the sum of squares falling on moving it back inside.
      The model is returned with the variable on that end. An end where the model has no finite
      prices (a decay time of zero) throws;
    - the sum of squares does not curve downward where the search stopped. A search that starts on
      a maximum or a saddle does not move, and that is not a fit.

    The fit has derivatives where it is the certified minimum. Differentiating a fit that the
    certificate declines throws a [`FitConvergenceError`](@ref FinanceModels.FitConvergenceError)
    with the certificate's reason; the plain call is unaffected.

    The minimum is a local one, and need not be the best fit of all parameters. `optimizer` and
    `solve_kwargs` belong to [`Fit.Loss`](@ref FinanceModels.Fit.Loss) and are not accepted. The
    solve works in `Float64` at least: a model of `Float32` numbers is returned with `Float64`
    variables. Refitting a curve with `BigFloat` knot rates preserves that precision and uses the same stopping tolerances.

    Fits are differentiable with ForwardDiff with respect to quote prices, the contract numbers
    listed under "Differentiating through a fit" in [`fit`](@ref FinanceModels.fit), the weights,
    and a `Yield.FlatForwardAt` forward, for any such model and any number of quotes. The derivatives are
    implicit ones, evaluated at the fitted parameters with the Hessian that certified them.
    A differentiated fit can throw when a repriced quote is at a turning point and a two-sided
    sensitivity cannot be resolved at the precision of the quoted price.

    A subtype of FitMethod.

    # Examples

    ```julia
    knots = [1.0, 2.0, 5.0, 10.0, 20.0]
    c0 = ZeroRateCurve(fill(0.04, length(knots)), knots, Spline.Cubic())
    curve = fit(c0, bond_quotes, Fit.LeastSquares())
    weighted = fit(c0, bond_quotes, Fit.LeastSquares(weights = w))
    ```
    """
    struct LeastSquares{W} <: FitMethod
        weights::W
        maxiters::Int
        certify::Bool
        # Constructed by keyword only, so that options can be added without changing existing calls.
        LeastSquares(; weights = nothing, maxiters::Integer = 200, certify::Bool = true) =
            new{typeof(weights)}(weights, maxiters, certify)
    end


end

"""
    default_variables(model)

The parameters `fit` optimizes for `model`: a tuple of optic => interval pairs (or 1-tuples of an
optic, for an unbounded parameter). For example, to optimize `a` and `b` of a custom model:

```julia
struct MyModel <: FinanceModels.AbstractModel
    a
    b
end

FinanceModels.default_variables(m::MyModel) = (
    @optic(_.a) => 0.0 .. 100.0,
    @optic(_.b) => -10.0 .. 10.0,
)
```

See [`fit`](@ref FinanceModels.fit), "Defining the variables".
"""
default_variables(m::Yield.Constant) = ((@optic(_.rate.continuous_value) => -1.0 .. 1.0),)
default_variables(m::Yield.NelsonSiegel) = (
    @optic(_.τ₁) => 0.0 .. 100.0,
    @optic(_.β₀) => -10.0 .. 10.0,
    @optic(_.β₁) => -10.0 .. 10.0,
    @optic(_.β₂) => -10.0 .. 10.0,
)
default_variables(m::Yield.NelsonSiegelSvensson) = (
    @optic(_.τ₁) => 0.0 .. 100.0,
    @optic(_.τ₂) => 0.0 .. 100.0,
    @optic(_.β₀) => -10.0 .. 10.0,
    @optic(_.β₁) => -10.0 .. 10.0,
    @optic(_.β₂) => -10.0 .. 10.0,
    @optic(_.β₃) => -10.0 .. 10.0,
)
default_variables(m::Yield.CairnsPritchard) = (
    @optic(_.c₁) => 0.001 .. 10.0,
    @optic(_.c₂) => 0.001 .. 10.0,
    @optic(_.b₀) => -1.0 .. 1.0,
    @optic(_.b₁) => -10.0 .. 10.0,
    @optic(_.b₂) => -10.0 .. 10.0,
)
default_variables(m::Yield.CairnsPritchardExtended) = (
    @optic(_.c₁) => 0.001 .. 10.0,
    @optic(_.c₂) => 0.001 .. 10.0,
    @optic(_.c₃) => 0.001 .. 10.0,
    @optic(_.b₀) => -1.0 .. 1.0,
    @optic(_.b₁) => -10.0 .. 10.0,
    @optic(_.b₂) => -10.0 .. 10.0,
    @optic(_.b₃) => -10.0 .. 10.0,
)
default_variables(m::Equity.BlackScholesMerton{T, U, V}) where {T, U, V <: Volatility.Constant} = ((@optic(_.σ.σ) => 0.0 .. 10.0),)
default_variables(m::Volatility.Constant) = ((@optic(_.σ) => 0.0 .. 10.0),)
default_variables(m::ShortRate.Vasicek) = (
    @optic(_.a) => 0.0 .. 5.0,
    @optic(_.b) => -0.1 .. 0.5,
    @optic(_.σ) => 0.0 .. 1.0,
    @optic(_.initial.continuous_value) => -0.05 .. 0.2,
)
default_variables(m::ShortRate.CoxIngersollRoss) = (
    @optic(_.a) => 0.0 .. 5.0,
    @optic(_.b) => 0.0 .. 0.5,
    @optic(_.σ) => 0.0 .. 1.0,
    @optic(_.initial.continuous_value) => 0.0 .. 0.2,
)
default_variables(m::ShortRate.HullWhite) = (
    @optic(_.a) => 0.0 .. 5.0,
    @optic(_.σ) => 0.0 .. 1.0,
)
# FX.Forwards: the free variables live on the base-currency (`foreign`) curve — spot and
# the domestic curve are calibration inputs — so compose the foreign curve's own optics
# through the `foreign` field.
default_variables(m::FX.Forwards) = map(o -> __fx_foreign_optic(o), default_variables(m.foreign))
__fx_foreign_optic(o::Base.Pair) = Accessors.opcompose(@optic(_.foreign), o.first) => o.second
__fx_foreign_optic(o::Tuple) = (Accessors.opcompose(@optic(_.foreign), only(o)),)
__fx_foreign_optic(o) = Accessors.opcompose(@optic(_.foreign), o)

"""
    default_optimizer(model)

The optimizer [`fit`](@ref FinanceModels.fit) uses for `model` when none is given:
`OptimizationOptimJL.LBFGS()`, and `OptimizationOptimJL.Newton()` for a spline other than
`Spline.MonotoneConvex()`. To change a custom model's default:

```julia
FinanceModels.default_optimizer(m::MyModel) = OptimizationOptimJL.NelderMead()
```
"""
default_optimizer(m) = OptimizationOptimJL.LBFGS()
default_optimizer(m::T) where {T <: Spline.SplineCurve} = OptimizationOptimJL.Newton()
default_optimizer(::Spline.MonotoneConvex) = OptimizationOptimJL.LBFGS()

# The loss of a `fit` without a method. It has a name so that `__fit_knot_rates` can tell it from a loss
# the caller gave.
__squared(x) = x^2
__default_loss(m) = Fit.Loss(__squared)

"""
    default_starts(model, variables = default_variables(model))

The models a [`Fit.LeastSquares`](@ref FinanceModels.Fit.LeastSquares) fit of `model` starts its
search from when `fit` is not given `starts`: `(model,)` for most models. The fit searches from
each, and goes on from the search that ended on the lowest sum of squares, the first of equals.

`Yield.NelsonSiegel` and `Yield.NelsonSiegelSvensson` have more, because their sum of squares has
several valleys in the decay times and a single search ends in the one nearest its start:

- `Yield.NelsonSiegelSvensson`: `model`, then one start for each pair `τ₁ < τ₂` of the decay times
  0.3, 0.7, 1.5, 3, 6, 12 and 25 (21 pairs);
- `Yield.NelsonSiegel`: `model`, then one start for each of the decay times 0.5, 2 and 8.

In the added starts the `β` coefficients that are variables are zero, and every field that is not a
variable is `model`'s. A decay time that is not a variable stays `model`'s, and the other is swept
alone; a decay time outside its interval in `variables` is left out. With no decay time among the
variables the model is the only start: the fit is then linear in the coefficients.

A start supplies the starting values of the variables. To search from one model only, which keeps a
daily refit nearer the previous day's curve:

```julia
fit(yesterday, quotes; starts = (yesterday,))
```

To give a custom model several starts:

```julia
FinanceModels.default_starts(m::MyModel, variables = FinanceModels.default_variables(m)) =
    (m, MyModel(1.0, 0.0), MyModel(10.0, 0.0))
```
"""
default_starts(model, variables = default_variables(model)) = (model,)

__variable_optic(v::Base.Pair) = v.first
__variable_optic(v::Tuple) = only(v)
__variable_optic(v) = v
__variable_range(v::Base.Pair) = v.second
__variable_range(v) = -Inf .. Inf
# The interval of the variable that `optic` addresses, or `nothing` when it is not a variable. (Over
# the tuple by recursion, which keeps each variable's type known to the compiler.)
__variable_interval(::Tuple{}, optic) = nothing
__variable_interval(variables::Tuple, optic) = __variable_optic(first(variables)) == optic ?
    __variable_range(first(variables)) : __variable_interval(Base.tail(variables), optic)
__strictly_inside(interval, x) = minimum(interval) < x < maximum(interval)
# A coefficient of an added start: zero when it is a variable whose interval holds zero.
function __start_coefficient(variables, optic, x)
    interval = __variable_interval(variables, optic)
    return interval !== nothing && __strictly_inside(interval, zero(x)) ? zero(x) : x
end
# The decay times an added start may take: the grid's inside the interval, or the model's own when
# the decay time is not a variable.
function __start_decays(variables, optic, own, grid)
    interval = __variable_interval(variables, optic)
    return interval === nothing ? [own] : [oftype(own, t) for t in grid if __strictly_inside(interval, t)]
end

const __NSS_DECAY_STARTS = (0.3, 0.7, 1.5, 3.0, 6.0, 12.0, 25.0)
const __NS_DECAY_STARTS = (0.5, 2.0, 8.0)

function default_starts(m::Yield.NelsonSiegelSvensson, variables = default_variables(m))
    τ₁s = __start_decays(variables, @optic(_.τ₁), m.τ₁, __NSS_DECAY_STARTS)
    τ₂s = __start_decays(variables, @optic(_.τ₂), m.τ₂, __NSS_DECAY_STARTS)
    swept = (__variable_interval(variables, @optic(_.τ₁)) !== nothing, __variable_interval(variables, @optic(_.τ₂)) !== nothing)
    starts = [m]
    any(swept) || return starts   # the coefficients alone: one minimum
    β₀ = __start_coefficient(variables, @optic(_.β₀), m.β₀)
    β₁ = __start_coefficient(variables, @optic(_.β₁), m.β₁)
    β₂ = __start_coefficient(variables, @optic(_.β₂), m.β₂)
    β₃ = __start_coefficient(variables, @optic(_.β₃), m.β₃)
    for τ₁ in τ₁s, τ₂ in τ₂s
        all(swept) && τ₁ >= τ₂ && continue
        start = Yield.NelsonSiegelSvensson(τ₁, τ₂, β₀, β₁, β₂, β₃)
        start in starts || push!(starts, start)
    end
    return starts
end

function default_starts(m::Yield.NelsonSiegel, variables = default_variables(m))
    starts = [m]
    __variable_interval(variables, @optic(_.τ₁)) === nothing && return starts
    β₀ = __start_coefficient(variables, @optic(_.β₀), m.β₀)
    β₁ = __start_coefficient(variables, @optic(_.β₁), m.β₁)
    β₂ = __start_coefficient(variables, @optic(_.β₂), m.β₂)
    for τ₁ in __start_decays(variables, @optic(_.τ₁), m.τ₁, __NS_DECAY_STARTS)
        start = Yield.NelsonSiegel(τ₁, β₀, β₁, β₂)
        start in starts || push!(starts, start)
    end
    return starts
end

# The AD backend of one solve. `SecondOrder` serves both first-order optimizers (LBFGS/Fminbox use
# the gradient, via the inner backend) and second-order ones (Newton/IPNewton use the Hessian), so
# OptimizationBase never auto-promotes a first-order declaration and warns; first-order paths never
# build the Hessian. ForwardDiff tells dual numbers apart only by their tags' types, so solves that
# overlap (a fit inside another fit's loss, or fits on several threads) need tags of different types:
# each running solve leases an owner number `O` and puts it in its tags.
struct __FitTagKey{O, N} end

# The owner numbers of the running solves. A solve leases the lowest free one and returns it when it
# ends, so sequential fits reuse owner 1 and its compiled methods, and only overlapping solves add one.
const __FIT_OWNERS = Bool[]
const __FIT_OWNERS_LOCK = ReentrantLock()
function __lease_fit_owner()
    return lock(__FIT_OWNERS_LOCK) do
        i = findfirst(!, __FIT_OWNERS)
        i === nothing ? (push!(__FIT_OWNERS, true); length(__FIT_OWNERS)) : (__FIT_OWNERS[i] = true; i)
    end
end
__return_fit_owner(i) = lock(() -> (__FIT_OWNERS[i] = false), __FIT_OWNERS_LOCK)

# The fitting loss: `loss_method.fn` summed over the price residuals of `quotes` under `model`.
__quote_loss(model, loss_method, quotes) = mapreduce(+, quotes) do q
    loss_method.fn(__quote_value(model, q) - q.price)
end

# A quote's value under the model being fitted. A par basis-swap quote is a base-currency quote: its
# leg is valued on the FX model's foreign curve, the native route (`FX.__implied_foreign_quote` checks
# its pair), as the spline fits of an FX model do.
__quote_value(model, q) = present_value(model, q.instrument)
__quote_value(m::FX.Forwards, q::Quote{<:Any, <:FX.BasisSwapLeg}) = present_value(m.foreign, FX.__implied_foreign_quote(m, q).instrument)

# A knot-curve fit's trial curve (optimizer candidate, bootstrap step, calibration Jacobian): knot
# rates `z` over tenors validated up front, built without a copy or a finite-rate check, so a
# non-finite candidate mid-search is a bad residual rather than an exception. The caller resolves
# `interpolation = Yield.__interpolation(spline, length(tenors))` once, outside its solve, so every
# trial curve has one concrete type.
__trial_curve(spline, interpolation, z, tenors, extrapolation) =
    Yield.__build(spline, interpolation, Yield.KnotGrid(Yield.Unchecked(), z, tenors); extrapolation)

"""
    FitConvergenceError(retcode, msg)

Thrown by [`fit`](@ref FinanceModels.fit) when the optimizer does not report a successful solve. `retcode` is
the solver's `SciMLBase.ReturnCode` (for example `ReturnCode.MaxIters` or
`ReturnCode.Failure`) and `msg` describes the failed fit.

A failed solve can leave the parameters at the starting guess, so `fit` throws rather than
return an unfitted model. Address the cause and fit again: a different starting model, a
different `optimizer`, tighter or longer `solve_kwargs` (for example
`solve_kwargs = (; maxiters = 10_000)`), or quotes that the model can fit. Choose the model
deliberately; switching to another interpolation method on failure changes the curve.
"""
struct FitConvergenceError{R} <: Exception
    retcode::R
    msg::String
end

function Base.showerror(io::IO, e::FitConvergenceError)
    return print(io, "FitConvergenceError: ", e.msg, " (optimizer return code ", e.retcode, ")")
end

# Minimize `loss(x, quotes)` from `x0` and return the solution. The quotes are the problem's data
# (capturing them in `loss` made a Nelson-Siegel fit about 8% slower). Every optimizer-backed fit
# either returns a successful solution or throws: a failed solve may leave the solution equal to
# `x0`, and a model built from it would make optimizer failure look like a valid (but unfitted)
# result. Every evaluation runs through `__own_duals`; SciMLBase gives `x` the type of a dual number
# it finds in the quotes, so that case throws at the first evaluation. `who` and `hint` name the fit
# in the error. The solve holds its owner number until it returns or throws.
function __minimize(loss, x0, quotes, optimizer, solve_kwargs; lb = nothing, ub = nothing, who, hint)
    owner = __lease_fit_owner()
    try
        return __minimize(Val(owner), loss, x0, quotes, optimizer, solve_kwargs; lb, ub, who, hint)
    finally
        __return_fit_owner(owner)
    end
end
function __minimize(::Val{O}, loss, x0, quotes, optimizer, solve_kwargs; lb, ub, who, hint) where {O}
    outer = ForwardDiff.Tag(__FitTagKey{O, :outer}(), eltype(x0))
    inner = ForwardDiff.Tag(__FitTagKey{O, :inner}(), eltype(x0))  # created second, so it nests inside `outer`
    own = Tuple{typeof(outer), typeof(inner)}
    adtype = DifferentiationInterface.SecondOrder(AutoForwardDiff(; tag = outer), AutoForwardDiff(; tag = inner))
    objective(x, qs) = convert(eltype(x), __own_duals(x -> loss(x, qs), x, eltype(x), own, who, hint))
    prob = Optimization.OptimizationProblem(Optimization.OptimizationFunction(objective, adtype), x0, quotes; lb, ub)
    sol = Optimization.solve(prob, optimizer; solve_kwargs...)
    Optimization.SciMLBase.successful_retcode(sol.retcode) || throw(
        FitConvergenceError(sol.retcode, "model fitting did not converge")
    )
    return sol.u
end

"""
    fit(
        model, 
        quotes, 
        method=Fit.Loss(x -> x^2);
        variables=default_variables(model),
        optimizer=default_optimizer(model),
        solve_kwargs=(;)
        )

Fit a model to a collection of quotes using a loss function and optimization method.

## Arguments
- `model`: The initial model to fit, which is generally an instantiated but un-optimized model.
- `quotes`: A collection of quotes to fit the model to.
- `method::F=Fit.Loss(x -> x^2)`: The loss function to use for fitting the model. Defaults to the squared loss function. 
  - `method` can also be `Bootstrap()` with `Spline.Linear()` or `Spline.ConstantForward()`. Other interpolation strategies require a full-curve `Fit.Loss`.
  - [`Fit.LeastSquares()`](@ref FinanceModels.Fit.LeastSquares) minimizes the (weighted) squared pricing residuals of any model with a solver of its own, which certifies the minimum it returns. It takes `variables` (or, for a spline, `extrapolation`), not `optimizer` or `solve_kwargs`.
- `variables=default_variables(model)`: The variables to optimize over. This is a tuple of optic => interval pairs specifying which parameters of the model can vary. See extended help for more. Spline and knot-curve fits vary the knot rates and do not take `variables`.
- `optimizer=default_optimizer(model)`: The optimization algorithm to use. The default optimization for a given model is `LBFGS()` from Optim.jl (via OptimizationOptimJL), a quasi-Newton method with automatic differentiation via ForwardDiff. See extended help for more on customizing the solver.
- `starts=default_starts(model, variables)`: For a `Fit.LeastSquares` fit of a model with `variables`, the models to start the search from (see [`default_starts`](@ref FinanceModels.default_starts)).
- `solve_kwargs=(;)`: Keyword arguments passed to `Optimization.solve` with the optimizer, such as
  `(; maxiters = 10_000, abstol = 1e-12)` or Optim.jl's `g_tol`. Use them to tighten a loss fit.
- `extrapolation=:flat_forward`: For `Spline.SplineCurve` fits (including
  `Spline.MonotoneConvex()`), the long-end policy beyond the last knot (see
  [`Yield.Spline`](@ref FinanceModels.Yield.Spline)). Also accepts `:flat_zero`, `:linear`,
  `Yield.FlatForwardAt(rate)`, and (except for MonotoneConvex) `:extension`.

Fitting a `Spline.SplineCurve` places one knot at each quote maturity and returns the same
curve type as [`ZeroRateCurve`](@ref): a `Yield.MonotoneConvex` for `Spline.MonotoneConvex()`
(whose default optimizer is `LBFGS()`) and a `Yield.Spline` otherwise (default `Newton()`).
`Fit.Bootstrap()` accepts `Spline.Linear()` and `Spline.ConstantForward()` only. Fitting an existing knot curve
(`fit(curve, quotes)`, a [`Yield.AbstractInterpolatedZeroCurve`](@ref)) fits new knot rates at
its tenors with its interpolation method and `extrapolation`, by the same solve as a spline fit
and from the same starting rates (not the curve's own); its default optimizer is the spline's.

Where every quote is for a `Cashflow` (as `ZCBYield` and `ZCBPrice` are), with one at each knot, a
positive maturity, and a price of the same sign as its amount, each price gives the zero rate at
its own maturity. `fit(model, quotes)` then computes the knot rates directly and runs no
optimizer. A `method`, `optimizer` or `solve_kwargs` (even `(;)`, but not `nothing`) asks for the
solve. The same holds for the foreign curve of an `FX.Forwards` fitted to outrights.

With fewer quotes than a polynomial or B-spline needs for its order, the order is reduced to one
less than the number of knots (see
[`Spline.PolynomialSpline`](@ref FinanceModels.Spline.PolynomialSpline)): `fit(Spline.Cubic(), quotes)`
with two quotes returns a linear curve.

The optimization routine will then attempt to modify parameters of `model` to best fit the quoted prices of the contracts underlying the `quotes` by calling `present_value(model,contract)`. The optimization will minimize the loss function specified within `Fit.Loss(...)`. 

`Yield.NelsonSiegel` and `Yield.NelsonSiegelSvensson` are the exception: without a method,
`fit(model, quotes)` is `fit(model, quotes, Fit.LeastSquares(certify = false))`, a least-squares
fit searched from several starting decay times. One bounded quasi-Newton search from the model
ended in a poor valley of the decay times for most quotes. To start from the given model only, as
for a daily refit that should stay near the previous day's curve, pass
`starts = (model,)`. Passing `optimizer` or `solve_kwargs`, or `Fit.Loss(x -> x^2)` as the method,
selects the loss fit as before.

Different types of quotes are appropriate for different kinds of models. For example, if you try to value a set of equity `Option.EuroCall`s with a `Yield.Constant`, you will get an error because the `present_value(m<:Yield.Constant,o<:Option.EuroCall)` is not defined.

## Returns
- The fitted model.

## Differentiating through a fit

Spline fits (`fit(spline, quotes)` and `fit(Spline.Linear(), quotes, Fit.Bootstrap())`,
including `FX.Forwards` with a spline foreign curve) and fits of an existing knot curve with one
knot per quote are differentiable with ForwardDiff: when
quote prices, rates, or cashflow amounts are dual numbers, the fitted knot rates carry the exact
first-order derivatives of the calibration. They come from the implicit function theorem at
the fitted curve, not from the solver's iterations, and their values are the primal fit exactly.

```julia
tenors = [1.0, 2.0, 5.0, 10.0]
value(rates) = pv(fit(Spline.Linear(), OISYield.(rates, tenors), Fit.Bootstrap()), cashflows)
ForwardDiff.gradient(value, [0.03, 0.032, 0.035, 0.037])   # ∂value/∂quoted rates
```

- The derivatives are first order, with respect to the quotes passed to `fit`. Nested
  (higher-order) dual numbers, and dual maturities or cashflow times, throw.
- A refitted knot curve needs one knot per quote; with another number of knots the implicit
  solve is not square and throws a `DimensionMismatch`.
- The fit must reprice its quotes. Bootstrap does; a loss fit is differentiated only if the
  largest absolute component of one Newton correction of its knot rates towards the exact fit
  is at most `1e-6`. That correction is a local estimate of the fit's error, not a guaranteed
  distance to the exact solution.
- A fitted `Spline.MonotoneConvex()`, `Spline.PCHIP()`, or `Spline.Akima()` curve that lies on a
  kink of its interpolation (flat quotes, for example) has no derivative there and throws.
- `Fit.LeastSquares()` fits differentiate the minimum itself rather than the repricing
  equations: for any model, any number of quotes and knots, and also with respect to the weights.
- Other models' loss `fit`s differentiate none of their inputs. Every solve checks its parameters
  and its loss (or residual) at each evaluation: a caller's dual number that reaches them, from
  the quotes, a contract type the fit does not strip, or a fixed model field, throws an
  `ArgumentError` instead of differentiating the solver's iterations.

See [Sensitivities Through Calibration](@ref) for details.

# Examples
```julia-repl
julia> model = Yield.Constant();

julia> quotes = ZCBPrice([0.9, 0.8, 0.7,0.6]);

julia> fit(model,quotes)
FinanceModels.Yield.Constant{Rate{Float64, Periodic}}(Periodic(0.12822921882254446, 1))
```

(With `UnicodePlots` loaded, fitted yield models display as a zero-rate chart instead.)

# Extended help

## Customizing the Solver

The default solver is `LBFGS()` from Optim.jl (via OptimizationOptimJL). This is a quasi-Newton method that uses automatic differentiation (ForwardDiff) to compute gradients efficiently.
 - Any solver from OptimizationOptimJL can be used, e.g. `fit(...; optimizer=OptimizationOptimJL.Newton())` or `fit(...; optimizer=OptimizationOptimJL.NelderMead())`.
 - Solver settings go in `solve_kwargs`, e.g. `fit(...; solve_kwargs = (; maxiters = 10_000, g_tol = 1e-12))`.
 - More documentation is available from the upstream packages:
   - [Optim.jl](https://julianlsolvers.github.io/Optim.jl/stable/)
   - [Optimization.jl](https://docs.sciml.ai/Optimization/stable/)
   - [AccessibleModels.jl](https://github.com/JuliaAPlavin/AccessibleModels.jl)

## Defining the variables

An arbitrarily complex model may be the object we intend to fit - how does `fit` know what free variables are able to be solved for within the given model?
`variables` is a tuple of optic => interval pairs. What does this mean?
- An optic (or "lens") is a way to define an accessor to a given object. Example:

```julia-repl
julia> using Accessors, AccessibleModels, IntervalSets

julia> obj = (a = "AA", b = "BB");

julia> lens = @optic _.a
(@optic _.a)

julia> lens(obj)
"AA"
```
An optic argument is a tuple of optic => interval pairs. For example, we might have a model as follows where we want 
`fit` to optimize parameters `a` and `b`:

```julia
struct MyModel <:FinanceModels.AbstractModel
     a 
     b 
end

FinanceModels.default_variables(m::MyModel) = (
    @optic(_.a) => 0.0 .. 100.0,
    @optic(_.b) => -10.0 .. 10.0,
)
```
In this way, `fit` knows which arbitrary parameters in a given object may be modified. Technically, we are not modifying the immutable `MyModel`, but instead efficiently creating a new instance. This is enabled by [AccessibleModels.jl](https://github.com/JuliaAPlavin/AccessibleModels.jl).

Note that not all optimization algorithms want a bounded interval. In that case, simply leave off the paired range. The prior example would then become:

```julia
FinanceModels.default_variables(m::MyModel) = (
    (@optic(_.a),),
    (@optic(_.b),),
)
```


## Additional Examples

See the tutorials in the package documentation for FinanceModels.jl or the docstrings of FinanceModels.jl's available model types.
"""
function fit(
        mod0,
        quotes,
        method::F = __default_loss(mod0);
        variables = default_variables(mod0),
        optimizer = default_optimizer(mod0),
        solve_kwargs = (;)
    ) where
    {F <: Fit.Loss}
    quotes = collect(quotes)   # read by every loss evaluation
    # AccessibleModels parameterizes the model: the transformed vector the optimizer moves, its
    # bounds, and the model rebuilt from a candidate.
    params = AccessibleModel(mod0, variables)
    build(x) = AccessibleModels.from_transformed(x, params)
    x0 = collect(AccessibleModels.transformed_vec(params))
    bounds = AccessibleModels.transformed_bounds(params)
    lb = haskey(bounds, :lb) ? collect(bounds.lb) : nothing
    ub = haskey(bounds, :ub) ? collect(bounds.ub) : nothing
    # Ensure x0 is strictly interior to avoid Fminbox boundary warnings
    # and to avoid degenerate starting points (e.g., σ=0 for Black-Scholes)
    if lb !== nothing && ub !== nothing
        for i in eachindex(x0)
            if x0[i] <= lb[i] || x0[i] >= ub[i]
                x0[i] = (lb[i] + ub[i]) / 2
            end
        end
    end
    loss(x, qs) = __quote_loss(build(x), method, qs)
    return build(
        __minimize(
            loss, x0, quotes, optimizer, solve_kwargs; lb, ub,
            who = "fit($(nameof(typeof(mod0))))",
            hint = "This fit does not differentiate its inputs; spline fits such as fit(Spline.Linear(), quotes) " *
                "differentiate quote prices. To differentiate a valuation with respect to a fitted curve's " *
                "knot rates, use reconstruct(curve; rates = dual_rates).",
        )
    )

end

# Nelson–Siegel and Svensson curves are fitted by least squares from several starts
# (`default_starts`): the loss fit's single bounded quasi-Newton search ended in a poor valley of the
# decay times for most quotes. `optimizer` or `solve_kwargs` ask for the loss fit, as they always
# have.
function fit(
        mod0::Union{Yield.NelsonSiegel, Yield.NelsonSiegelSvensson}, quotes;
        variables = default_variables(mod0), starts = nothing, optimizer = nothing, solve_kwargs = nothing
    )
    if optimizer === nothing && solve_kwargs === nothing
        starts = something(starts, default_starts(mod0, variables))
        return fit(mod0, quotes, Fit.LeastSquares(; certify = false); variables, starts)
    end
    starts === nothing || throw(
        ArgumentError(
            "fit($(nameof(typeof(mod0)))): `starts` belongs to a Fit.LeastSquares fit, and `optimizer` or `solve_kwargs` " *
                "to a Fit.Loss fit. Give one or the other."
        )
    )
    return fit(
        mod0, quotes, __default_loss(mod0); variables,
        optimizer = something(optimizer, default_optimizer(mod0)), solve_kwargs = something(solve_kwargs, (;))
    )
end

# Flat knot rates are singular under ForwardDiff for interpolants whose slope formula
# contains divided differences (notably PCHIP and Akima), so each method starts from a
# small slope: the DataInterpolations methods near a flat 5%, MonotoneConvex from 1% to 5%
# (a single knot starts at the midpoint).
# PCHIP and Akima also switch formulas where adjacent secant slopes are equal, which a seed
# linear in the knot number gives on an evenly spaced grid, and where PCHIP's end slopes are 0
# or three times the end secant. They start from a curve that is strictly increasing and
# strictly concave in the tenors themselves, which stays away from every switch.
__curve_fit_seed(n, lo, hi) = n <= 1 ? fill((lo + hi) / 2, n) : collect(range(lo, hi; length = n))
__knot_fit_seed(::Spline.SplineCurve, tenors) = __curve_fit_seed(length(tenors), 0.049, 0.051)
__knot_fit_seed(::Spline.MonotoneConvex, tenors) = __curve_fit_seed(length(tenors), 0.01, 0.05)
__knot_fit_seed(::Union{Spline.PCHIP, Spline.Akima}, tenors) = 0.05 .- 0.01 .* exp.(-tenors ./ (1 + maximum(tenors; init = 0)))

# A spline fit places its knots at the sorted quote maturities. (`fit(spline, quotes; kwargs...)`
# reaches it through the generic method's default loss, which passes the keywords on.)
function fit(
        mod0::T, quotes, method::F; optimizer = nothing, solve_kwargs = nothing,
        extrapolation = :flat_forward
    ) where {T <: Spline.SplineCurve, F <: Fit.Loss}
    quotes, primal_quotes = __calibration_quotes(quotes)
    tenors = sort!([maturity(q) for q in primal_quotes])
    return __fit_knot_rates(mod0, tenors, quotes, primal_quotes, method, extrapolation; optimizer, solve_kwargs)
end

# Refitting a knot curve keeps its knot tenors, interpolation method and extrapolation policy, and
# starts from the spline fit's seed rather than the curve's own rates: the price loss can be
# numerically flat at those (a high rate at a long tenor discounts to ~0), and the solver would
# accept the unfitted start.
function fit(
        c::Yield.AbstractInterpolatedZeroCurve, quotes, method::Fit.Loss;
        optimizer = nothing, solve_kwargs = nothing
    )
    quotes, primal_quotes = __calibration_quotes(quotes)
    return __fit_knot_rates(c.spline, Yield.knot_tenors(c), quotes, primal_quotes, method, c.extrapolation; optimizer, solve_kwargs)
end

# Every loss fit of knot rates, for every interpolation method including
# `Spline.MonotoneConvex()`: one trial curve per candidate built by the same `Yield.__build` as
# `ZeroRateCurve`, and a validated `ZeroRateCurve` as the result. The callers collect the quotes
# once, with their primal copies (`__calibration_quotes`).
#
# With no loss, `optimizer` or `solve_kwargs` from the caller, zero-coupon quotes at the knots need no
# solver (`__zero_coupon_rates`).
function __fit_knot_rates(spline, tenors, quotes, primal_quotes, method, extrapolation; optimizer, solve_kwargs)
    # The solve runs on primal quotes; dual numbers in the quotes or the extrapolation policy
    # are propagated afterwards by the implicit function theorem (see `__implicit_knot_curve`).
    primal_extrapolation = __primal_extrapolation(extrapolation)
    # Validate the policy and the knot grid once, up front (duplicate maturities, too few
    # knots for the interpolant, `:extension` with MonotoneConvex, …) with the same errors as
    # direct construction; trial curves reuse them.
    who = "fit($(spline))"
    grid0 = Yield.KnotGrid(__knot_fit_seed(spline, tenors), tenors, spline; who)
    by_default = method.fn === __squared && optimizer === nothing && solve_kwargs === nothing
    rates = by_default ? __zero_coupon_rates(grid0, primal_quotes) : nothing
    if rates === nothing
        interpolation = Yield.__interpolation(spline, length(grid0.tenors))
        loss(u, qs) = __quote_loss(__trial_curve(spline, interpolation, u, grid0.tenors, primal_extrapolation), method, qs)
        # The barrier keeps a fit that needs no solver from inferring one: several seconds for each
        # new number of quotes, which sets the width of the solver's dual numbers.
        solution = Base.inferencebarrier(__minimize)(
            loss, grid0.rates, primal_quotes, something(optimizer, default_optimizer(spline)), something(solve_kwargs, (;));
            who, hint = __SPLINE_FIT_HINT
        )
        rates = convert(typeof(grid0.rates), solution)::typeof(grid0.rates)   # known to inference again
    end
    curve = Yield.ZeroRateCurve(rates, grid0.tenors, spline; extrapolation = primal_extrapolation)   # public result: validated (finite rates)
    return __implicit_knot_curve(curve, quotes, primal_quotes, extrapolation)
end

# The knot rates that reprice one cashflow at each knot. Every interpolation method passes through
# its knots, so each quote alone sets the rate at its maturity: `price = amount * exp(-rate * tenor)`.
# `nothing` for any other quotes, and where no rate solves that (a price of zero, or of the
# opposite sign to the amount; a maturity of zero). Also for a curve whose tenors are dual numbers,
# which a fit does not differentiate: the solver throws the error that says so.
function __zero_coupon_rates(grid, quotes)
    (; rates, tenors) = grid
    (length(quotes) == length(tenors) && all(q -> q.instrument isa FinanceCore.Cashflow, quotes)) || return nothing
    __ad_depth(eltype(tenors)) == 0 || return nothing
    R = eltype(rates)
    zs = similar(rates)
    for (i, q) in enumerate(sort(vec(quotes); by = maturity))
        df = convert(R, q.price) / convert(R, q.instrument.amount)
        # the time at which the curve prices the quote
        at_knot = Yield.__knot_time(maturity(q), tenors[i]) == tenors[i] > 0
        (at_knot && 0 < df < Inf) || return nothing
        zs[i] = (0 - log(df)) / tenors[i]   # `-log(1.0)` would be a rate of -0.0
    end
    return zs
end

# FX.Forwards with a spline placeholder or a knot curve as the foreign curve: given spot, the
# domestic curve, and market quotes, each quote reduces to an equivalent quote on the
# base-currency discount curve — closed-form implied zero-coupon quotes for outright
# forwards (DF_f(t) = (K·DF_d(t) + price)/spot, see `FX.implied_zcb_quotes`) and par
# cashflow strips for basis swaps (see `FX.ParBasisSwap`) — so curve construction
# reduces to fitting the spline through those quotes; no optimizer runs over the FX
# model itself, and one quote set may mix both instrument types. The two dispatch
# methods are deliberately separate (not a `Union`) so neither is ambiguous against the
# generic optic-based `fit(mod0, quotes, ::Fit.Loss)`. Keywords (`optimizer`, `solve_kwargs`,
# `extrapolation`) go to the foreign-curve fit unchanged.
function __fit_fx_via_implied(mod0, quotes, method; kwargs...)
    implied = map(q -> FX.__implied_foreign_quote(mod0, q), quotes)
    return @set mod0.foreign = fit(mod0.foreign, implied, method; kwargs...)
end
fit(mod0::FX.Forwards{P, S, D, F}, quotes, method::Fit.Bootstrap; kwargs...) where {P, S, D, F <: Spline.SplineCurve} = __fit_fx_via_implied(mod0, quotes, method; kwargs...)
fit(mod0::FX.Forwards{P, S, D, F}, quotes, method::Fit.Loss; kwargs...) where {P, S, D, F <: Union{Spline.SplineCurve, Yield.AbstractInterpolatedZeroCurve}} =
    __fit_fx_via_implied(mod0, quotes, method; kwargs...)

# Appending a knot must preserve every earlier segment, not merely the earlier
# knot values. In particular, "local" smooth splines need not have this property.
__supports_bootstrap(::Spline.SplineCurve) = false
__supports_bootstrap(::Spline.ConstantForward) = true
__supports_bootstrap(s::Union{Spline.PolynomialSpline, Spline.BSpline}) = s.order == 1

# The interpolation of a bootstrap's curves (`Yield.__interpolation`). Bootstrapped interpolants
# are linear (`__supports_bootstrap`), and no grid size reduces a linear interpolation, so it is
# the same for every step and for the returned curve. A polynomial spline's is stated here, not
# read from its runtime `order`: the curves' type is then known when the fit is compiled.
__bootstrap_interpolation(mod0::Spline.SplineCurve, n) = Yield.__interpolation(mod0, n)
__bootstrap_interpolation(::Spline.PolynomialSpline, n) = Val(1)

__bootstrap_alternative(::Spline.SplineCurve) = "fit this strategy across all quotes with Fit.Loss(x -> x^2)"
__bootstrap_alternative(::Spline.MonotoneConvex) = "fit a monotone convex curve to all quotes with fit(Spline.MonotoneConvex(), quotes)"

function fit(
        mod0::T, quotes, method::Fit.Bootstrap;
        extrapolation = :flat_forward
    ) where {T <: Spline.SplineCurve}
    __supports_bootstrap(mod0) || throw(
        ArgumentError(
            "Fit.Bootstrap does not support $mod0: adding a knot would change earlier " *
                "curve segments and reprice earlier quotes. Use Spline.Linear(), Spline.ConstantForward(), or " *
                __bootstrap_alternative(mod0) * "."
        )
    )
    # The solve runs on primal quotes; dual numbers in the quotes or the extrapolation policy
    # are propagated afterwards by the implicit function theorem (see `__implicit_knot_curve`).
    quotes, primal_quotes = __calibration_quotes(quotes)
    primal_extrapolation = __primal_extrapolation(extrapolation)
    order = sortperm(primal_quotes; by = maturity)
    quotes, primal_quotes = quotes[order], primal_quotes[order]
    n = length(primal_quotes)
    times = [float(maturity(q)) for q in primal_quotes]
    # A quote maturing at t = 0 does not depend on the knot rate there, so the solve would
    # return its seed. The other grid rules (a quote at all, finite and distinct maturities)
    # are `KnotGrid`'s: the returned curve's knots are exactly the quote maturities, validated
    # once, up front, with the same errors as direct construction.
    all(>(0), times) || throw(ArgumentError("bootstrap quote maturities must be positive; got $times"))
    who = "fit($(mod0), Bootstrap)"
    grid0 = Yield.KnotGrid(zeros(n), times, mod0; who)
    # Every step builds its trial curve through the full grid's interpolation, and so does the
    # returned curve: `ZeroRateCurve(zs, times, mod0; extrapolation)`, with one inferable type.
    interpolation = __bootstrap_interpolation(mod0, n)
    zs, scales = __bootstrap_knots(mod0, interpolation, primal_quotes, times, primal_extrapolation, who)
    curve = Yield.__build_public(
        mod0, Yield.KnotGrid(zs, times, mod0; who = "ZeroRateCurve"), interpolation; extrapolation = primal_extrapolation
    )
    # Every quote's cashflows must end at its maturity for later knots to leave
    # it priced. Check the returned curve so a contract that pays beyond its
    # maturity cannot drift silently.
    for (q, scale) in zip(primal_quotes, scales)
        residual = present_value(curve, q.instrument) - q.price
        abs(residual) <= 1.0e-8 * scale || throw(
            ArgumentError(
                "bootstrap could not reprice the quote maturing at $(maturity(q)) " *
                    "(residual $residual); its cashflows may extend beyond its maturity"
            )
        )
    end
    return __implicit_knot_curve(curve, quotes, primal_quotes, extrapolation)
end

# The bootstrap's knot rates, solved in maturity order, and each quote's residual scale. A function
# barrier on the resolved `interpolation`, so that every step's trial curve has one concrete type.
function __bootstrap_knots(mod0, interpolation, primal_quotes, times, primal_extrapolation, who)
    n = length(primal_quotes)
    zs = zeros(n)
    scales = zeros(n)
    for i in eachindex(primal_quotes)
        q = primal_quotes[i]
        # The i-th continuous zero rate is the only unknown — earlier knots are
        # already solved — so each step is a scalar root-find (exact repricing)
        # rather than an optimizer pass that rebuilds the interpolant per
        # AD-traced evaluation. The trial curve is the returned curve truncated at
        # this knot, and (for local interpolants) later knots leave it unchanged up
        # to this maturity, so the final curve reprices every quote to root precision.
        f = __PrimalResidual(
            function (z)
                zs[i] = z
                c = __trial_curve(mod0, interpolation, zs[1:i], times[1:i], primal_extrapolation)
                return present_value(c, q.instrument) - q.price
            end, who, __SPLINE_FIT_HINT
        )
        seed = i == 1 ? 0.0 : zs[i - 1] # seed with the previous zero rate
        # Solve the residual relative to the quote's size (its price, or its value at the seed
        # for a zero-price quote), so the root's precision does not depend on its notional.
        s = max(abs(q.price), abs(f(seed) + q.price))
        scales[i] = iszero(s) ? one(s) : s
        g(z) = f(z) / scales[i]
        # a generous continuous-zero-rate range for the bracketed fallback
        zs[i] = __solve_primal_root(g, seed, (-1.0, 1.0))
    end
    return zs, scales
end

function fit(mod0::Yield.SmithWilson, quotes)
    quotes = collect(quotes)
    cm, ts = cashflows_timepoints(quotes)
    prices = [q.price for q in quotes]

    return Yield.SmithWilson(ts, cm, prices; ufr = mod0.ufr, α = mod0.α)

end
