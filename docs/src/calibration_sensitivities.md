# Sensitivities Through Calibration

A fitted curve is a function of the market quotes it was fitted to. Two questions follow:

- how does a valuation change when the **quotes** change (differentiate through `fit`); and
- what quote does a curve **imply**, and how does it change when the curve changes
  ([`implied_quote`](@ref FinanceModels.Yield.implied_quote)).

Both are answered with [ForwardDiff.jl](https://github.com/JuliaDiff/ForwardDiff.jl), and both
give exact first-order derivatives. Solved calibrations take them from the implicit function
theorem at the solution, not from the solver's iterations, and their values are the primal
calculation, bitwise. A Smith–Wilson fit is a closed form and is differentiated directly (see the
table below).

!!! note "The implicit function theorem, in actuarial terms"
    A bond's yield to maturity is defined implicitly. It is the rate `y` at which the present
    value equals the price: `PV(y) = P`. To see how the yield moves when the price moves, you
    don't rerun the root-finder. Differentiate both sides at the solution, `PV′(y) dy = dP`, so
    `dy/dP = 1 / PV′(y) = −1 / (P × modified duration)`. That is the implicit function theorem:
    the slope of a solved quantity comes from the slopes of the equation it solves, evaluated at
    the answer.

    A curve fit works the same way, with many quotes at once. The fitted knot rates are whatever
    makes every quote reprice. Differentiating "every quote reprices" at the fitted curve gives
    one linear system. Its matrix says how each quote's value responds to each knot rate: a
    duration-like matrix with one row per quote. FinanceModels solves that system once, so:

    - the sensitivities are exact for the fitted curve;
    - they cost one extra linear solve, not one refit per bumped quote;
    - they don't depend on how many iterations the optimizer took, or on a bump size.

    It is also why `fit` refuses to differentiate when that matrix is singular, or when the curve
    sits on a kink of its interpolation: the theorem needs the knot rates to respond smoothly,
    and in only one way, to the quotes.

## The contract at a glance

- **First order only through solves.** Implicit derivatives through spline/FX `fit`, `implied_quote`, and
  `quote_shift` are exact first derivatives. Nested dual numbers (a Hessian, or convexity through these implicit solves) throw.
  The closed-form Smith–Wilson fit is separate, as described below.
  `reconstruct` solves nothing: a curve rebuilt from dual knot rates has derivatives of any
  order, except at an interpolation kink, where nested dual numbers throw.
- **With respect to what you differentiate.** Differentiating through `fit` gives risk to the
  quotes passed to it, refitted with that construction. It is risk to the original calibration
  only when those quotes and that construction reproduce the curve. Quotes implied from a fitted
  curve in another family (for example `implied_quote` at the curve's knots) are a synthetic
  family. Risk to them equals risk to the market quotes only when the curve was fitted to that
  family at those tenors. Differentiating `quote_shift` at a zero shock gives local quote risk on
  a given curve, with no refit (see [Quote shifts and quote risk](@ref quote-shift-risk)).
- **What is differentiated.** Bootstrap and loss fits differentiate the repricing equations, so
  the fit must reprice its quotes. Bootstrap does; a loss fit is accepted only when one Newton
  correction of its knot rates is at most `1e-6` in every component (see "Accuracy" below).
  `Fit.LeastSquares()` differentiates the optimality condition of its minimum instead, with any
  number of quotes and for any model it fits.
- **Kinks.** Linear, quadratic, cubic, and B-spline interpolation are differentiable in their knot rates at fixed tenors. This does not imply smoothness in tenor at the knots.
  At a kink of `Spline.MonotoneConvex()` (a flat stretch of the curve, or two equal adjacent
  forwards), each partial is the centered response to a bump in its own direction. **On a flat
  stretch these responses need not add up to the response to a parallel shift, so they do not
  aggregate like a gradient.** `Spline.PCHIP()`, `Spline.Akima()`, and fits that sit on a kink
  throw. See [Kinks](@ref calibration-kinks).

## Differentiating through `fit`

Pass dual numbers in the quotes and the fitted curve carries their derivatives:

```julia
using FinanceModels, ForwardDiff

tenors = [1.0, 2.0, 3.0, 5.0, 10.0]
rates = [0.03, 0.032, 0.035, 0.037, 0.04]
liability = Cashflow.([4.0, 4.0, 4.0, 4.0, 104.0], [1.0, 2.0, 3.0, 4.0, 5.0])

value(r) = pv(fit(Spline.Linear(), OISYield.(r, tenors), Fit.Bootstrap()), liability)

value(rates)                          # the valuation
ForwardDiff.gradient(value, rates)    # its sensitivity to each quoted OIS rate
```

The gradient is the change in value per unit change in each quoted rate, with every other quote
held fixed and the curve refitted. The same works for a loss fit with any interpolation method
(`fit(Spline.MonotoneConvex(), quotes)`, `fit(Spline.Cubic(), quotes)`, …), for pipelines that
build several curves, and for `FX.Forwards` fitted with a spline foreign curve (spot, the
domestic curve, and the quotes may all carry dual numbers). The shape-preserving interpolations
have kinks where no derivative exists; see [Kinks](@ref calibration-kinks) below.

### How it works

A spline fit places one knot at each quote maturity, so the fitted knot rates `z` solve the
square repricing system

```math
R_i(z, p) = \operatorname{pv}(\text{curve}(z), \text{instrument}_i) - \text{price}_i = 0 .
```

`fit` solves it on primal copies of the quotes, then attaches
``\mathrm{d}z = -(\partial R/\partial z)^{-1} (\partial R/\partial p)\,\mathrm{d}p`` to the
knot rates. The Jacobian ``\partial R/\partial z`` is computed on primal values, and your dual
numbers enter only through one evaluation of ``R`` with ordinary arithmetic, so FinanceModels'
internal derivatives never mix with yours.

A least-squares fit (`Fit.LeastSquares`) need not reprice its quotes. Its parameters ``\theta``
(knot rates, or any other model's variables) satisfy the optimality condition

```math
g(\theta, p) = J^\mathsf{T} W e(\theta, p) = 0 ,
```

where ``e`` holds the pricing errors, ``J = \partial e/\partial\theta`` is their Jacobian and
``W`` the diagonal matrix of weights, so
``\mathrm{d}\theta = -H^{-1} (\partial g/\partial p)\,\mathrm{d}p`` with
``H = J^\mathsf{T} W J + \sum_i w_i e_i \nabla^2 e_i`` the Hessian of half the weighted sum of
squares. The second term, the residuals' curvature, does not vanish when the residuals do not;
without it the derivatives would be those of the Gauss–Newton approximation. Both derivatives of
``g`` are taken under FinanceModels' own tags: your dual numbers are rewritten under one of them
for the calculation and written back at the end, so they still never mix.

### What is supported

| Calibration | Differentiable | Notes |
|:------------|:---------------|:------|
| `fit(spline, quotes)` (`Fit.Loss`), every interpolation method | yes | the fit must reprice its quotes; see below |
| `fit(Spline.Linear(), quotes, Fit.Bootstrap())` | yes | exact to root-finder precision |
| `fit(FX.Forwards(pair, spot, domestic, spline), quotes, …)` | yes | through the foreign-curve quotes for outrights and par basis swaps |
| `fit(curve, quotes)`, refitting an existing knot curve | with one knot per quote | the spline fit on the curve's knots; another number of knots throws a `DimensionMismatch` |
| `fit(model, quotes, Fit.LeastSquares(; weights))`, a spline, a knot curve or a model with `variables` | yes, with any number of quotes | the optimality condition at a certified local minimum; also with respect to the weights |
| `fit(Yield.SmithWilson(…), quotes)` | quote prices and cashflow amounts (such as `Bond.Fixed` coupons) | differentiates the closed form directly; values match the primal fit to rounding, not bitwise |
| `fit(Yield.NelsonSiegel(), quotes)` and `fit(Yield.NelsonSiegelSvensson(), quotes)` | where the fit is a certified minimum | `Fit.LeastSquares(certify = false)`; a fit the certificate declines throws a `FitConvergenceError` when differentiated |
| other models (`Yield.Constant`, short-rate models), and these two, with `Fit.Loss` | no | `fit` throws an `ArgumentError`; use `Fit.LeastSquares()` |

Dual numbers may appear in quote prices, in the rates of `Bond.Fixed` and `Bond.Floating`, in
the amounts of `Cashflow`, `Composite`, and `FX.BasisSwapLeg` instruments (which covers
`ZCBPrice`, `ZCBYield`, `ParYield`, `CMTYield`, `OISYield`, `ParSwapYield`, and FX quotes), and
in a `Yield.FlatForwardAt` extrapolation forward.

### Accuracy

The derivative is exact for the exactly repricing curve. Bootstrap reprices to root-finder
precision, and a default spline fit to zero-coupon quotes computes their rates directly. Any
other loss fit stops at its optimizer's tolerance, and `fit` refuses to differentiate one
unless the largest absolute component of one Newton correction of its knot rates towards the
exact fit is at most `1e-6`. The correction is a local estimate of the fit's error, not a
guaranteed distance to the exact solution; like the conditioning check, it does not depend on
the quotes' notionals. To tighten a loss fit, pass solver settings through `fit`'s
`solve_kwargs`, for example `fit(Spline.MonotoneConvex(), quotes; solve_kwargs = (; g_tol = 1e-12))`.
A least-squares fit evaluates its implicit sensitivities with the Hessian at the fitted
parameters. It checks both the price move from the Newton correction and the change in the
pricing gradients across that correction. A nearly flat price can have a rapidly changing
sensitivity, even when two candidate fits reprice equally well. The solver refines such fits
using full Newton steps. Before returning derivatives, it checks whether price rounding could
erase the positive curvature of the objective. A fit can therefore reprice an instrument at a
turning point and still throw when asked for a two-sided sensitivity.

Refitting with bumped quotes and taking finite differences is a much noisier check: optimizer
noise of `1e-11` in the fitted rates becomes an error of order `1e-4` in a difference quotient.

### Errors

`fit` throws an `ArgumentError`, rather than return a curve with missing or wrong derivatives,
when:

- a quote maturity or cashflow time carries a dual number (derivatives with respect to maturities
  are not supported);
- the dual numbers are nested (second-order derivatives) or come from two different ForwardDiff
  calls;
- a dual number reaches the solve through data the fit does not differentiate: a contract type
  `fit` cannot strip, a model field it does not optimize, or any input of a fit the table marks
  "no". Each solve checks its parameters and its loss at every evaluation for ForwardDiff tags
  other than its own, so a dual number that reaches the loss only partway through the solve throws
  too. Overlapping fits, such as a fit inside another fit's loss, have distinct tags;
- a loss fit does not reprice its quotes (for example with a loss function whose minimum is not
  at zero residual);
- the quote prices do not determine the knot rates (a singular or ill-conditioned repricing
  Jacobian);
- the fitted curve lies on, or within the fit's precision of, a kink of its interpolation (for
  example, flat quotes fitted with `Spline.MonotoneConvex()`, `Spline.PCHIP()`, or
  `Spline.Akima()`).

Reverse-mode AD is not supported. Derivatives are first order only: second derivatives through
a fit (convexity with respect to the quotes) throw the nested-dual error above.

## [Kinks in shape-preserving interpolations](@id calibration-kinks)

`Spline.Linear()`, `Spline.Cubic()`, `Spline.Quadratic()`, and `Spline.BSpline(n)` are linear in
their knot rates, so their derivatives exist everywhere. `Spline.MonotoneConvex()`,
`Spline.PCHIP()`, and `Spline.Akima()` preserve shape by switching formula as the knots change,
so they are only piecewise smooth in their knot rates. The switches are special configurations
of the knot *values*, not of the tenors:

| Interpolation | Kinks |
|:--------------|:------|
| `Spline.MonotoneConvex()` | two adjacent discrete forwards equal (every flat stretch of the curve), for values between the first and the last knot interval; a node forward exactly at its positivity bound |
| `Spline.PCHIP()` | two adjacent knot rates equal (a flat segment) |
| `Spline.Akima()` | three or more knots on a straight line; a knot whose slope weight is exactly `1e-9` or `0.5e-9` of the largest, the two ends of the band where its slope changes over to a fallback |

Flat curves sit on a kink, and repeated or rounded quotes can put a fitted curve on one.
`Spline.MonotoneConvex()` has one exception: its first and last knot intervals do not switch
formula at equal forwards while the forwards at their ends are inside their positivity bounds.
A one-knot curve is therefore never on a kink, and a flat two-knot curve is not on one at any
rate other than 0%, where the positivity bounds collapse to zero and derivatives with respect to
the knot rates throw. Values in those two intervals of a longer curve have second derivatives at
equal forwards.
Away from a kink, every derivative on this page is exact. Close to one it is still exact, but a
bump of one basis point may cross the kink and move the value differently.

At a kink, the derivative depends on the direction of the bump:

- **`Spline.MonotoneConvex()`** reports, for each partial, the limit of a centered bump in that
  partial's direction (the average of the up and down derivatives). Where two adjacent forwards
  are equal on an otherwise sloped curve, this limit is linear in the direction, so single-knot
  sensitivities add up to the parallel one. On a flat stretch it is not: for a flat curve, the
  sensitivities to each knot need not sum to the sensitivity to a parallel shift. A parallel
  shift of a flat curve keeps it flat, and its derivative is exact. Second derivatives do not
  exist at a kink and throw, as does a node forward at its bound when a discrete forward is
  exactly zero (a 0% curve).
- **`Spline.PCHIP()`** and **`Spline.Akima()`** throw an `ArgumentError` when dual knot rates move
  a kink, since their implementation returns a one-sided value, `NaN`, or the derivative of a
  fallback formula there. A parallel shift of a flat PCHIP or Akima curve is fine.
- **`fit`** throws when the fitted curve lies on a kink, or within the fit's precision of one:
  the refitted curve has no derivative with respect to the quotes there.

For key-rate risk on any of these curves, shifts added on top of the curve (such as
ActuaryUtilities' `KeyRates`) are smooth: they do not re-interpolate the knots.

## Implied quotes

[`implied_quote`](@ref FinanceModels.Yield.implied_quote) inverts a quote constructor on a curve:
it returns the rate (or price) at which the quote reprices, as a number in the constructor's own
convention. Wrap it when that convention is known, for example
`Periodic(implied_quote(curve, OISYield, 7.0), 1)` for an annual OIS rate.

```julia
curve = fit(Spline.Linear(), OISYield.(rates, tenors), Fit.Bootstrap())

implied_quote(curve, OISYield, 7.0)                                   # 7-year OIS rate
implied_quote(curve, (r, t) -> ParYield(r, t; frequency = 2), 7.0)   # semiannual par yield
implied_quote.(curve, OISYield, tenors) ≈ rates                       # the curve's own quotes
```

Its derivatives with respect to the curve are exact, so for example a curve bumped with a dual
spread gives the sensitivity of a quote to that spread:

```julia
bumped(s) = curve + Yield.Constant(Continuous(s))
ForwardDiff.derivative(s -> implied_quote(bumped(s), OISYield, 7.0), 0.0)
```

`implied_quote` agrees with [`par`](@ref FinanceModels.Yield.par) for par yields:
`rate(par(curve, t; frequency = f)) ≈ implied_quote(curve, (r, T) -> ParYield(r, T; frequency = f), t)`.

## [Quote shifts and quote risk](@id quote-shift-risk)

[`quote_shift`](@ref FinanceModels.Yield.quote_shift) shifts a curve's quotes in one family at
given tenors and returns the curve plus continuous zero-rate hats that reprice them. Its
derivatives are exact first derivatives: each hat is solved by the implicit function theorem, and
the partials flow through the base curve's parameters and the rule's new quotes, also at a shock
whose value is zero. Nested dual numbers throw.

Its gradient at a zero shock is the curve's **quote key-rate risk**:

```julia
tenors = [1, 2, 3, 5, 7, 10, 20, 30]
par2(y, t) = ParYield(y, t; frequency = 2)
curve = fit(Spline.MonotoneConvex(), par2.([0.045, 0.042, 0.04, 0.039, 0.04, 0.042, 0.046, 0.045], tenors))
liability = Cashflow.(1.0, 1.0:0.5:25)

quote_risk = ForwardDiff.gradient(zeros(length(tenors))) do s
    shocked = quote_shift((q, t) -> q + s[findfirst(==(t), tenors)], curve, par2, tenors)
    pv(shocked, liability)
end
```

How it relates to other risks:

- **Zero key rates on the same hats.** The quotes depend on the hats through a lower-triangular
  Jacobian `J` (each quote moves only with the hats up to its tenor). With `K` the gradient with
  respect to the hats themselves, `quote_risk == J' \ K`, to rounding.
- **Differentiating through `fit`.** Refitting moves the curve as its construction dictates.
  For a `Spline.Linear()` bootstrap of the same family at the same tenors, the two agree for
  cashflows up to the last tenor: the refit moves the same hats. Beyond the last tenor they
  differ, because the fit's default `:flat_forward` extrapolation holds the forward rate flat
  and the hats hold the zero-rate bump flat. Other constructions redistribute the risk. For the
  `Spline.MonotoneConvex()` curve above, the 10- and 20-year buckets are −53.0 and −195.6 by
  refit, against −68.0 and −177.4 by `quote_shift`.
- **Bucket sums.** The sum of the buckets is the response to a parallel shift of every quote in
  the family's own units (here, semiannual par yield), not a parallel continuous-zero shift.

## Knot-rate sensitivities without refitting

To differentiate with respect to a fitted curve's own knot rates, rather than the quotes behind
them, rebuild the curve with dual rates using [`reconstruct`](@ref FinanceModels.Yield.reconstruct)
(see [Kinks](@ref calibration-kinks) for the shape-preserving interpolations). `knot_rates`
returns `Continuous` rates, so seed the gradient with their numbers:

```julia
z = rate.(knot_rates(curve))
ForwardDiff.gradient(z -> pv(reconstruct(curve; rates = z), liability), z)
```
