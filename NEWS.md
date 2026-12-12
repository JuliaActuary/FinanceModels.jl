# FinanceModels.jl release notes

## v7.7.0

### Blends of vectors of curves allocate less per query

A `Yield.Blend` built from vectors of curves and weights, rather than tuples, allocated vectors on
every query: one for the terms of each weighted sum, and in discount-factor space four more, for
the weights, the log-discounts, the shares and their signs. A weighted sum over vectors is now a
loop, and the discount-factor terms are read where they are used, so the curves' log-discounts are
the one vector a query still allocates. With eight flat curves and number weights:

- in zero-rate and forward-rate space, a query no longer allocates, and a discount factor takes
  7 ns where it took 23 ns;
- in discount-factor space, a query allocates twice where it allocated 10 or 12 times, and a
  discount factor takes 99 ns where it took 119 ns (with two curves, 38 ns where it took 63 ns).

Blends of tuples are unchanged. The terms are added left to right, as `sum` added fewer than 16
numbers, so blends of up to 15 curves give the same values to the bit. With 16 or more curves,
`sum` had added them in another order, and a value can now differ in its last bits (by up to 3.7
times `eps()` relatively, in our tests of 16 and 40 curves).

## v7.6.0

### `par` on whole coupon periods is computed directly

`par(curve, time; frequency)` built the cashflows of the par-priced bond and solved for their
internal rate of return. When `time` is a whole number of coupon periods, or within the first
period, that rate is the bond's level coupon, `(1 - DF(T)) / Σᵢ DF(tᵢ)` per period, and `par` now
returns it without the root search or the two cashflow vectors. A 2-year semiannual par yield on a
Svensson curve takes 0.16 μs where it took 0.24 μs, a 30-year one 0.80 μs where it took 1.48 μs,
and neither allocates.

Values move by the root search's tolerance, at most 5e-15 over 770 combinations of curve,
frequency and maturity: `par(Yield.Constant(0.04), 4; frequency = 1)` is
`Periodic(0.04000000000000001, 1)`, where it was `Periodic(0.040000000000000036, 1)`. A maturity
with a short first stub (`par(curve, 2.3)`) still needs the root search, and its values are
unchanged.

### Least-squares fits allocate less

Each accepted step of a `Fit.LeastSquares` search solved for the undamped Gauss–Newton step with
`qr(J, ColumnNorm()) \ f`, and on a 12 × 6 Jacobian that solve allocated 51 KiB each time, most of
it LAPACK workspace. It is now one call of LAPACK's `gelsy!`, the same pivoted complete orthogonal
factorization at the same rank tolerance, which allocates 3 KiB. The two solves agree to rounding,
and the eight fits compared (Nelson–Siegel, Svensson and spline fits of several kinds of quote)
returned identical models.

A default Svensson fit of twelve zero-coupon quotes allocates 6.9 MiB where it allocated 60 MiB,
one of twelve constant-maturity yields 7.5 MiB where it allocated 71 MiB, and a Nelson–Siegel fit
0.7 MiB where it allocated 7 MiB. With less garbage to collect the fits are faster: the median time
of those Svensson fits went from 8.0 to 5.1 ms and from 27 to 24 ms.

### Smith–Wilson fits of coupon quotes assemble their cashflow matrix faster

`fit(Yield.SmithWilson(…), quotes)` first lays the quotes' cashflows out as a matrix
(`FinanceModels.cashflows_timepoints`). The compiler infers `collect` of a coupon bond only as one
of two vector types (the other is that of a bond without cashflows), so it did not know the type
of the quotes' collected cashflows, and every cashflow in that step was handled through run-time
dispatch. The matrix is now assembled behind a function call that knows the cashflows' type. For
twelve par-yield quotes out to 30 years that step takes 6.4 μs and 125 allocations, where it took
30.6 μs and 1,492, and the whole fit takes 35 μs, where it took 61 μs. Zero-coupon quotes, whose
cashflows' type the compiler already knew, gain little. The values are unchanged; the payment
times can have a narrower element type than before (a `Vector{Real}` where it was a `Vector{Any}`,
for quotes whose payment times are of different number types, such as an integer-maturity
zero-coupon quote beside a par quote).

### `Yield.SmithWilson`: faster discount factors, and vectors the curve owns

A Smith–Wilson discount factor is `exp(-ufr·t)·(1 + Σᵢ H(uᵢ, t)·qbᵢ)`, and the kernel `H` took an
`exp` and a `sinh` for every knot on every call. The curve now stores, per knot, the three parts of
`H(uᵢ, t)` that do not depend on `t`, so a discount factor takes one `exp` and one `sinh` however
many knots there are. It performs the kernel's operations in the kernel's order, so the values are
the previous ones to the bit where the curve and the time have the same number type. (A `Float32`
curve read at a `Float64` time now computes its knot terms in `Float32`.)

| Knots | `discount(curve, t)` | Present value of 100 cashflows |
|---|---|---|
| 5 | 27 ns → 10 ns | 2.8 μs → 1.1 μs |
| 20 | 92 ns → 15 ns | 10.3 μs → 1.7 μs |
| 60 | 275 ns → 34 ns | 28.3 μs → 3.5 μs |

`zero`, `forward` and `discount(curve, from, to)` use the same sum. A fit takes as long as before.

**The curve owns `u` and `qb`.** Because it stores terms computed from `u`, the constructor
copies both vectors, and `curve.u` and `curve.qb` are read-only views of the copies (as the knot
vectors of the spline curves are):

- Writing to the vector that was passed in no longer changes the curve, and `curve.qb[1] = x`
  throws a `CanonicalIndexError`. To change a curve, rebuild it: with the constructor, or with
  `Accessors.@set curve.α = 0.2` or `@set curve.qb[1] = 0.5`, which compute the stored terms again.
- `typeof(curve)` has a fifth parameter, the type of the stored terms, and its vector parameters
  are `FinanceModels.ReadOnlyVector`s. `curve.u == u` and `curve.qb == qb` hold as before.
- Two curves are equal (`==`, `isequal`, and so `hash`) when their `u`, `qb`, `ufr` and `α` are.
  They were equal only when they shared the same `u` and `qb` vectors, which a copy no longer does.
- A curve prints as its constructor call: `Yield.SmithWilson([5.0, 7.0], [2.3, -1.2]; ufr = 0.03,
  α = 0.1)`.

The EIOPA curves (`EIOPA.calculate`, `EIOPA.publication`) do not use this type and are unchanged.

### Discount-factor blends: faster discount factors, zero rates and forwards

A `Yield.Blend` in `Yield.DiscountFactors()` space computed the mixture's discount factor and its
log-discount together on every query and returned one of them. `discount` now computes only the
discount factor, and `zero`, `forward` and the log-discount only the logarithm, from the same
shares and reference curve; `discount(blend, from, to)` computes the logarithms only where a
discount factor is not a normal float. The values are bit-for-bit the previous ones.

For a blend of a Nelson–Siegel–Svensson curve and a constant rate (and, in the second row, a
linear spline) with number weights:

| Curves | `discount(b, t)` | `zero(b, t)` | forward | `discount(b, from, to)` | Present value of 60 cashflows |
|---|---|---|---|---|---|
| 2 | 82 → 24 ns | 81 → 33 ns | 103 → 78 ns | 137 → 42 ns | 3.3 → 1.8 μs |
| 3 | 79 → 37 ns | 80 → 47 ns | 190 → 163 ns | 197 → 78 ns | 4.3 → 2.3 μs |

## v7.5.0

### Nelson–Siegel and Svensson fits search from several starts

`fit(Yield.NelsonSiegelSvensson(), quotes)` and `fit(Yield.NelsonSiegel(), quotes)` returned a
poor fit for most quotes. The sum of squared pricing errors has several valleys in the decay
times, and the one bounded quasi-Newton search of the default loss fit ended in the valley
nearest the default model, or short of its floor. In 40 Svensson curves priced at twelve
maturities and refitted from the default model, with 5 bp of noise in the yields, the fit was more
than 1 bp of price (root mean square) worse than the best fit found in 21 (worst: 10 bp); in 40
Nelson–Siegel curves priced exactly, in 14. The fits now miss by more than 1 bp in 1 of the 40
Svensson cases (by 1.4 bp) and in none of the Nelson–Siegel ones.

**Fitted parameters change.** Without a method, `fit` of these two models is now
`fit(model, quotes, Fit.LeastSquares(certify = false))`:

- **Several starts.** The search starts from the given model and from a spread of decay times:
  for Svensson, each pair `τ₁ < τ₂` of 0.3, 0.7, 1.5, 3, 6, 12 and 25 years; for Nelson–Siegel,
  0.5, 2 and 8 years. Each start gets `maxiters` (200) Levenberg–Marquardt iterations, and the one
  that ends lowest goes on for up to ten times as many. A Svensson fit of twelve zero-coupon
  quotes takes about 20 ms, a Nelson–Siegel fit under 1 ms.
- **`starts`.** The new keyword gives the models to search from, and
  `FinanceModels.default_starts(model, variables)` (public) is its default; define a method to give
  your own model several starts. `starts = (model,)` searches from the given model only. A daily
  refit that should stay near the previous day's curve is `fit(yesterday, quotes; starts =
  (yesterday,))`: the full set of starts can move to another valley for a small gain in fit.
  `starts` applies to every `Fit.LeastSquares` fit of a model with `variables`, and so
  `fit(Yield.NelsonSiegelSvensson(), quotes, Fit.LeastSquares())` searches from the same starts.
- **`Fit.LeastSquares(certify = false)`.** The new option returns the certified minimum where there
  is one (the model `Fit.LeastSquares()` returns), and otherwise the model where the search
  stopped, when that stands on the search's own evidence. A Svensson fit to noisy quotes is often
  one the certificate declines: a coefficient on the end of its interval, or two humps that the
  quotes determine only together (the ECB's published curve of 2019-11-11, with decay times of
  2.44 and 2.54 years, is one). Such a model is the best price fit found. Its parameters, and its
  rates beyond the quoted maturities, are not settled by the quotes: in the noisy Svensson panel
  above, 21 of 40 fits had a coefficient on the end of its interval (23 before this change), and
  the 50-year zero rate differed from the 30-year quote's yield by a median of 121 bp (57 bp
  before). Six parameters fitted to twelve noisy quotes follow the noise, the more closely the
  better the search; fix a decay time in `variables`, or use Nelson–Siegel, where the rates
  beyond the quotes matter. A search that ran out of
  iterations, a variable on an end of its interval that the fit would move back inside, an end
  where the model has no prices, and a point where the sum of squares curves downward all throw a
  `FitConvergenceError`.
- **Quotes that do not determine a variable** (a flat curve, whose decay times do nothing; fewer
  quotes than variables) give a curve that reprices them, as the loss fit did.
  `Fit.LeastSquares()` throws for them, as before.
- **Derivatives.** A default fit of these two models can now be differentiated with ForwardDiff
  where it is a certified minimum (it threw an `ArgumentError` before). Where the certificate
  declines, the differentiated call throws a `FitConvergenceError` with the certificate's reason.
- **The loss fit remains.** Passing `optimizer` or `solve_kwargs`, or `Fit.Loss(x -> x^2)` as the
  method, selects the loss fit as before, with the same results. `Yield.CairnsPritchard` and every
  other model keep their defaults.

### Nelson–Siegel and Svensson fits compile ahead of time

`fit(Yield.NelsonSiegel(), quotes)` and `fit(Yield.NelsonSiegelSvensson(), quotes)` on zero-coupon
quotes (`ZCBYield`, `ZCBPrice`) can be compiled by a compiler without a runtime. WasmCodegen.jl
compiles the two fits to a 487 KB WebAssembly module; in Node 25 a Nelson–Siegel fit of twelve
quotes takes 0.3 ms and a Svensson fit 10 ms, and over 48 edits of the quotes the module's fits
agree with native Julia's to 1e-14 for Nelson–Siegel, to 3e-15 for the Svensson fits that are
certified minima (39 of the 48), and to 6e-10 in a fitted zero rate for those that are not: a search
that stops where the sum of squares has gone flat stops at a slightly different point under another
arithmetic library. What changed (fits are the same, but for the last item):

- **The variables' description.** A `Fit.LeastSquares` fit built its parameters through
  AccessibleModels, whose description of them is not known to the compiler. When each of
  `variables` is a field of the model (or of a field of it) and an interval, as every
  `default_variables` is, the fit now sets the fields itself. Other `variables` (an optic that
  addresses several values, a distribution) go through AccessibleModels as before. The two give
  the same fit to the last bit.
- **The chunk size** of the solve's dual numbers comes from the number of variables, where it was
  read from the length of a vector.
- **The owner number.** A solve leases a number that keeps its dual numbers apart from those of a
  solve it overlaps with, and dispatches on it at run time. A Nelson–Siegel or Svensson fit in
  Float64 to Float64 zero-coupon quotes without weights takes the number 0 with no lease: no dual
  number can reach it and nothing inside it can start another solve. Fits to other contracts keep
  the lease, and so are not compiled ahead of time.
- **The condition number** of the certificate's Hessian solves the factor against the identity
  where it called `inv` on it (LAPACK's `potri`, which WasmCodegen's runtime does not have). A
  condition number within rounding of the limit of `1e10` can fall on the other side of it.

`juliac --trim=safe` still cannot compile a program that loads FinanceModels (see v7.4.1).

## v7.4.1

### Bootstrap fits compile ahead of time, and return one curve type

`fit(spline, quotes, Fit.Bootstrap())` could not be compiled by a compiler without a runtime, such
as WasmCodegen.jl's for WebAssembly, which accepts what `juliac --trim=safe` accepts. Three things
in the fit stopped it:

- **The curve's type depended on a runtime value.** A polynomial spline keeps its order in a
  field, so the bootstrap's trial curves and its result were inferred as a union of the linear,
  quadratic and cubic curve types, and each step's root search was a call resolved at run time.
  A bootstrapped interpolation is always linear, so the fit now states it. The result of a
  bootstrap is inferred as one concrete type for `Spline.Linear()`, `Spline.BSpline(1)` and
  `Spline.ConstantForward()`; the curve itself is unchanged.
- **The fit printed its spline with the default `show`** into the label of its error messages,
  on every call. The default reads a struct's fields by reflection, which such a compiler rejects.
  The spline descriptors now have their own `show` methods (next section).
- **A vector was splatted into a tuple** beside another tuple, where the fit looks for dual numbers
  in its residuals and its extrapolation policy. `juliac` compiles that; WasmCodegen does not,
  since the tuple's length is known only at run time. The fit now iterates the two. Results and
  derivatives are identical.

The verifier that `juliac --trim=safe` runs, with WasmCodegen's patches, reports no errors for
`fit(Spline.Linear(), quotes, Fit.Bootstrap())` on Julia 1.13.4 with Roots 3 (FinanceCore 3.1.0
or later allows it; Roots 2's solvers cannot be compiled this way). `juliac --trim=safe` itself
does not yet compile a program that loads FinanceModels: see the limits below.

- **Still not compiled:** fits that use an optimizer (`Fit.Loss`, `Fit.LeastSquares`, and so a
  `fit` without a method).
- **`juliac` itself.** On Julia 1.13.4 it rejects two more things in the bootstrap than the
  verifier with WasmCodegen's patches does. Error messages that print a vector or the `repr` of a
  `Symbol` reach Base methods it cannot compile. And loading FinanceModels loads the Distributed
  standard library (through Transducers and SciMLBase), whose initialization it cannot compile
  either: a program that only loads Distributed fails the same way.

### Spline descriptors print their construction call

`Spline.Linear()` now prints as `Spline.PolynomialSpline(1)`, where it printed as
`FinanceModels.Spline.PolynomialSpline(1)`, and likewise `Spline.BSpline(2)`,
`Spline.ConstantForward()`, `Spline.PCHIP()`, `Spline.Akima()` and `Spline.MonotoneConvex()`.
The text is the call through the exported `Spline` module, as `FX.Pair` and
`Yield.FlatForwardAt` print theirs. It appears wherever a descriptor is printed: by itself, in a
curve's construction call (`ZeroRateCurve([0.02, 0.03], [1.0, 2.0], Spline.PolynomialSpline(1);
extrapolation = :flat_forward)`), and in error messages. Code that compares this text needs the
shorter form; the text evaluates where `Spline` is in scope, as after `using FinanceModels`.

## v7.4.0

This release adds `quote_shift`, which shifts quoted rates without a refit, and the `EIOPA` module
for Solvency II risk-free curves. Zero-native curves take their limits at infinity from the curve
tail, and `implied_quote` and the `Spline.Akima()` kink guard have fixes. FinanceModels now
requires DataInterpolations 10.1.5, PrecompileTools 1.2.1 and Roots 2.2.7 or later.

### Quote shifts: `quote_shift`

`quote_shift(rule, curve, family, tenors)` shifts quoted rates the way `curve + (z, t) -> …`
shifts zero rates. It shifts par yields, CMT and OIS rates, swap rates or zero-coupon prices,
with no refit. `rule(q, t)` receives each tenor's quote from `implied_quote` and returns the new
quote. The result is a `CompositeYield`: the curve plus continuous zero-rate hats at the tenors
(`ZeroRateCurve(bumps, tenors, Spline.Linear(); extrapolation = :flat_zero)`), solved one tenor
at a time so that every shifted quote reprices.

```julia
up = quote_shift(curve, (y, t) -> ParYield(y, t; frequency = 2), [1, 2, 3, 5, 7, 10, 20, 30]) do q, t
    q + 0.01   # every quoted par yield +100bp
end
```

- **What is exact.** Each shifted quote reprices on the result, by `pv` of its instrument, within
  `sqrt(eps)` of the quote's size, or the call throws. That holds at the tenors only: between
  them quotes move approximately, and forwards jump at the tenors.
- **Derivatives.** First-order ForwardDiff derivatives are exact, through the base curve and the
  new quotes, so the gradient at a zero shock is quote key-rate risk. Nested dual numbers throw,
  and so does a payment date that depends on a differentiated quantity.
- **Accepted quotes.** Each quote must pay only up to its own tenor, every payment taken on its
  own, and must have a price its bump can reach. Its value must respond to its bump: payments
  that offset one another beyond the precision of the valuation, or that all fall just after
  the previous tenor, would leave the bump to rounding. Every standard family
  qualifies, including at negative rates, and a quote's instrument may be a portfolio of
  fixed-cashflow contracts. Others throw an `ArgumentError` naming the tenor and the failed
  condition.

See "Quote shifts" in the models guide and "Quote shifts and quote risk" in Calibration
sensitivities.

FinanceModels now requires Roots 2.2.7 or later. The old floor, 2.0.2, was allowed only because it
predates Roots' ForwardDiff extension; no release between the two can be installed with
ForwardDiff 1.

### Zero-native curve limits at infinity

- `discount` and the log-discount of zero-native curves (`Constant`, Nelson–Siegel/Svensson,
  Cairns–Pritchard and yield shifts) at `t = Inf` take their limit from the curve tail. Finite-time
  values are unchanged, with two corrections to `Constant`, which now shares this path: an
  unsigned-integer rate discounts correctly (it was negated before it was converted), and at
  exactly `t = 0` the factor is 1 also for a non-finite rate. Derivatives of `discount(curve, Inf)`
  with respect to the curve's parameters are zero where the limit is 0 or Inf, rather than NaN,
  and throw where a zero limiting rate carries partials. Intervals ending at infinity have zero
  derivatives where the limit is 0.
- Nelson–Siegel, Svensson and Cairns–Pritchard curves have their tail in closed form. With a zero
  level (`β₀` or `b₀`) the discount factor at infinity is its finite limit, with its parameter
  sensitivities, where it was NaN: `exp(-τ₁(β₁ + β₂))` for Nelson–Siegel,
  `exp(-τ₁(β₁ + β₂) - τ₂β₃)` for Svensson and 1 for Cairns–Pritchard. A composite that cancels
  the level (`ns - ns`) keeps that limit.
- The instantaneous forward at infinity is the limiting zero rate with its parameter sensitivities,
  also for Cairns–Pritchard and shifted curves, where it was NaN.
- A limit at infinity that the tail does not determine is NaN in its parameter derivatives as well
  as its value, for these curves and composites of them, under ForwardDiff's default settings; the
  derivative could read as zero before. Two cases still read as zero, as before: a parameter held
  only by the tenor-varying weights of a `Blend`, and a parameter that a shift's rule drops at the
  endpoint (a rule that skips its bump where a tenor weight is zero).
- A yield shift's limits at infinity come from its rule evaluated there. That is the limit for a
  rule whose value along the curve, `rule(zero(base, t), t)`, tends to its value at the endpoint,
  with a forward that settles there; a threshold exactly at the limiting rate, a shift that keeps
  oscillating, or a rule built from a quantity that jumps at the endpoint is not detected: the
  endpoint value is returned whether or not it is the limit.
- Derivatives of intervals that end at infinity where the discount factor diverges, and of the
  empty interval `discount(curve, Inf, Inf)` at a zero limiting rate, are tracked in #381.

### EIOPA risk-free curves, volatility adjustment and rate shocks

The new `EIOPA` module builds the Solvency II risk-free term structures that apply from
30 January 2027: the basic curve, the volatility-adjusted (VA) curve, and the upward and downward
interest-rate shocks. It follows EIOPA's technical documentation of May 2026 (EIOPA-BoS-26/198)
and Delegated Regulation (EU) 2026/269. The caller supplies the market observations or published
rates, the ultimate forward rate and the spreads; the module does not fetch data. See "EIOPA
Risk-free Curves" in the guide.

- **Inputs.** `EIOPA.RFRInputs` holds selected swap or government-bond observations, the first
  smoothing point (FSP), the last-liquid-forward-rate (LLFR) weights, the ultimate forward rate
  (UFR) and the convergence parameter. `EIOPA.PublishedRFR` starts from published annual basic
  rates and the official controls instead. `EIOPA.VAInputs` holds the risk-corrected spreads and
  one source for the credit spread sensitivity ratio (CSSR).
- **Two calculations.** `EIOPA.calculate` returns full-precision curves and supports first-order
  ForwardDiff derivatives. `EIOPA.publication` reproduces the staged rounding of EIOPA's
  demonstration workbook and rejects dual numbers. The tests reproduce the workbook of
  19 May 2026: seven curves at every annual maturity to year 150, and its full-precision
  intermediate values.
- **Shocks.** `EIOPA.ShockParameters()` holds the standard-formula table of Articles 166 and 167,
  and accepts custom parameters. Shocks need `RFRInputs`: a published basic curve does not
  determine the stressed LLFRs, so `PublishedRFR` with shock parameters throws.
- **Asset revaluation.** `EIOPA.asset_spread_shock(curve, shift::Rate)` applies the parallel spread
  increase at all maturities in the compounding of `shift`. It takes no plain number:
  `Continuous(log1p(v))` multiplies annual-effective factors by `1 + v`, and `Periodic(v, 1)` adds
  `v` to the annual-effective zero rate. `EIOPA.cssr` gives the statutory ratio from asset and
  liability sensitivities.
- **One interpretation to know.** Under the undertaking-specific adjustment, the notional VA uses
  the unadjusted currency spread, as the demonstration workbook does; the technical documentation
  does not settle that step.

Two curve types support the module and can be used on their own:

- `Spline.ConstantForward()` interpolates log discount factors linearly, so forwards are constant
  between knots. `ZeroRateCurve(rates, tenors, Spline.ConstantForward())` returns a
  `Yield.ConstantForward`, and `fit(Spline.ConstantForward(), quotes, Fit.Bootstrap())` bootstraps
  one.
- `Yield.ExponentialForward(base; start, initial_forward, ufr, α)` keeps `base` up to `start` and
  lets the instantaneous forward converge from `initial_forward` to `ufr` at speed `α` afterwards,
  with exact limits at infinity.

### `Spline.Akima()`: the kink guard follows DataInterpolations 10.1.5

An Akima knot whose slope weight is tiny against the largest takes a fallback slope. Through
DataInterpolations 10.1.4 the slope switched at a cutoff of `1e-9` of the largest weight, and the
curve's value jumped there. DataInterpolations 10.1.5 blends the two slopes between half the
cutoff and the cutoff: the value is continuous, and its derivative jumps at each end of that band.

FinanceModels throws when dual knot rates move an Akima kink, and it knew the cutoff only. On
DataInterpolations 10.1.5 a derivative taken exactly at half the cutoff came back one-sided, with
no error. The guard now covers both ends of the band, and a differentiated `fit` checks both.
Curves and derivatives away from those two points are unchanged.

FinanceModels now requires DataInterpolations 10.1.5 or later (it allowed 9.2 and up), so that it
follows one Akima rule, and PrecompileTools 1.2.1, which that release requires.

### `implied_quote`: a root the first search only nearly reached

`implied_quote` searches for its quote with the secant method and falls back to a bracketed search
when that fails. The secant method can also stop without failing, on a relaxed test, where its
steps have stalled beside the root. `implied_quote` then checked the point, found its residual too
large, and threw `implied_quote did not converge`, although the root was inside the bracket.

It now retries such a point with the bracketed search when the residual changes sign over the
bracket. A 50-year `ZCBYield` on a flat curve between -4.338% and -4.330% (annual effective) was
one such case: the first search stopped at a yield whose price was off by 9e-7 of the quote's size.
The swaption critical rate uses the same search and gets the same retry. Results that did not throw
are unchanged.

### `implied_quote`: derivatives when the quote moves a payment date

`implied_quote` solves its quote on an internal view of the curve without the caller's dual
numbers, and takes the slope of that solve with ForwardDiff. The view also dropped the slope's own
dual number from every time it was read at. For a quote family whose payment dates depend on the
quote, the slope then left out the date's effect, and each derivative of the implied quote with
respect to the curve was off by that factor. The implied quote itself was right.

For a unit payment at `t(1 + q)/3` priced `q` on a flat 10% continuous curve, at `t = 1`, the
derivative with respect to the curve's rate was -0.6054. It is now -0.5871, the closed form
`-qτ/(1 + q·r·t/3)` and the central difference.

Families whose dates are fixed by the maturity, which includes every family FinanceModels defines,
are unchanged.

## v7.3.0

This release adds `Fit.LeastSquares`, a least-squares calibration for any model, corrects
Hull–White paths on curves whose forward has kinks, and prices Monte Carlo present values one
scenario at a time. Hull–White path discount factors and `pv_mc` values computed from them change.
`Spline.MonotoneConvex()` curves also gain their derivatives in the first and last knot intervals
at equal forwards.

### Least-squares fits with one solver for every model: `Fit.LeastSquares`

`Fit.LeastSquares(; weights = nothing, maxiters = 200)` fits a model by weighted squared pricing
residuals. It is opt-in: every fit without a method keeps `Fit.Loss(x -> x^2)`.

```julia
c0 = ZeroRateCurve(fill(0.05, length(knots)), knots, Spline.Cubic())
curve = fit(c0, bond_quotes, Fit.LeastSquares())                 # ten knots, a thousand bonds
curve = fit(c0, bond_quotes, Fit.LeastSquares(weights = w))
start = Yield.NelsonSiegel(1.0, 0.05, 0.0, 0.0)                  # flat 5% starting curve
ns = fit(start, bond_quotes, Fit.LeastSquares())
```

- **One solve.** All models use the same weighted pricing residuals
  `√wᵢ (present_value(model, quoteᵢ.instrument) - quoteᵢ.price)`. The solver fits a knot curve's
  knot rates or another model's `variables` for any contract whose price under the model
  ForwardDiff can differentiate twice. Quote maturities may repeat, and a spline or knot curve
  may have fewer knots than quotes. A model without `variables` (`Yield.SmithWilson`) or a pricer that is
  differentiable only to first order (a Hull–White swaption) is not supported.
- **Solver.** Levenberg–Marquardt on the residuals' ForwardDiff Jacobian, then Newton's method
  with the exact Hessian of the sum of squares. A fit is returned only as a certified local
  minimum, certified at the parameters returned: a positive definite Hessian, and a Newton
  correction of any one parameter that moves no quote's price by more than `1e-10` of that
  quote's size. The test is made parameter by parameter and quote by quote, so it does not depend
  on the parameters' units or on quotes a parameter does not move. The solver checks pricing slopes across the correction and
  refines the fit when those slopes change materially.
- **Errors.** A parameter on which no quote's price depends throws an `ArgumentError` naming it. A
  fit that cannot be certified throws a `FitConvergenceError`: quotes that do not determine the
  parameters, a minimum on a formula switch of `Spline.MonotoneConvex()`, `Spline.PCHIP()` or
  `Spline.Akima()`, or a minimum on, beyond or indistinguishably near the bound of a variable's
  interval.
- **Weights.** One finite, non-negative number per quote. A quote with a weight of zero is left
  out: it is not priced, and gets no knot in a spline fit.
- **FX.** A foreign spline or knot curve of `FX.Forwards` is fitted to the quotes' own pricing
  residuals, so outrights and basis swaps in one quote set are weighted as given. (A loss fit
  minimizes the residuals of the implied quotes, in which an outright's is divided by spot.)
  For an outright the tolerance on the Newton correction in net PV is at least four
  floating-point spacings at the size of the larger discounted leg.
  Contracts without an implied quote, such as a `Composite` of forwards, are priced under the FX
  model itself; the loss fit and the bootstrap do not accept them.
- **Precision.** Refits preserve `BigFloat` knot rates with the same stopping tolerances. Where the prices cannot be resolved to the tolerance (quotes of very different
  sizes sharing a parameter, or a price that is a small difference of large amounts), the fit
  throws rather than stop short.
- **Derivatives.** First-order ForwardDiff derivatives with respect to quote prices, the contract
  numbers a spline fit differentiates, the weights and a `Yield.FlatForwardAt` forward, for any
  supported model and any number of quotes. They are implicit derivatives evaluated at the fitted
  parameters (the implicit function theorem with the full Hessian). Loss fits of models other than knot curves still differentiate
  nothing.
- **Speed.** A ten-knot cubic curve fitted to 1,000 synthetic bonds takes about 18 ms and to
  10,000 about 160 ms on Julia 1.13, against 30 ms and 280 ms for the loss fit, and reaches the
  same knot rates to `1e-13`. Its first call compiles second-order dual numbers, as the loss
  fit's Newton optimizer does, and takes about as long.

### Hull–White drift at the path's own times

A simulated Hull–White rate is an Ornstein–Uhlenbeck process plus a deterministic drift `α(t)`,
which contains the initial curve's instantaneous forward. `simulate` evaluated `α` at `j * timestep`
while publishing the path on a grid whose aligned endpoint is the horizon itself. The two can
differ by a rounding (`3 * 0.3` is `0.8999999999999999`), and where the initial curve's forward has
a kink at the horizon they are on opposite sides of it. With linear zero rates `[0.01, 0.02, 0.08]`
at tenors `[0.3, 0.9, 1.2]`, a zero-volatility path to a horizon of 0.9 in steps of 0.3 reported a
short rate of 3.5% at 0.9, where the curve's forward is 20%.

`α` is now evaluated at the path's published times
(`FinanceModels.simulation_times(path)`), so the rate recorded at a time is the model's rate at that
time. Only the last grid point of an aligned simulation can change, and only when
`nsteps * timestep` is not the horizon in floating point: by a rounding on a smooth curve, and by
the size of the forward's jump when a kink sits there. Random draws, the other models and unaligned
grids are unchanged.

### Hull–White paths discount on the initial curve

A Hull–White path's discount integral was the trapezoid of its short rate. That rate contains the
initial curve's instantaneous forward, which need not be continuous: linear zero rates give a
forward that jumps at each knot. The rate at a grid time on a knot is the forward to its right, and
the trapezoid charged half of the jump over the step before the knot. With zero rates
`[0.02, 0.02, 0.08, 0.03]` at years 1, 2, 3 and 5 and half-year steps, a zero-volatility path
discounted a payment at year 2 by 0.9324, where the curve's discount factor is 0.9608. Evaluating
`α` at the published times alone would have brought the same error to an aligned horizon on a knot.

The forward's part of the integral is now the curve's own log-discount over each step, which is
exact for any curve. The rest of the rate, the Ornstein–Uhlenbeck process and the convexity term of
`α`, is continuous and keeps the trapezoid. Without volatility a path's discount factors are the
initial curve's at every grid time, and a payment's value no longer depends on which grid times fall
on knots or on how far the simulation runs past it.

`Yield.instantaneous_forward(path, t)`, the slope of a path's integral over a step, is accordingly
the curve's average forward over the step plus the average of the two rates' excesses over the
curve's forward, where it was the average of the step's two short rates. It still is that average
for Vasicek, Cox–Ingersoll–Ross and custom models.

Sensitivities to the curve now reach the integral through the curve's log-discount as well as its
forward. A curve whose forward at 0 carries no derivative while its later values do, such as a
spread that applies from a later time on, now simulates under ForwardDiff. Before, a spread lying
between two grid times was missed in the price and its sensitivity was zero, and a spread covering
a grid time threw a `MethodError`.

The simulated short rates and the random draws are unchanged. Hull–White path discount factors, and
`pv_mc` values computed from them, change: by rounding on a flat curve, by the trapezoid's error on
the forward for a smooth curve (of order `timestep²`), and, where a grid time lies on a kink, by
half the forward's jump times the timestep in the log-discount from there on. Vasicek and
Cox–Ingersoll–Ross paths are unchanged.

### Monte Carlo present values one scenario at a time

`pv_mc` generated every path before pricing the first. For Vasicek, Cox–Ingersoll–Ross and
Hull–White it now prices each path as it completes, so only one scenario's path is in memory. For
a 30-year Vasicek projection with monthly steps and 100,000 scenarios, peak process memory fell
from 1,138 MiB to 505 MiB on Julia 1.13. Custom stochastic models still supply their scenarios
through `simulate`.

Values and the order of random draws are unchanged. If pricing a scenario throws, the caller's
random number generator has advanced through that scenario and no further.

### `Spline.MonotoneConvex()`: the first and last knot intervals have no kink at equal forwards

A MonotoneConvex curve switches formula where two adjacent discrete forwards are equal, and its
derivatives with respect to the knot rates treated every interval beside such a pair as a kink:
second derivatives threw, and a fit that ended there could not be differentiated. The first and
the last knot interval do not switch there. The forward at the curve's end is set from its
neighbor's, so the interval's two boundary deviations keep one ratio as the knot rates move, and
one Hagan–West polynomial, linear in them, applies on both sides of equal forwards. This holds
while the forwards at both ends of the interval are strictly inside their positivity bounds.

- A curve with two knots has only those two intervals. `fit(Spline.MonotoneConvex(),
  CMTYield.(0.04, [2, 4]), Fit.LeastSquares())` threw; it now returns the flat curve at
  `2log(1 + 4%/2)` that reprices both bonds, and the fitted rates have derivatives with respect to
  the quotes (as they now do after the default fit of the same quotes).
- On a longer curve, values in the first and last intervals have second derivatives where the
  neighboring discrete forwards are equal. Values in the interval between still throw there: that
  kink is real.
- Values and first derivatives are unchanged, up to rounding at the equal forwards.

## v7.2.0

This release adds equity price paths, joint economic scenarios and Copulas.jl integration, and
expands precompilation for common curve fits and queries. Julia 1.10 or later is required.

### Equity price paths

`simulate(model::Equity.BlackScholesMerton; n_scenarios, timestep, horizon, rng)` returns
Black–Scholes–Merton price paths as `PricePath`s, on the grid `simulate` uses for rate models.

- **Transition:** each step is the exact lognormal transition, so prices at the grid times have no
  discretisation bias.
- **Scale:** a path starts at 1 and is the ex-dividend price relative to its start, so prices in
  currency are the starting spot times `p.(FinanceModels.simulation_times(p))`.
- **Grid times only:** `p(t)` answers only at grid times, up to roundoff, and throws a `DomainError`
  elsewhere, like `short_rate`.
- **Volatility:** σ is a number or a `Volatility.Constant`. `Volatility.Constant()` is zero
  volatility. Other volatility models are a `MethodError`.
- **Volatility sign:** a negative volatility throws an `ArgumentError`, because it would silently
  reverse the innovations' signs and their correlations with other models.
- **Not a yield model:** a `PricePath` has no `discount`.

The simulation loop is now shared by rate and equity models. A rate model's paths, their element
types and its random draws are unchanged.

### Correlated scenarios

`simulate(models::Tuple, ρ::AbstractMatrix; ...)` simulates several models together. It returns one
tuple of paths per scenario (a `RatePath` or a `PricePath` per model), and a `NamedTuple` of models
gives `NamedTuple`s of paths.

- **What ρ is:** the correlation of the standardized innovations the models receive at each step,
  through a factor `F` with `F Fᵀ = ρ`. Each model steps with its own transition. It is not the
  Brownian-driver correlation of a continuous-time joint model, and the docstring explains the
  difference.
- **Checks:** ρ must be square of the models' size, finite, with a unit diagonal and symmetric;
  otherwise a `DimensionMismatch` or `ArgumentError` (a covariance matrix is rejected).
- **Factorization:** dense and sparse inputs use the same factorization and model order. Cholesky,
  or pivoted Cholesky for a singular positive-semidefinite matrix, including correlations of ±1
  and rank-deficient factor models, checked by reconstruction.
- **Derivatives in ρ:** pivoted Cholesky checks full numerical rank at tolerance `8 d eps` on the
  values before any draw. Numerically singular matrices throw an `ArgumentError`, even when plain
  Cholesky succeeds through roundoff. Pivoted element types follow Julia's support, so `BigFloat`
  correlation sensitivities require Julia 1.12. Valid matrices near singularity remain supported;
  their correlation-sensitivity estimates can have high variance.
- **Draws:** each step draws one standard normal per model. A single model with `ρ = [1;;]` gives
  exactly `simulate(model)`'s paths.

### Copulas extension

With Copulas.jl loaded, `simulate(models, copula; ...)` takes a copula in place of the correlation
matrix (Copulas `0.1.29` or later, including 1.x).

- **Sampling:** each step draws one sample of uniforms from the copula and maps each through the
  standard normal quantile to a model's innovation.
- **Gaussian and independence copulas:** a `GaussianCopula` is simulated as its correlation matrix,
  and an `IndependentCopula` as the identity, giving exactly the matrix method's paths.
- **Edge samples:** a copula sample of exactly 0 or 1 throws a `DomainError` rather than becoming an
  infinite shock.
- **Parameter sensitivities:** Gaussian correlation sensitivities use the matrix factorization.
  Generic copulas declaring derivative-carrying samples are rejected before sampling, since sampler
  derivatives need not differentiate expectations. Model sensitivities with a fixed copula still work.

The stochastic guide's note on EconomicScenarioGenerators.jl is now a migration table.

### Faster first calls on common curves and quotes

The precompile workload now covers coupon-bond quotes (`CMTYield`, `ParYield`), monotone convex and
cubic spline fits, and the curve queries (`discount`, `accumulation`, `zero`, `forward`, `par` and
`present_value` of cashflows and bonds) on bootstrapped, `ZeroRateCurve`, cubic `Yield.Spline` and
`Yield.Constant` curves. On Julia 1.13, expanding the workload reduced first-call times:

| first call | v7.1.0 | expanded workload |
|---|---:|---:|
| linear bootstrap of 12 CMT quotes | 0.61 s | 0.06 s |
| queries on a cubic spline curve | 0.62 s | 0.13 s |
| `ZeroRateCurve` (monotone convex) and its queries | 0.17 s | 0.06 s |
| monotone convex fit of 5 CMT quotes | 1.47 s | 0.88 s |
| cubic fit of 3 zero-coupon quotes | 2.59 s | 0.01 s |

Fits of other quote counts still compile on their first call, since the compiled code is specific
to the number of quotes. Precompiling FinanceModels takes about 4.5 s longer, its pkgimage grows
from 26 MB to 41 MB, and loading it takes about 0.05 s longer. Results and warm-call speed are
unchanged.

### Validation and documentation

Option time derivatives are checked against the dividend-adjusted Black–Scholes PDE and Dupire
identities. Documentation links now point to the unified FinanceModels documentation site.

## v7.1.0

### Faster first derivatives through spline curves

Building a DataInterpolations-backed curve (`Spline.Linear()`, `Spline.Cubic()`, `Spline.PCHIP()`,
…) compiled the `:linear` long-end slope under every extrapolation policy. It came from
`DataInterpolations.derivative`, whose runtime `order` argument also compiled a second-derivative
path. That compilation ran for each element type the curve was built with, so each new dual-number
width paid for it. With 10 knots, the first `ForwardDiff.gradient` of a value through
`ZeroRateCurve(rates, tenors, Spline.Linear())` took 6.8 s on Julia 1.13 (1.3 s on 6.3.0) and now
takes 1.8 s. The first gradient through a differentiated `Fit.Bootstrap()` fit fell from 15 s to
5.5 s, and the first 10-quote `fit(Spline.Linear(), quotes)` from 27 s to 15 s. Curves, their
tail slopes and warm-call speed are unchanged.

### Faster first fits of linear, quadratic and cubic splines

A fit of `Spline.Linear()`, `Spline.Quadratic()` or `Spline.Cubic()` compiled all three
interpolations for its trial curves, because a polynomial spline's order is a runtime value. Trial
curves are compiled for the fit's dual numbers, whose width depends on the number of quotes, so
each new quote count paid for all three. The first `fit(Spline.Linear(), quotes)` with 10 par
quotes took 27 s and 5.8 GiB on Julia 1.13, and now takes 6.5 s and 1.8 GiB. The first gradient
through a differentiated `Fit.Bootstrap()` fit fell from 15 s to 5.4 s. Fitted curves, their
derivatives and warm-call speed are unchanged; a bootstrap is about 5% faster.

### Option prices and simulations at zero and tiny volatility

- **Bond options, caps, floors and swaptions** under Vasicek and Hull–White switched to intrinsic
  values below a bond-price volatility of 1e-15, which dropped the volatility derivative of an
  at-the-money option. For a one-into-two-year bond option under Vasicek, it fell from 0.34 just
  above the switch to 0 below it and at σ = 0, where the one-sided derivative is 0.34. An
  at-the-money cap's derivative was 0 up to σ = 1e-15 and jumped to 0.26 and then 1.11 as its
  caplets crossed the switch.
- **Black–Scholes** `eurocall` and `europut`, and the prices of `Equity.BlackScholesMerton` options
  (including `Volatility.Constant()`, which is zero volatility), had `NaN` volatility derivatives at
  σ = 0 and below about σ = 1e-155. At σ = 0 the price itself was `NaN` when the log-moneyness was
  exactly 0, as with S = K and r = q. A negative σ now throws a `DomainError`; it gave a different
  price, negative for an at-the-money call.

Both now use one Black formula, with no switch, whose ForwardDiff derivatives are its Greeks: the
formula differentiated loses every digit as the volatility goes to 0. Zero volatility gives the
intrinsic value of the forward, and derivatives there are their limits as σ → 0⁺. At the money,
where the forward price equals the strike exactly, the price grows in proportion to the volatility,
and its derivative in the discounted forward price is ±1/2 (a Black–Scholes delta of ±e^{−qτ}/2).
Elsewhere that derivative is ±1 or 0 and there is no vega. These are one-sided, and a forward a
rounding error from the strike is in or out of the money. At zero volatility at the money, gamma is
infinite. Second derivatives at tiny positive volatilities were `NaN` (below about σ = 1e-80 for a
strike 10% from the forward) and are now finite. τ-derivatives at τ = 0 were `NaN` and are now the
same one-sided limits, infinite at the money for a positive σ. Prices otherwise change only by
rounding. As before, they are accurate to a few roundings of the discounted forward and strike, not
relative to the price: an at-the-money option at a tiny volatility loses digits, and can round to
zero below σ√τ ≈ 1e-16.

- **Simulated Vasicek and Hull–White paths** took each step's standard deviation as √(σ²·…), whose
  σ-derivative is `NaN` at σ = 0, so pathwise sensitivities there were `NaN`. σ² also underflowed
  below σ = 1e-154, so a positive σ was simulated as zero. The standard deviation is now σ·√(…).
  The random draws are unchanged, but the standard deviation can differ from 7.0.1's in its last
  bit, as it did in 36 of 144 parameter sets checked, and so can simulated paths.

## v7.0.1

### Parameter checks read values, not derivatives

Parameter validation now checks a ForwardDiff dual number's value, independently of its
derivatives. Under ForwardDiff 1, `Dual(0, -1) < 0` and `Dual(0, 1) > 0`: comparing the whole
number rejected valid zero-valued parameters with negative derivatives and accepted invalid
zero-valued parameters with positive derivatives.

The fix covers short-rate volatilities, CIR's initial rate, ZCB option strike and maturity
ordering, and the decay parameters of Nelson–Siegel, Nelson–Siegel–Svensson and both
Cairns–Pritchard models. For example, a nested derivative through the nonnegative volatility
σ = (x − y)² at x = y = 0 no longer throws, and a zero Nelson–Siegel decay parameter cannot
pass validation and produce a `NaN` derivative. Calculations retain the derivatives; the API
and intended parameter domains are unchanged.

## v7.0.0

### Valuation contexts (requires FinanceCore 3; changed numbers)

`present_value(ctx, contract)` is the single valuation entry point. Its first argument, the
valuation context, is a yield curve or rate, a model with a closed form for the contract, or
`Models(model, store)` / `Models(model; index)`, which also holds the models a contract reads by key.
`Models(curve)` is the single-curve case, `index = curve`.

- **Portfolios are correct.** FinanceCore passed each element's index of a collection as a third
  argument, which FinanceModels read as a valuation time: a 3-year zero-coupon bond at a
  continuous 3% was worth 0.9139 alone but 0.9418 inside `[bond]`, and `[a, b]` and `[b, a]`
  differed. A collection of contracts is now worth the sum of its contracts' values.
- **Closed forms compose.** A `Composite` is worth the sum of its parts, so options, caps, floors
  and swaptions (which have no cashflow projection) can be valued inside a `Composite` or a
  portfolio; they threw. A closed form is defined on the contract, `present_value(ctx,
  c::MyContract)`, reading `discount(ctx, t)`, `ctx[key]` and `valuation_model(ctx)`; it gives the
  same value under `Models(model, store)` as under `model`. Wrappers that act on the cashflow stream
  (`Forward`, `FX.Converted`, transducers) need a projection.
- **No valuation-time argument.** `present_value(model, contract, cur_time)` is removed. For a
  deterministic curve, the value as of `t` of the cashflows at or after `t` is a short reduction;
  see the migration guide. Cashflows before time 0 now accumulate; the default `cur_time = 0`
  dropped them.
- **Removed:** `Projection(contract; index)` (use `Models(model; index)`), `model_requirements`,
  and valuing a `Projection` (`present_value(model, ::Projection)`). Value the contract under a
  context, and use `collect(Projection(contract, ctx))` for its cashflows.
- **One reporting currency per context.** An `FX.Forwards` model discounts in its quote currency,
  and `FX.Forward` is one quote-currency cashflow. A base-currency `FX.BasisSwapLeg` is valued on a
  base-currency curve (`present_value(m.foreign, leg)`), converted with `FX.Converted`, or under a
  context that reports in its base currency. Under any other context (an FX model in another
  currency, `Models` over a plain curve, a `Rate`) it throws: it was valued in base-currency units,
  so a `Composite` would have added EUR to USD. An `FX.Converted` under an FX model's context (or
  `Models` over one) must convert into its reporting currency: a GBP→EUR conversion under a EURUSD
  model was discounted on the USD curve. Inside `FX.Converted`, a leg must pay in the pair's base
  currency and a nested `FX.Converted` must convert into it; otherwise it throws instead of being
  converted again. A plain bond carries no currency and is valued in the context's currency. An `FX.Forward`, which
  prices on the context's own FX model, is not supported there. Fitting an `FX.Forwards` model
  still values par basis-swap quotes on its foreign curve.

### Public extension hooks

The hooks for extending FinanceModels are public (Julia 1.11 `public`; FinanceModels now depends on
Compat), not exported. Two are renamed from 6.x:

- `FinanceModels.default_variables(model)`, was `__default_optic`: the parameters `fit` varies;
- `FinanceModels.default_optimizer(model)`, was `__default_optim`: `fit`'s default optimizer.

Two are new: `Yield.force_of_interest(curve, t)`, a curve's closed-form instantaneous forward as a
number, and `FinanceModels.closed_form(model, contract)`, the model kernel behind the values of
options, caps, floors and swaptions. A custom contract whose formula depends on the pricing model
defines `present_value(ctx, c) = FinanceModels.closed_form(valuation_model(ctx), c)`.
`FinanceModels.simulation_steps` is public too.

### Blends of curves

`Yield.Blend(curves, weights, space)` combines curves with weights that sum to 1, in one of three
spaces. `Yield.Blend(a, b, w, space)` weights `a` by `w` and `b` by `1 - w`. A weight is a number or
a function of tenor.

- `Yield.DiscountFactors()`: D(t) = Σ wᵢ·Dᵢ(t), with the weights read as shares in [0, 1]. With
  constant weights, present value is linear in the curves, as for an expected discount factor over
  scenarios.
- `Yield.ZeroRates()`: z(t) = Σ wᵢ·zᵢ(t). With constant weights it is the same curve as
  `w * a + (1 - w) * b`.
- `Yield.ForwardRates(period)`: f(t) = Σ wᵢ·fᵢ(t), with a weight that varies with tenor read once per
  period, for example to grade a market curve's annual forwards into an ultimate rate.

Weights are checked when the blend is built (numbers) or where they are read (functions). With
weights that vary with tenor, the limits at `t = Inf` are `NaN`.

### Stable CIR bond prices (changed numbers)

The textbook Cox–Ingersoll–Ross price broke down at small volatility and long maturities: it raises
a number within σ² of 1 to the power 2ab/σ² and forms e^{γτ}. A 10-year discount factor was 5.6e57
at σ = 1e-10 and `Inf` at σ = 1e-12, and 10,000 years at σ = 0.01 gave `NaN`. One log-price kernel
now gives point, conditional and interval factors:

- for either sign of the mean reversion (a negative one at 10,000 years was `NaN` too);
- for volatilities whose square underflows, and at σ = 0, where it gives the deterministic price,
  so the price is continuous as σ → 0 (at τ = ∞ with b = 0 it was `NaN` at σ = 0);
- at τ = ∞ without mean reversion, where the rate is absorbed at 0 and P(∞) = exp(−2r/γ);
- in Float32, since overflow is detected rather than assumed from Float64's range;
- with derivatives through a = σ = 0 (they were `NaN`), and unchanged when the time unit and the
  parameters are rescaled together.

−log P agrees with an 8192-bit evaluation of the textbook formula to about 1e-13 relative wherever
it is finite in Float64; an explosive a < 0 whose price leaves Float64's range can still give
`NaN`. Intervals are differences of −log P, so they stay finite where both point factors underflow.

### Forward-starting contracts project on their own clock (changed numbers)

`Forward(s, c)` shifted `c`'s payment times by `s` but projected `c` against the unshifted
models, so a floating instrument fixed its coupons on the index from time 0: a one-year floater
starting at 2 paid 1.0202 instead of 1.0305 on an upward curve. The instrument now projects
against the models seen from `s` (a yield curve as `ForwardStarting(curve, s)`, an FX model with
its forward rate at `s` as spot), and its cashflows are then shifted by `s`. A model is rebased only
when the instrument reads it, so a plain discount rate as the context, a `NamedTuple` store and
unused store entries work as before; a flat `Rate` index is the same from any start. Fixed
instruments are unchanged.

Wrapper contracts also nest in any order: `Forward(Forward(…))`, `Forward(Composite(…))`,
`Forward(FX.Converted(…))` and `FX.Converted(Forward(…))` threw a `MethodError`. Projecting
them obeys the laws of time translation: a forward at 0 is the contract, nested starts add,
forwarding a composite forwards its parts, and conversion commutes with forwarding. Contracts
defined by either documented extension point, `asfoldable` or `__foldl__`, fold inside any wrapper.

### Transducers over contracts keep their order (changed numbers)

A chain of transducers over a contract applied in reverse inside a projection: `bond |> double |>
add1` projected as [2.1, 4.1] instead of [1.1, 3.1] (`collect(bond |> double |> add1)` was right),
so its present value was wrong too. The chain now applies in the order written, inside every
wrapper, and stateful and early-terminating transducers (`Take`, `Scan`) work over a contract inside
a projection, a portfolio or a `Composite`; they threw. A transducer that emits when it completes
(`Partition(n; flush = true)`, `PartitionBy`) works under an outer `Take`; it threw. A projection that
emits nothing (`Take(0)`, a `Filter` that drops everything, an empty portfolio) collects to an empty
vector, also with transducers applied to it (`collect(Projection(c) |> Take(0))`); it threw.

### Simulated paths are defined only on their simulated grid

A `RatePath` from `simulate` covers times from 0 to `horizon`, or to the first grid point beyond an
unaligned `horizon`. Evaluating it outside that range
(`discount`, interval discounts, `zero`, `forward`, the present value of a later cashflow, or
`pv_mc` with an explicit `horizon` shorter than the contract) throws DataInterpolations'
`RightExtrapolationError` or `LeftExtrapolationError`. It used to extend the last simulated step
silently, so a one-year simulation priced a payment at year 10. A path's forward is
right-continuous: at a grid time `Yield.instantaneous_forward` gives the slope of the step that
starts there, as a `Continuous` rate, and the last step's at the path's end. `RatePath` takes a
`DataInterpolations.LinearInterpolation` only, the interpolant `simulate` builds: its forward is a
step's slope, which another interpolant would get wrong. Its grid must start at t = 0 with the
value 0, or construction throws an `ArgumentError`. With UnicodePlots loaded, a path displays up to
its last grid time (at most 30); it threw.

### `short_rate` is the simulated rate at a grid time

`short_rate(path, t)` returned the slope of the path's discount integral over the step that starts
at `t`: the average of the simulated rate at `t` and at the end of the step. That is half a step's
move away from the rate at `t`, and it depends on the next draw. For
`ShortRate.Vasicek(0.136, 0.0168, 0.0119, Continuous(0.01))` at `t = 5` it differed from the
simulated rate by 17bp (standard deviation over 20,000 paths) with monthly steps and by 57bp with
annual steps. Passed as `r_t` to `discount(model, 5, 10, r_t)`, it moved the conditional bond price
by 0.6% and 2.1%, without an error.

A path from `simulate` now records the simulated rate at each grid time, and `short_rate(path, t)`
returns it as a `Continuous` rate; for Cox–Ingersoll–Ross it is the observed `max(x, 0)`. `t` must
be one of the path's grid times, `FinanceModels.simulation_times(path)`, up to roundoff (`8eps` at
the scale of the time or of the step). Any other time, between grid times or outside the grid,
throws a `DomainError`. A path built from an integral alone, `RatePath(interp)`, records no rates,
and `short_rate` throws an `ArgumentError` on it. `Yield.instantaneous_forward(path, t)` still gives
the step's slope. Discount factors and the random draws are unchanged.

### Derivatives through clipped CIR paths

ForwardDiff derivatives of a simulated Cox–Ingersoll–Ross path were `NaN` from the first step at
which full truncation clipped the state to zero: the diffusion took the square root of an exact
zero, whose infinite slope times the zero derivative is `NaN`. The clipped state now contributes
nothing to a derivative of any order. With a = 0.1, b = 0.1, σ = 0.5 and r₀ = 5%, where the Feller
condition fails, the derivative in `a` of one path's 3-year discount factor was `NaN` and is now
−0.0243687, matching a central difference. Values are unchanged.

`simulate` takes its number of steps from `FinanceModels.simulation_steps(horizon, timestep)`, which
returns `(; nsteps, aligned)`. A horizon within `8eps` of a whole number of steps is aligned, so
roundoff adds no step: `horizon = 0.07, timestep = 0.01` took 8 steps and now takes 7, which changes
those paths. An aligned path ends at the horizon itself: `horizon = 0.3, timestep = 0.1` ended at
`0.30000000000000004`, so a payment just past the horizon was valued. An unaligned horizon takes
the first grid point beyond it, and `aligned` is `false`.

### Short-end limits and instantaneous forwards

`zero(curve, 0)` is the zero rate's limit, the short rate, for every curve with a discount factor
of 1 at time 0: it was `NaN` for Vasicek, CIR, Hull–White, Smith–Wilson, `ForwardStarting` and
custom curves. `Yield.instantaneous_forward(curve, t)` is defined for every curve and returns a
`Continuous` rate: in closed form
for knot curves, Nelson–Siegel(–Svensson), Vasicek, CIR, Hull–White, `Constant`,
`ForwardStarting`, and composite and scaled curves, and by differentiating the log-discount with
ForwardDiff for any other. A yield shift's forward at 0 is its zero rate there. A knot curve's
forward is the right-hand derivative of −log D: at a knot, the forward of the interpolant piece
that starts there, and from the last knot on the tail's. Hull–White takes its drift from its
curve's forward, so its drift and conditional bond prices at knot times match 6.x. Its conditional
bond price also uses its curve's log interval, so it no longer returns `NaN` once point discount
factors underflow, and Float32 models stay Float32. Nelson–Siegel(–Svensson) zero rates near t = 0
come from the loadings' Taylor series: at t = 1e-16 the closed form gave 2.5% for a curve whose
short rate is 2%.

### Explicit rate conventions: typed results and typed inputs

Rate-valued results are `Rate`s, so their convention travels with them:

- `knot_rates(curve)` and a knot curve's `rates` property return a read-only vector of
  `Continuous` rates, a view of the curve's numeric knots: indexing allocates nothing, and `copy`
  and `collect` give a `Vector` of rates. `rate.(knot_rates(curve))` gives the numbers, for
  example to seed a ForwardDiff gradient.
- `Yield.instantaneous_forward(curve, t)` and `short_rate(path, t)` return a `Continuous` rate. A
  curve with a closed-form forward defines `Yield.force_of_interest(curve, t)`, which returns
  the number; a custom curve still needs only `discount`.

FinanceCore reads a bare number as annual effective, so the continuous numbers these functions
returned gave wrong values without an error: on a curve with zero rates of 2%, 3%, 3.5% and 4% at 1,
2, 5 and 10 years, `discount(Yield.Constant(instantaneous_forward(c, 5)), 1)` was 0.96077 instead
of 0.95999, and `ZCBYield(knot_rates(c)[3], 5)` priced at 0.84197 instead of 0.83946. The same code
now gives the right values.

Inputs that took a number also take a `Rate`; numbers keep their meaning:

- **Knot rates** (`ZeroRateCurve`, `Yield.Spline`, `Yield.MonotoneConvex`, `reconstruct`,
  `@set curve.rates`) take numbers (continuously compounded), `Rate`s, or a mixture. A `Rate` is
  converted to its continuous value, so `reconstruct(curve; rates = knot_rates(curve) .+
  Continuous.(shift))` shifts in a stated convention.
- **Continuous inputs**: `Yield.SmithWilson`'s `ufr`, the short rate `r_t` of the Vasicek, CIR and
  Hull–White conditional prices, and the `r` and `q` of `eurocall` and `europut` take a number
  (continuously compounded) or a `Rate`, converted. A `Periodic` `ufr` gave a wrong `zero`, and
  `discount` threw.
- **Coupons, margins and interest-rate strikes** (`Bond.Fixed`, `Bond.Floating`,
  `FX.ParBasisSwap`, and the `Option.Cap`, `Option.Floor` and `Option.Swaption` strikes) take a
  `Periodic` rate of the contract's frequency and use its nominal rate: `Bond.Fixed(Periodic(0.05,
  2), Periodic(2), 10)` is `Bond.Fixed(0.05, Periodic(2), 10)`. A rate of another frequency throws
  an `ArgumentError`, because its nominal and its converted rate give different coupons (0.50 per
  100 face for a 5% annual rate on a ten-year semiannual bond at 4%); a `Continuous` rate is a
  `MethodError`. A typed coupon can differ from the number in the last bits, since a `Rate` stores
  its continuous equivalent.
- **Custom curves' zero rates**: composition and the long-run tail read a curve's `zero` in its own
  convention, and `TenorShift`/`ProjectedShift` rules receive it as a `Continuous` rate; a `zero` that
  returned `Periodic(0.06, 1)` was read as 6% continuous, and passed to a rule as periodic.

Model fields (volatilities, mean-reversion speeds, curve coefficients, the stored `ufr`), quote
coordinates (`implied_quote`) and sensitivities stay numbers. Vasicek's and CIR's `initial` short
rate is a `Rate`, as in 6.x: a number is stored as `Continuous`. The models guide has a table of the
conventions. No value changes: the typed results hold the same numbers, bit for bit.

### Cashflow matrices keep the amounts' type; Smith–Wilson coupon sensitivities

`FinanceModels.cashflows_timepoints` builds its matrix in the amounts' floating-point type:
`BigFloat` amounts are no longer narrowed to `Float64`, and dual-number amounts no longer throw. So
`fit(Yield.SmithWilson(…), quotes)` can be differentiated with ForwardDiff with respect to
cashflow amounts such as `Bond.Fixed` coupons, not only quote prices. The matrix is built in one
pass over the cashflows (about twice as fast for 30 semiannual swap quotes), and payments at times
`-0.0` and `0.0` share a row (each was counted in both).

### `maturity` for forwards and European options

`maturity` is defined for `Forward` (its start plus the instrument's maturity), `Option.EuroCall`
and `Option.EuroPut`. For a forward-starting contract this makes `pv_mc`'s default horizon work;
`pv_mc` still cannot value a European option, which has no scenario cashflow projection.

### Empty values keep the model's number type

Present values of contracts with no cashflows, and of caps and floors with no caplets, are a zero
in the model's number type (`BigFloat`, ForwardDiff dual numbers) instead of a `Float64` `0.0`
(#288). A contract's present value starts its sum from that typed zero, so a Float32 model values
Float32 cashflows in Float32 (they were widened to Float64). A `Bond.Fixed` still projects Float64
amounts, so its value is Float64. Float64 results are unchanged.

### Optimization 5

FinanceModels requires Optimization 5 (was 4.4), OptimizationOptimJL 0.4.6 and AccessibleModels
0.1.14. `fit`'s `optimizer` keyword still takes any OptimizationOptimJL solver. With
OptimizationOptimJL 0.4.9 or later (Optim 2), a loss fit can stop at a different point within the
solver's default tolerance (gradient norm `1e-8`), so fitted knot rates can differ from Optim 1
results by about `1e-9`. Pass `solve_kwargs = (; g_tol = 1e-12)` for a fit that reprices its quotes
to rounding.

### `implied_quote`

`implied_quote(curve, family, maturity)` returns the quote at which a quote
constructor (`CMTYield`, `OISYield`, `ZCBYield`, `ZCBPrice`, or a closure such as
`(r, t) -> ParYield(r, t; frequency = 1)`) reprices on a curve. Its first-order
ForwardDiff derivatives with respect to curve parameters are exact: they come
from the implicit function theorem at the solution rather than from solver
iterations. FinanceModels now depends on ForwardDiff directly.

### Correct swaption Greeks under automatic differentiation

Jamshidian's decomposition prices a swaption as bond options struck at `P(T₀,Tᵢ;r*)`,
where the critical rate `r*` depends on the model parameters. `r*` was found by a
bisection that returned a plain `Float64`, so ForwardDiff Greeks of Vasicek and
Hull–White swaptions silently dropped every `∂Kᵢ/∂r*·dr*/dθ` term: on a 1×5 payer
swaption, Vasicek's `∂/∂a` had the wrong sign and vega was 9% too high. `r*` now carries
its implicit-function derivatives; prices are unchanged up to root-finder precision (#290).

### Vasicek and Hull–White near zero and negative mean reversion (changed numbers)

Vasicek bond prices used a truncated Taylor expansion below |aτ| = 0.02 and, above it, a closed
form whose variance terms cancel: `-log P` was off by up to 4.5e-7 (a = 0.001, τ = 19.9), a
Vasicek swaption by up to 8e-8, and the bond price's derivative in `a` by 6e-5 relative at
a = 0.001. Hull–White's closed forms switched to their a = 0 limits below |a| = 1e-12, so their
derivatives in `a` vanished there (a swaption's `∂/∂a` at a = 0 was 0) and they lost digits just
above the switch. Near a = 0, both models now evaluate these factors to within a few units of
Float64 rounding, and their ForwardDiff derivatives in `a` neither vanish nor cancel. Prices there
change by the former errors.
Vasicek's discount factor at τ = ∞ with mean reversion a > 0 and no drift term (b = σ²/(2a²)) is its
limit, exp(−r/a − σ²/(4a³)); it was `NaN`.

Under explosive mean reversion (aτ < −1), Vasicek's `-log P` and forward have terms that grow like
e^{|a|τ}, and prices there change by more than rounding:
- The terms cancelled when the short rate was near its long-run level: a constant 3% rate (σ = 0,
  r = b, a = −0.1) priced its 500-year bond at 1 instead of e^{−15}, and a = −0.2 was 86% off at
  200 years. They are now grouped, and accurate to a few units of rounding relative to their size.
- Where e^{|a|τ} overflowed, a term with a zero weight was 0·∞ = `NaN`. At a = −1 the same rate's
  price, forward and zero rate were `NaN` from τ ≈ 709.8 in Float64 (88.7 in Float32), and the
  price's derivative in `a` from τ ≈ 703 (84.3). Such a term is now zero at every derivative order,
  so a constant rate prices exactly at every horizon, with a forward of b at τ = ∞.

A price or derivative that does not fit the working precision still overflows, to 0, ±Inf or `NaN`
(where infinite terms meet). So can a derivative with an overflowing factor: ∂²P/∂a∂b at a = −1,
τ = 85 in Float32 is −Inf, where the exact value is −5.4e37. The grouping applies only for aτ < −1.

### Differentiable spline fits

Spline `fit`s (`Fit.Loss` with any interpolation method, `Fit.Bootstrap()` with
`Spline.Linear()`, and `FX.Forwards` with a spline foreign curve) now propagate ForwardDiff
dual numbers in quote prices, rates, and cashflow amounts, and in a `Yield.FlatForwardAt`
extrapolation forward. The fitted knot rates carry the exact first-order derivatives of the
calibration from the implicit function theorem; their values are the primal fit, bitwise.
Dual maturities, nested dual numbers, dual numbers from two differentiations, loss fits that
do not reprice their quotes, and other models' fits throw an `ArgumentError` (#290).

An optimizer-backed fit now throws an `ArgumentError` when a caller's dual number reaches its
parameters or loss through data it does not differentiate: a contract type `fit` does not strip
(an option strike, a `Forward`-wrapped amount), or any input of a non-spline fit. It throws at the
first evaluation where the dual number appears. Before, some reached the optimizer, and ForwardDiff
returned the derivative of the solver's iterations (`0.0` under `NelderMead`). Each running fit has
its own ForwardDiff tags, so the check also works for a fit nested in another fit's loss, even when
its quotes sit in an untyped vector (`Any[]`, `Quote[]`) or depend on the enclosing fit only away
from the starting point. Bootstrap steps and implicit roots check their residuals the same way.

### Derivatives at interpolation kinks

`Spline.MonotoneConvex()`, `Spline.PCHIP()`, and `Spline.Akima()` are only piecewise smooth in
their knot rates. Where they switch formula (a flat stretch of the curve, equal adjacent
forwards, a straight run of Akima knots), ForwardDiff previously returned a derivative that
matched neither an up nor a down bump: on a flat MonotoneConvex curve the knot sensitivities
could be off by a factor of two, flat PCHIP gave `NaN`, and a flat MonotoneConvex curve on a
dense grid gave derivatives driven by rounding noise.

- MonotoneConvex now reports, for each partial, the limit of a centered bump in its direction.
  On a flat stretch of the curve these partials need not sum to the parallel-shift derivative,
  so they do not aggregate like a gradient. Primal values are unchanged.
- PCHIP and Akima throw an `ArgumentError` when dual knot rates move a kink, including the point
  where Akima switches to its fallback slope and its value jumps.
- A differentiated `fit` throws when the fitted curve lies on a kink or within the fit's
  precision of one.

Away from kinks, derivatives are unchanged. See "Sensitivities Through Calibration".

### Notional-independent solver checks

`implied_quote`, the swaption critical rate, and differentiated fits judged a vanishing slope or
an ill-conditioned calibration on an absolute scale, so a quote family with a tiny notional was
refused. A bootstrap likewise solved each quote to an absolute tolerance, so a quote with a
notional of `1e-10` was fitted only to about `1e-5` in its zero rate, and `implied_quote`
accepted a root on an absolute residual (a zero-coupon quote with a notional of `1e-10` was off
by about `1e-5`; at `1e-14` it returned the starting guess). Every check and solve is now
relative to the size of the quote, and `implied_quote` and the swaption critical rate verify the
root they accept.

### Solver settings for `fit`

Optimizer-backed `fit`s accept `solve_kwargs`, passed to `Optimization.solve` (for example
`solve_kwargs = (; maxiters = 10_000, g_tol = 1e-12)`). A differentiated loss fit that stops
too far from an exact fit now has a way to tighten it.

### Refitting a knot curve

`fit(curve, quotes)` for a knot curve (`Yield.AbstractInterpolatedZeroCurve`) is now the spline
fit on the curve's knots: it keeps the curve's tenors, interpolation method and extrapolation
policy, starts from the same knot rates as `fit(spline, quotes)` (not the curve's own), uses the
spline's default optimizer, and carries implicit-function derivatives of dual quotes when there
is one knot per quote. It previously ran the generic optic fit, whose candidates went through the
public constructor, so a flat PCHIP or Akima starting curve threw. It no longer accepts
`variables`, and `FinanceModels.KnotRatesOptic` is removed. An `FX.Forwards` with a knot-curve
foreign curve refits it through the implied foreign quotes.

### PCHIP and Akima fits on evenly spaced maturities

`Spline.PCHIP()` and `Spline.Akima()` loss fits started from knot rates that were linear in the
knot number. On evenly spaced maturities those are collinear, where Akima switches formula and
its derivatives are `NaN`, so a coupon-bearing Akima fit on maturities `1:8` failed to converge.
Both now start from a curve that is strictly increasing and concave in the maturities, away
from every formula switch.

### `discount(curve, Inf)` under a zero tail forward

With a tail forward of zero (for example `Yield.FlatForwardAt(Continuous(0.0))`),
`discount(curve, Inf)` returned `NaN` from `exp(-0 * Inf)`. It now returns the limit: the
discount factor at the last knot. It returns 0 for a positive tail forward and `Inf` for a
negative one. Differentiating it where the long-run forward is zero throws, since any bump moves
the limit to 0 or `Inf`. Under `extrapolation = :extension`, `discount(curve, Inf)` throws a
`DomainError`: that policy's polynomial continuation is evaluated at finite times only, and
returned `NaN` at `Inf` even for a flat extension.

### Bootstrap requires linear interpolation

`Fit.Bootstrap()` now accepts only `Spline.Linear()` and throws an `ArgumentError`
for other strategies. Smoother interpolants let later knots reshape earlier segments,
so bootstrapped coupon quotes silently stopped repricing (residuals up to 0.40% of
par). Fit smoother curves to all quotes at once with `Fit.Loss`. Bootstrap also
validates its inputs and reprices every quote on the returned curve. See the
migration guide.

### `ZeroRateCurve` returns the curve it builds; one knot-curve interface

`ZeroRateCurve` is now a function returning a `Yield.MonotoneConvex` (for the default
`Spline.MonotoneConvex()`) or a `Yield.Spline`. Both subtype the new
`Yield.AbstractInterpolatedZeroCurve`, as do spline `fit` and bootstrap results. Read knots with
`knot_rates` (`Continuous` rates) and `knot_tenors` and build a changed curve with `reconstruct(curve; rates, tenors,
spline, extrapolation)`, which also accepts dual numbers for knot-rate gradients. Knot curves copy
and validate their inputs through one shared construction (unsorted, duplicate, negative or
non-finite tenors, non-finite rates, and too few knots throw an `ArgumentError`), keep read-only
knot vectors, compare structurally (`==`/`isequal`/`hash` on knots, method and extrapolation
policy), throw a `DomainError` for negative times, and print as the `ZeroRateCurve(...)` call that
rebuilds them. Fitting a knot curve rebuilds it once per optimizer candidate instead of once per
knot. `Yield.build_model` and the `Yield.MonotoneConvex()` fit placeholder are removed:
`Spline.MonotoneConvex()` is the one monotone convex selector (#272), fitted through the same path
as every other interpolation method. `Spline.PolynomialSpline` accepts only orders 1 to 3 and
`Spline.BSpline` requires degree 1 or more.

Each construction form has one signature: `ZeroRateCurve(rates, tenors, spline =
Spline.MonotoneConvex(); extrapolation)` takes the method positionally, as in 6.x, and the sampling
form keeps its `ZeroRateCurve(curve, tenors; spline, extrapolation)` keyword. `Yield.Spline`
accepts only the DataInterpolations methods, so `Yield.Spline(Spline.MonotoneConvex(), …)` is a
`MethodError`, as in 6.x; `ZeroRateCurve` and `Yield.MonotoneConvex` build that curve.

### Flat zero rate before the first knot (changed numbers)

DataInterpolations-backed curves now hold the first knot's zero rate between `t = 0` and the
first knot instead of extending the first interpolation piece. **Zero rates before the first knot
change**; values from the first knot on do not, and `Spline.MonotoneConvex()` does not change.
Bootstrapped curves are numerically unchanged, but their knots are now exactly the quote
maturities (the extra `t = 0` knot is gone), so a curve has one knot rate per quote.

### Failed optimizer fits throw `FitConvergenceError`

Every optimizer-backed `fit` now checks the solver's return code and throws a
`FitConvergenceError` (with the solver's `retcode`) instead of returning the
unfitted starting model.

### Flat-forward extrapolation beyond the last knot (changed numbers)

DataInterpolations-backed curves (`Spline.Linear()`, `Quadratic()`, `Cubic()`,
`PCHIP()`, `Akima()`, `BSpline(d)`) no longer continue their final interpolation
piece beyond the last knot. By default they now hold the last discrete forward,
`(zₙtₙ - zₙ₋₁tₙ₋₁)/(tₙ - tₙ₋₁)`, constant there, which keeps discount factors
continuous at the last knot and stops the end polynomial from driving the tail
(continuing it, or even holding its end slope's forward, can give extreme or
negative long-end forwards).
**Zero rates and present values beyond the last knot change** for every such
curve and fit; values up to the last knot do not. For a linear bootstrap of
`ZCBYield.([0.02, 0.025, 0.031, 0.036], [1, 2, 5, 10])` the 30-year continuous
zero rate moves from 5.47% to 3.86% (−161 bp; the 30-year discount factor rises
from 0.194 to 0.314). `Spline.MonotoneConvex()`, the `ZeroRateCurve` default,
keeps its boundary forward and is unchanged.

Pass `extrapolation = :extension` to `Yield.Spline`, `ZeroRateCurve` or `fit` to
keep the previous values. The other policies are
`:flat_zero`, `:linear` and `Yield.FlatForwardAt(rate)`, which takes a
`FinanceCore.Rate` such as `Continuous(0.035)` (a bare number throws). See the
migration guide.

### Quote conventions

- `OISYield` builds annual-pay par swaps beyond one year (was quarterly), matching
  SOFR, €STR, and SONIA overnight index swaps.
- `ParSwapYield` and `InterestRateSwap` require an explicit `frequency`.
- `ParYield` throws an `ArgumentError` when an explicit `frequency` conflicts with a
  `Periodic` rate's own compounding; previously the keyword was ignored.
- Every `frequency` input (`par`, `ParYield`, `ParSwapYield`, `InterestRateSwap`, `FX.ParBasisSwap`,
  `Bond.Fixed`, `Bond.Floating`, `Option.Cap`, `Option.Floor`, `Option.Swaption`) takes an integer
  or a `Periodic`. `par` threw for a `Periodic`, `FX.ParBasisSwap` for an integer, and the bonds took
  no integer. Contracts store a `Periodic`. A non-integer number, which `Cap`, `Floor` and
  `Swaption` accepted, and a `Continuous` bond frequency are a `MethodError`.

See the migration guide for upgrade steps.

### `TransformedYield` removed

The `Yield.TransformedYield` alias, deprecated in 6.1, is removed. Use `Yield.TenorShift`.

### Constructor errors

`Yield.NelsonSiegel`, `Yield.NelsonSiegelSvensson`, `Yield.CairnsPritchard` and
`Yield.CairnsPritchardExtended` throw a `DomainError` whose value is the offending parameters; the
message was passed as the value. `Yield.SmithWilson` with `u` and `qb` of different lengths throws an
`ArgumentError` (was a `DomainError`).

### `CompositeYield` accepts only `+` and `-`

`curve1 + curve2` and `curve1 - curve2` multiply and divide the curves' discount factors, so
every interval factor of the result is the product or quotient of the components' and the
composition commutes with `ForwardStarting`. `Yield.CompositeYield(a, b, op)` with any other
`op` (for example `max`, or `*` of two zero rates) now throws a `MethodError`: such an operation
builds a new curve from zero rates measured from time 0 rather than composing the two curves.
For a pointwise transformation of one curve's zero rates, use a `TenorShift`
(`curve + ((z, t) -> ...)`), such as `curve + ((z, t) -> max(z, Continuous(0.0)))` to floor the
zero rate. Ordering rates with `max` needs FinanceCore 2.6, which FinanceModels now requires.

### Interval factors that don't underflow

For the built-in curves, `discount(curve, from, to)`, `accumulation(curve, from, to)` and
`forward(curve, from, to)` are now computed from the cumulative log-discount L(t) = −log D(t) at
the two endpoints, rather than as a ratio of discount factors. The main effects:

- **Far-tail intervals are finite.** For example `discount(Yield.NelsonSiegel(1.0, 0.05, -0.02, 0.01), 20000, 20001)`
  was `NaN` (0/0) and is now `exp(-0.05)`. `ForwardStarting` far into the tail is finite too.
- **Intervals from time 0 are unchanged.** `discount(curve, 0, t)` equals `discount(curve, t)` bit for
  bit, so this change leaves every contract's `present_value` unchanged. Other intervals can move by a few units
  in the last place, and `zero`/`forward` of `SmithWilson`, `ForwardStarting` and the short-rate
  models by a few more (they no longer round-trip through the discount factor).
- **Empty intervals.** `discount(curve, t, t)` is exactly 1, also at `t = Inf`.
- **Composite curves at infinity.** `discount(a + b, Inf)` (and `-`, scaling and `ForwardStarting`)
  combines the components' long-run behavior before taking the limit, so long-run forwards that
  cancel leave their finite intercept: a flat-forward `ZeroRateCurve` minus a `Constant` at its
  tail forward tends to a finite factor rather than `NaN`. Components with a closed-form tail are
  `ZeroRateCurve`/`Yield.Spline`, `MonotoneConvex` and `Constant`; any other curve contributes its
  zero rate at infinity, as the sum of zero rates did before. A zero rate that tends to ±Inf says
  the log-discount grows faster than linearly but not how fast, so against a `:linear` tail of the
  other sign the limit is unsupported and returns `NaN` rather than a guess.
- **Smith–Wilson** intervals are exp(−ufr·(to − from))·(1 + s(to))/(1 + s(from)). That is exact for either sign
  of the discount factor (a fit to arbitrary prices can make it negative) and finite in the far
  tail; `discount(sw, t)` is unchanged.
- **Custom curves** still need only `discount(curve, t)`, and their intervals stay the ratio
  D(to)/D(from). `forward(curve, 0, t)` is now consistent with that for a curve with D(0) ≠ 1
  (previously it assumed D(0) = 1).
- **Composite and scaled curves** take their components' intervals, combined: each component keeps
  its own form (a custom curve's ratio, Smith–Wilson's far-tail-stable ratio), and an infinite
  endpoint comes from the combined tail.
- **`forward(curve, from, to)`** is the interval's log-discount per unit time, taken by the same
  rule as `discount(curve, from, to)`. On a Smith–Wilson curve, or a custom curve with negative
  discount factors, it therefore exists where both factors are negative (it was a `DomainError`),
  and on composite, scaled and
  `ForwardStarting` curves it can move by a few units in the last place.

### Time derivatives at `t = 0`

`ForwardDiff` derivatives with respect to time at exactly `t = 0`, such as
`ForwardDiff.derivative(t -> discount(curve, t), 0.0)` or a derivative in the start of
`discount(curve, from, to)`, were `NaN` for `Yield.MonotoneConvex` (the `ZeroRateCurve` default),
`NelsonSiegel` and `NelsonSiegelSvensson`, and for composites, scaled curves and yield shifts over
them. Their zero rates had a removable 0/0 at 0, which a dual time skips past. They are now exact:

- `MonotoneConvex` computes its cumulative log-discount directly instead of multiplying its zero
  rate back by `t`, which moves some discount factors in the last bit. Over its first interval its
  zero rate uses a divided form of the Hagan–West integral, which is also more accurate for very
  short maturities (the previous form lost digits as `t → 0`).
- `NelsonSiegel` and `NelsonSiegelSvensson` take their loadings near `t = 0` from Taylor series
  (see "Short-end limits").

A curve without its own `zero` (Smith–Wilson, Vasicek, CIR, `ForwardStarting`, custom curves) has
only L(t)/t. Its zero rate at 0 is the limit, the short rate, but has no time derivative there: the
zero rate, and a yield shift over it, throw a `DomainError` for a time derivative at 0 instead of
returning `NaN`. Its discount factor has one.

## v6.4.0

### `Spline.BSpline` fitted values changed on non-uniform tenor grids

The only change in this release is the move from DataInterpolations 8 to 9 (#293).
That bump silently changed what `Spline.BSpline(d)` produces whenever the knot
tenors are not equally spaced, which includes every standard CMT/Treasury grid.
Fits on equally spaced tenors are bit-identical to v6.3.0.

**Mechanism.** DataInterpolations 8 evaluated `BSplineInterpolation` as
`S(p(t))`: the maturity `t` was first mapped piecewise-linearly onto an equally
spaced parameter grid (one parameter value per knot), and the degree-`d` spline
was built in that parameter space. FinanceModels passed the `:Uniform`
parameter-vector option. In effect, `BSpline(d)` was a degree-`d` spline in
*knot index*, warped back to maturity. Where two neighbouring tenor intervals
differ in width the warp has a slope break, so the zero curve had a derivative
kink and the instantaneous forward rate jumped at that knot. On the CMT grid
below the v6.3.0 `BSpline(4)` forward curve jumps by roughly −63 bps at the 10y
knot; `BSpline(3)` by −71 bps.

DataInterpolations 9 removed the parameter vector. The spline is now built and
evaluated directly in maturity with de Boor averaged knots, so `BSpline(d)` is
what its name says: a C^(d−1) piecewise polynomial in `t`. Forwards are
continuous at every knot. The old curve cannot be reproduced; the concept no
longer exists upstream.

**Consequence.** A true degree-4 interpolant across tenors spanning 1 month to
30 years oscillates between the long knots. With the representative CMT quotes

```julia
tenors = [1/12, 2/12, 3/12, 6/12, 1, 2, 3, 5, 7, 10, 20, 30]
quotes = [0.0530,0.0528,0.0525,0.0515,0.0490,0.0450,0.0430,0.0420,0.0425,0.0435,0.0465,0.0455]
c = fit(Spline.BSpline(4), CMTYield.(quotes, tenors), Fit.Bootstrap())
```

the fitted curve reprices its own 20y quote with an error of −20.8 bps
(v6.3.0: +1.0 bps) and the instantaneous forward at the 20y knot is negative.
`BSpline(3)` on the same grid improves, from 1.0 bps to 0.2 bps at 20y.
`BSpline(2)`, `Linear`, `Cubic`, `PCHIP`, `Akima` and `MonotoneConvex` are
unaffected or slightly better.

**What to do.**

- If you pinned curve values from a `BSpline` fit on unequally spaced tenors,
  re-baseline; the change is expected.
- Prefer `Spline.BSpline(3)` (or `Cubic`, `PCHIP`, `MonotoneConvex`) for
  Treasury-style grids. Degree 4 and above on strongly non-uniform tenors will
  oscillate; that is inherent to a global interpolating spline and not a bug.
