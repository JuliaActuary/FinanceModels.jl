# Extending the Core contracts from FinanceCore

### Bonds

"""
The `Bond` module provide a number of fixed-income contracts and related methods.
"""
module Bond
    import ..FinanceCore: Cashflow, Quote, AbstractContract, maturity, Timepoint
    import ..__nominal, ..__frequency, ..__primal
    using ..FinanceCore

    using FinanceCore: Periodic, Continuous, Rate

    export ZCBYield, ZCBPrice, ParSwapYield, ParYield, CMTYield

    abstract type AbstractBond <: AbstractContract end
    maturity(b::AbstractBond) = b.maturity


    """
        ZCBPrice(discount,maturity)
        ZCBPrice(yield::Vector)

    Takes spot/zero discount factors and returns a `Quote` for the cashflow occuring at the given `maturity`.

    Use broadcasting to create a set of quotes given a collection of prices and maturities, e.g. `ZCBPrice.(prices, maturities)`.

    See also [`ZCBYield`](@ref)

    # Examples

    ```julia-repl

    julia> ZCBPrice(0.5,10)
    Quote{Float64, Cashflow{Float64, Int64}}(0.5, Cashflow{Float64, Int64}(1.0, 10))

    julia> ZCBPrice([0.9,0.8,0.75])
    3-element Vector{Quote{Float64, Cashflow{Float64, Int64}}}:
     Quote{Float64, Cashflow{Float64, Int64}}(0.9, Cashflow{Float64, Int64}(1.0, 1))
     Quote{Float64, Cashflow{Float64, Int64}}(0.8, Cashflow{Float64, Int64}(1.0, 2))
     Quote{Float64, Cashflow{Float64, Int64}}(0.75, Cashflow{Float64, Int64}(1.0, 3))
     
    ```

    """
    ZCBPrice(price, time) = Quote(price, Cashflow(1.0, time))


    """
        ZCBYield(yield,maturity)
        ZCBYield(yield::Vector)

    Returns a `Quote` for the cashflow occuring at the given `maturity` and the quoted value is derived from the given `yield`.

    Takes zero (sometimes called "spot") rates. Assumes annual effective compounding (`Periodic(1)``) unless given a `Rate` with a different compounding frequency.

    Use broadcasting to create a set of quotes given a collection of yields and maturities, e.g. `ZCBYield.(yields, maturities)`.

    See also [`ZCBPrice`](@ref)

    # Examples

    ```julia-repl
    julia> ZCBYield(0.05,30)
    Quote{Float64, Cashflow{Float64, Int64}}(0.23137744865585788, Cashflow{Float64, Int64}(1.0, 30))

    julia> ZCBYield(Periodic(0.05,1),30)
    Quote{Float64, Cashflow{Float64, Int64}}(0.23137744865585788, Cashflow{Float64, Int64}(1.0, 30))

    julia> ZCBYield(Continuous(0.05),30)
    Quote{Float64, Cashflow{Float64, Int64}}(0.22313016014842982, Cashflow{Float64, Int64}(1.0, 30))

    julia> ZCBYield([0.04,0.05,0.045])
    3-element Vector{Quote{Float64, Cashflow{Float64, Int64}}}:
     Quote{Float64, Cashflow{Float64, Int64}}(0.9615384615384615, Cashflow{Float64, Int64}(1.0, 1))
     Quote{Float64, Cashflow{Float64, Int64}}(0.9070294784580498, Cashflow{Float64, Int64}(1.0, 2))
     Quote{Float64, Cashflow{Float64, Int64}}(0.8762966040549094, Cashflow{Float64, Int64}(1.0, 3))
    ```
    """
    ZCBYield(yield, time) = Quote(discount(yield, time), Cashflow(1.0, time))


    """
        Bond.Fixed(coupon_rate,frequency,maturity)

    An object representing a fixed coupon bond. `frequency` is a `Periodic` or an integer number of payments per period, stored as a `Periodic`. `coupon_rate` / `frequency` is the actual payment amount for each whole coupon period. A maturity that is not a whole number of periods produces a *short first stub* (the schedule anchors at maturity and counts backward — see `Bond.coupon_times`) which accrues its actual length: the first coupon is `coupon_rate * t₁`.

    `coupon_rate` is a number, the nominal annual rate, or a `Periodic` rate of the bond's frequency, whose nominal rate is used: `Bond.Fixed(Periodic(0.05, 2), Periodic(2), 10)` is `Bond.Fixed(0.05, Periodic(2), 10)`. A rate of another frequency throws an `ArgumentError`, because reading its nominal rate and converting it give different coupons: convert it explicitly. A `Continuous` rate is a `MethodError`. A typed coupon can differ from the number in the last bits, since a `Rate` stores its continuously compounded equivalent. See [Rate conventions](@ref rate-conventions).

    Note that there are a number of convienience constructors which return a Quote for a `Bond.Fixed`: 

    - [`ParYield`](@ref)
    - [`ParSwapYield`](@ref)
    - [`CMTYield`](@ref)
    - [`OISYield`](@ref)

    See also [`FinanceCore.Quote`](@ref).

    # Examples

    ```julia-repl
    julia> Bond.Fixed(0.05,Periodic(2),3)
    FinanceModels.Bond.Fixed{Periodic, Float64, Int64}(0.05, Periodic(2), 3)

    julia> Bond.Fixed(0.05,Periodic(2),3) |> collect
    6-element Vector{Cashflow{Float64, Float64}}:
     Cashflow{Float64, Float64}(0.025, 0.5)
     Cashflow{Float64, Float64}(0.025, 1.0)
     Cashflow{Float64, Float64}(0.025, 1.5)
     Cashflow{Float64, Float64}(0.025, 2.0)
     Cashflow{Float64, Float64}(0.025, 2.5)
     Cashflow{Float64, Float64}(1.025, 3.0)


    julia> ParYield(0.05,10)
    Quote{Float64, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}}(1.0, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}(0.05, Periodic(2), 10))
    ```

    """
    struct Fixed{F <: FinanceCore.Frequency, N <: Real, M <: Timepoint} <: AbstractBond
        coupon_rate::N # annualized; a whole period pays coupon_rate / frequency, a short first stub pays coupon_rate * t₁
        frequency::F
        maturity::M
        function Fixed(coupon_rate::N, frequency, maturity::M) where {N <: Real, M <: Timepoint}
            f = __frequency(frequency)
            return new{typeof(f), N, M}(coupon_rate, f, maturity)
        end
    end

    Fixed(coupon_rate::Rate{<:Any, Periodic}, frequency, maturity) =
        Fixed(__nominal(coupon_rate, frequency), frequency, maturity)

    function Base.isapprox(a::Fixed, b::Fixed)
        return isapprox(a.coupon_rate, b.coupon_rate) && ==(a.frequency, b.frequency) && isapprox(a.maturity, b.maturity)
    end

    """
        Bond.Floating(coupon_rate,frequency,maturity,model_key)

    An object representing a floating coupon bond. `frequency` is a `Periodic` or an integer, as for [`Bond.Fixed`](@ref). (`coupon_rate` + reference rate) / `frequency` is the actual payment amount for each whole coupon period, where the reference rate requires a `Projection` with a key/value pair where the key is the `model_key` argument and the value is the model which produces the reference rate. Coupons fix in advance over each accrual window. A maturity that is not a whole number of periods produces a *short first stub* (see `Bond.coupon_times`) which accrues its actual window `[0, t₁]`: the stub coupon is the reference curve's discount-factor ratio over the stub, minus one, plus `coupon_rate * t₁` — it never references a time before issue.

    `coupon_rate`, the margin over the reference rate, is a number or a `Periodic` rate of the bond's frequency, as for [`Bond.Fixed`](@ref).


    See also [`FinanceCore.Quote`](@ref).

    # Examples

    ```julia-repl
    julia> p = Projection(
            Bond.Floating(0.02, Periodic(1), 3.0, "SOFR"),
            Dict("SOFR" => Yield.Constant(0.05)),  # note the key/value store used for the model in the projection
            CashflowProjection(),
        );

    julia> collect(p)
    3-element Vector{Cashflow{Float64, Float64}}:
        Cashflow{Float64, Float64}(0.07000000000000005, 1.0)
        Cashflow{Float64, Float64}(0.07000000000000005, 2.0)
        Cashflow{Float64, Float64}(1.07, 3.0)
    ```
    """
    struct Floating{F <: FinanceCore.Frequency, N <: Real, M <: Timepoint, K} <: AbstractBond
        coupon_rate::N # annualized spread over the reference rate; accrues like Fixed's coupon_rate
        frequency::F
        maturity::M
        key::K
        function Floating(coupon_rate::N, frequency, maturity::M, key::K) where {N <: Real, M <: Timepoint, K}
            f = __frequency(frequency)
            return new{typeof(f), N, M, K}(coupon_rate, f, maturity, key)
        end
    end

    Floating(coupon_rate::Rate{<:Any, Periodic}, frequency, maturity, key) =
        Floating(__nominal(coupon_rate, frequency), frequency, maturity, key)

    """
        ParYield(yield, maturity; frequency=Periodic(2))
        ParYield(yield::Rate{N,Periodic}, maturity; frequency=yield.compounding)

    Create a `Quote` representing a par bond with the given `yield` and `maturity`. The coupon `frequency` is an integer or a `Periodic`; the default is semi-annual (`Periodic(2)`), the bond-equivalent convention of US Treasury par yields. A `Rate` with `Periodic` compounding sets the frequency itself; passing a different `frequency` with such a rate throws an `ArgumentError`. Convert the rate first, e.g. `Periodic(1)(yield)`, to quote it at another frequency.

    When `maturity` is not a whole number of coupon periods, the backward-anchored schedule (`Bond.coupon_times`) leaves a *short first stub* which accrues its actual length, and the coupon rate is solved so the bond prices to exactly `1.0` at the quoted yield: `c·Σᵢ δᵢ·DF(tᵢ) + DF(T) = 1`, where `δ₁ = t₁` is the stub length and `δᵢ = 1/frequency` otherwise. The sub-period case (`maturity ≤ 1/frequency`) is the single-coupon instance of this rule: the stub pays `accumulation(yield, maturity) - 1`, so `(1 + stub_coupon·maturity) * discount(yield, maturity) = 1.0`. Otherwise, a standard par coupon bond `Quote` with `price = 1.0` is returned.

    Use broadcasting to create a set of quotes: `ParYield.(yields, maturities)`.

    # Examples

    ```julia-repl
    julia> ParYield(0.05, 10)
    Quote{Float64, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}}(1.0, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}(0.05, Periodic(2), 10))

    julia> ParYield(Periodic(0.04, 2), 1//4)  # sub-period maturity → stub-period par bond
    Quote{Float64, FinanceModels.Bond.Fixed{…}}(1.0, FinanceModels.Bond.Fixed{…}(…, Periodic(2), 1//4))
    ```
    """
    function ParYield(yield, maturity; frequency = Periodic(2))
        frequency = __frequency(frequency)
        return ParYield(frequency(yield), maturity)
    end
    function ParYield(yield::Rate{N, T}, maturity; frequency = nothing) where {T <: Periodic, N}
        if !isnothing(frequency) && __frequency(frequency) != yield.compounding
            # Quoting a rate at a different frequency changes its value; never
            # silently prefer one of the two conventions.
            throw(ArgumentError("ParYield received a $(yield.compounding) rate with frequency = $(__frequency(frequency)); convert the rate first, e.g. `$(__frequency(frequency))(yield)`, or omit `frequency`"))
        end
        frequency = yield.compounding
        coupon_rate = if __regular_schedule(maturity, frequency.frequency)
            rate(yield)
        else
            # non-whole maturity: solve the par condition for the schedule's true
            # accrual (short first stub, whole periods after), so the quote is
            # exactly par at its own yield
            __par_coupon(yield, maturity, frequency.frequency)
        end
        return Quote(1.0, Fixed(coupon_rate, frequency, maturity))
    end

    """
        ParSwapYield(yield, maturity; frequency)

    Same as [`ParYield`](@ref) for a par swap's fixed leg. `frequency` is required
    because fixed-leg conventions differ by market: annual for SOFR, €STR, and SONIA
    overnight index swaps, semiannual for legacy USD swaps and several government
    bond markets, and quarterly in some others. Pass an integer or a `Periodic`, e.g.
    `ParSwapYield(0.04, 5; frequency = 1)`.

    See also [`OISYield`](@ref).
    """
    function ParSwapYield(yield, maturity; frequency)
        return ParYield(yield, maturity; frequency)
    end

    """
        CMTYield(yield, maturity)
        CMTYield(yield::Vector)

    Return the `Quote` implied by a US Treasury constant-maturity (par curve) `yield`, a semiannual bond-equivalent yield at every maturity. A `Rate` is converted to that basis.

    - Above six months, the quote is a par bond with semiannual coupons, as [`ParYield`](@ref).
    - At six months or less, `yield` is the coupon `c` of a semiannual bond in its last coupon period, which trades at par plus accrued interest: `(1 + c / 2) * discount(maturity) = 1 + c * (1 / 2 - maturity)`. The `Quote` is the zero-coupon bond with that discount factor.

    This is how the Treasury has [defined its curve](https://home.treasury.gov/policy-issues/financing-the-government/interest-rate-statistics/treasury-yield-curve-methodology) since December 2021. Yields under six months that it published before then match simple interest, `ZCBPrice(1 / (1 + yield * maturity), maturity)`.

    Use broadcasting to create a set of quotes given a collection of yields and maturities, e.g. `CMTYield.(yields, maturities)`.

    See also [`FinanceCore.Quote`](@ref), [`Bond.Fixed`](@ref)

    # Examples

    ```
    julia> CMTYield(0.05,10)
    Quote{Float64, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}}(1.0, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}(0.05, Periodic(2), 10))
    ```
    """
    function CMTYield(yield, maturity)
        y = Periodic(2)(yield)
        maturity > 1 / 2 && return ParYield(y, maturity)
        c = rate(y)
        return Quote((1 + c * (1 / 2 - maturity)) / (1 + c / 2), Fixed(0.0, Periodic(1), maturity))
    end

    """
        OISYield(yield, maturity)

    Returns the `Quote` implied by an overnight index swap rate `yield` for the given `maturity`.
    Maturities of one year or less settle once at maturity. Longer maturities pay annually on both legs,
    matching SOFR (Act/360), €STR (Act/360), and SONIA (Act/365F) overnight index swaps; the rate is
    quoted with annual compounding.

    FinanceModels measures time in year fractions, so day counts are not modeled. A single-payment
    quote discounts at the annual-effective `yield` (`discount(yield, maturity)`); markets quote
    maturities under one year with simple interest, `1 / (1 + yield * maturity)`. The two agree at one
    year. Pass an equivalent annual-effective rate for shorter maturities if the difference matters.

    Use broadcasting to create a set of quotes given a collection of yields and maturities, e.g. `OISYield.(yields, maturities)`.

    See also [`FinanceCore.Quote`](@ref), [`Bond.Fixed`](@ref)

    # Examples

    ```
    julia> OISYield(0.05,10)
    Quote{Float64, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}}(1.0, FinanceModels.Bond.Fixed{Periodic, Float64, Int64}(0.05, Periodic(1), 10))
    ```

    """
    function OISYield(yield, maturity)

        if maturity <= 1
            return Quote(discount(yield, maturity), Fixed(0.0, Periodic(1), maturity))
        else
            # annually settled par swap; ParYield solves any front-stub schedule to par
            return ParYield(Periodic(1)(yield), maturity)
        end
    end

    """
        ForwardYield(yields,times)

    Returns a vector of `Quote` corresponding to the yield at the given forward times.

    # Examples
    ```julia-repl
    julia> FinanceModels.Bond.ForwardYield([0.01,0.02],[1.,3.])
    2-element Vector{Quote{Float64, Cashflow{Float64, Float64}}}:
     Quote{Float64, Cashflow{Float64, Float64}}(0.9900990099009901, Cashflow{Float64, Float64}(1.0, 1.0))
     Quote{Float64, Cashflow{Float64, Float64}}(0.9423223345470445, Cashflow{Float64, Float64}(1.0, 3.0))
    ```
    """
    function ForwardYield(yields, times = eachindex(yields))
        df = 1.0
        t_prior = 0.0
        return map(zip(yields, times)) do (y, t)
            df *= discount(y, t - t_prior)
            t_prior = t
            Quote(
                df,
                Cashflow(1.0, t)
            )
        end
    end

    # Bond utility funcs

    # The number of whole coupon periods in `maturity`, or 0 when it is not a whole number of them. A
    # computed maturity may miss by its rounding: `5 * (1 / 12)` and `10 - 25 / 12` are a few ulps from
    # a whole number of months. The bound, a third of a second for annual coupons, is the one caps,
    # floors and swaptions have (`__check_integer_periods`). A difference that carries a derivative is
    # not rounding: the accrual of a stub of length zero is part of a price's derivative in the maturity.
    function __whole_periods(maturity, frequency)
        periods = maturity * frequency
        n = round(Int, __primal(periods))
        miss = periods - n
        return abs(miss) < 1.0e-8 && iszero(miss - __primal(miss)) ? n : 0
    end

    """
        coupon_times(maturity, frequency)

    Generate coupon times for a bond with the given `maturity` and `frequency`.

    # Arguments
    - `maturity::Real`: The maturity of the bond.
    - `frequency::Real`: The coupon frequency of the bond.

    # Returns
    - An array of coupon times for the bond.

    # Examples
    ```julia-repl
    julia> Bond.coupon_times(10, 2)
    0.5:0.5:10.0
    julia> Bond.coupon_times(Bond.Fixed(0.05,Periodic(4),20))
    0.25:0.25:20.0
    ````
    """
    function coupon_times(maturity, frequency)
        Δt = min(1 / frequency, maturity)
        times = maturity:-Δt:0
        # The last step back can land on issue, where nothing is paid, or within rounding of it.
        n = __whole_periods(maturity, frequency)
        n = n > 0 ? n : length(times) - iszero(last(times))
        return reverse(times[1:n])
    end
    coupon_times(b::AbstractBond) = coupon_times(b.maturity, b.frequency.frequency)

    """
        __regular_schedule(maturity, frequency)

    Whether `maturity` is a whole number of `1/frequency` coupon periods — i.e. the
    backward-anchored schedule from [`coupon_times`](@ref) starts a full period after
    issue and has no short first stub. Both functions take that from `__whole_periods`.
    """
    __regular_schedule(maturity, frequency) = __whole_periods(maturity, frequency) > 0

    """
        __par_coupon(curve, maturity, frequency)

    The annualized coupon rate `c` for which a fixed bond on the [`coupon_times`](@ref)
    schedule — first period accruing its actual length `[0, t₁]`, whole `1/frequency`
    periods thereafter — prices to par on `curve`: `c·Σᵢ δᵢ·DF(tᵢ) + DF(T) = 1`.
    `curve` may be a flat `Rate` or any yield model.
    """
    function __par_coupon(curve, maturity, frequency)
        ts = coupon_times(maturity, frequency)
        annuity = sum(ts) do t
            δ = t == first(ts) ? t : 1 / frequency
            δ * discount(curve, t)
        end
        return (1 - discount(curve, maturity)) / annuity
    end


    for op in (:ZCBPrice, :ZCBYield, :ParYield, :ParSwapYield, :CMTYield)
        @eval $op(x::Vector; kwargs...) = $op.(x, float.(eachindex(x)); kwargs...)
    end


end

"""
    FinanceCore.internal_rate_of_return(q::Quote)

Return the internal rate of return (yield to maturity) implied by the quote's price and cashflows.
"""
function FinanceCore.internal_rate_of_return(q::Quote)
    cashflows = collect(q.instrument)
    time_zero = zero(FinanceCore.timepoint(first(cashflows)))
    rate = FinanceCore.internal_rate_of_return(__priced_cashflows(q.price, time_zero, cashflows))
    return rate
end

# `[Cashflow(-price, time_zero); cashflows]`, in one concrete element type. Concatenation does not
# promote a `Cashflow`'s fields, so a dual price beside plain coupons gave a vector of abstract
# `Cashflow`s, which `irr` handled through run-time dispatch; the coupons are converted to the
# price's number type instead. Cashflows of no one concrete type are concatenated as they are.
function __priced_cashflows(price, time_zero, cashflows::AbstractVector{Cashflow{A, T}}) where {A, T}
    C = Cashflow{promote_type(typeof(-price), A), promote_type(typeof(time_zero), T)}
    out = Vector{C}(undef, length(cashflows) + 1)
    out[1] = C(-price, time_zero)
    for (i, cf) in enumerate(cashflows)
        out[i + 1] = C(cf.amount, cf.time)
    end
    return out
end
__priced_cashflows(price, time_zero, cashflows) = [Cashflow(-price, time_zero); cashflows]

"""
    CommonEquity()

A singleton type representing a unit stock.

See also: [`Option`](@ref).

"""
struct CommonEquity <: FinanceCore.AbstractContract end

"""
Option contracts, including European calls and puts on underlying contracts,
zero-coupon bond options, caps, and floors.

See [`Option.EuroCall`](@ref) and [`Option.EuroPut`](@ref).
"""
module Option
    import ..FinanceCore: AbstractContract, Timepoint, Rate, Periodic
    import ..__nominal, ..__frequency


    """
        EuroCall(contract,strike,maturity)

    A European call option on the given contract with the given strike and maturity.

    # Arguments
     - contract::AbstractContract -  The underlying contract.
     - strike::Real -  The strike price.
     - maturity::Union{Real,Date} -  The maturity of the option.
    """
    struct EuroCall{S <: AbstractContract, K <: Real, M <: Timepoint} <: AbstractContract
        underlying::S
        strike::K
        maturity::M
    end

    """
        EuroPut(contract,strike,maturity)

    A European put option on the given contract with the given strike and maturity.

    # Arguments
     - contract::AbstractContract -  The underlying contract.
     - strike::Real -  The strike price.
     - maturity::Union{Real,Date} -  The maturity of the option.
    """
    struct EuroPut{S <: AbstractContract, K <: Real, M <: Timepoint} <: AbstractContract
        underlying::S
        strike::K
        maturity::M
    end

    """
        ZCBCall(expiry, bond_maturity, strike)

    A European call option on a zero-coupon bond.
    The holder has the right to buy at time `expiry` a ZCB maturing at
    `bond_maturity` for `strike`.
    """
    struct ZCBCall{T <: Real, S <: Real, K <: Real} <: AbstractContract
        expiry::T
        bond_maturity::S
        strike::K
    end

    """
        ZCBPut(expiry, bond_maturity, strike)

    A European put option on a zero-coupon bond.
    The holder has the right to sell at time `expiry` a ZCB maturing at
    `bond_maturity` for `strike`.
    """
    struct ZCBPut{T <: Real, S <: Real, K <: Real} <: AbstractContract
        expiry::T
        bond_maturity::S
        strike::K
    end

    """
        Cap(strike, frequency, maturity)

    An interest rate cap — a portfolio of caplets that pay
    `max(L(Tᵢ₋₁,Tᵢ) - strike, 0) · τ` at each payment date `Tᵢ`,
    where `L` is the simply-compounded forward rate and `τ = 1/frequency`.

    The first caplet resets at time `τ` (the first period's rate is known).

    `frequency` is an integer or a `Periodic`. `strike` is a number or a `Periodic` rate of that
    frequency, as for a [`Bond.Fixed`](@ref FinanceModels.Bond.Fixed) coupon.
    """
    struct Cap{K <: Real, F, M <: Real} <: AbstractContract
        strike::K
        frequency::F
        maturity::M
        function Cap(strike::K, frequency, maturity::M) where {K <: Real, M <: Real}
            f = __frequency(frequency)
            return new{K, typeof(f), M}(strike, f, maturity)
        end
    end
    Cap(strike::Rate{<:Any, Periodic}, frequency, maturity) = Cap(__nominal(strike, frequency), frequency, maturity)

    """
        Floor(strike, frequency, maturity)

    An interest rate floor — a portfolio of floorlets that pay
    `max(strike - L(Tᵢ₋₁,Tᵢ), 0) · τ` at each payment date `Tᵢ`. `frequency` and `strike` are as
    for a [`Option.Cap`](@ref).
    """
    struct Floor{K <: Real, F, M <: Real} <: AbstractContract
        strike::K
        frequency::F
        maturity::M
        function Floor(strike::K, frequency, maturity::M) where {K <: Real, M <: Real}
            f = __frequency(frequency)
            return new{K, typeof(f), M}(strike, f, maturity)
        end
    end
    Floor(strike::Rate{<:Any, Periodic}, frequency, maturity) = Floor(__nominal(strike, frequency), frequency, maturity)

    """
        Swaption(expiry, swap_maturity, strike, frequency; payer=true)

    A European swaption — the right to enter an interest rate swap at `expiry`.
    The underlying swap has payment dates from `expiry + 1/frequency` to
    `swap_maturity`, paying a fixed rate `strike`.

    - `payer=true` (default): right to pay fixed, receive floating
    - `payer=false`: right to receive fixed, pay floating

    `frequency` is an integer or a `Periodic`. `strike` is a number or a `Periodic` rate of that
    frequency, as for a [`Bond.Fixed`](@ref FinanceModels.Bond.Fixed) coupon.
    """
    struct Swaption{T <: Real, M <: Real, K <: Real, F} <: AbstractContract
        expiry::T
        swap_maturity::M
        strike::K
        frequency::F
        payer::Bool
        function Swaption(expiry::T, swap_maturity::M, strike::K, frequency, payer::Bool) where {T <: Real, M <: Real, K <: Real}
            f = __frequency(frequency)
            return new{T, M, K, typeof(f)}(expiry, swap_maturity, strike, f, payer)
        end
    end

    function Swaption(expiry, swap_maturity, strike, frequency; payer = true)
        return Swaption(expiry, swap_maturity, strike, frequency, payer)
    end
    Swaption(expiry, swap_maturity, strike::Rate{<:Any, Periodic}, frequency, payer::Bool) =
        Swaption(expiry, swap_maturity, __nominal(strike, frequency), frequency, payer)

    import ..FinanceCore: maturity
    maturity(c::EuroCall) = c.maturity
    maturity(c::EuroPut) = c.maturity
    maturity(c::ZCBCall) = c.bond_maturity
    maturity(c::ZCBPut) = c.bond_maturity
    maturity(c::Cap) = c.maturity
    maturity(c::Floor) = c.maturity
    maturity(c::Swaption) = c.swap_maturity

end

"""
Forward(time,instrument)

The instrument is relative to the Forward time.
e.g. if you have a `Forward(1.0, Cashflow(1.0, 3.0))` then the instrument is a cashflow that pays 1.0 at time 4.0

A projected instrument also reads its models on that clock: in `Forward(2.0, floater)`, a one-year
floater fixes its coupon on the index rate from time 2 to 3.
"""
struct Forward{T <: FinanceCore.Timepoint, I <: FinanceCore.AbstractContract} <: FinanceCore.AbstractContract
    time::T
    instrument::I
end

FinanceCore.maturity(c::Forward) = c.time + FinanceCore.maturity(c.instrument)


"""
    cashflows_timepoints(contracts)
    cashflows_timepoints(quotes)

Create a matrix of cashflows and a vector of timepoints for a collection of quotes or contracts. Timepoints need not be spaced evenly.

This is used when constructing SmithWilson yield curves.

# Arguments
- `contracts` or `quotes`: A collection of `<:AbstractContract`s or `Quotes`.

# Returns
- A tuple `(m, times)` where `times` is the sorted vector of distinct timepoints and `m[i, j]` is the total amount that contract `j` pays at `times[i]`, in the floating-point type of the amounts (so `BigFloat` and dual-number amounts are kept).

# Examples
```julia-repl
julia> FinanceModels.cashflows_timepoints(ParYield.([0.04,0.02,0.04],[1,4,4]))
([0.02 0.01 0.02; 1.02 0.01 0.02; … ; 0.0 0.01 0.02; 0.0 1.01 1.02], [0.5, 1.0, 1.5, 2.0, 2.5, 3.0, 3.5, 4.0])
```
"""
cashflows_timepoints(qs) = __cashflows_timepoints(map(q -> collect(q), qs))

# The type of the timepoints. Times of several number types, as from quotes at `1` and `2.0`, become
# one, which with a float among them is `Float64` or wider: `Float32` would move a payment at `100 // 3`.
__time_type(ts) = isconcretetype(eltype(ts)) ? eltype(ts) : __widen_float(__eltype(ts))
__widen_float(::Type{T}) where {T} = T
__widen_float(::Type{T}) where {T <: AbstractFloat} = promote_type(T, Float64)

# `cfs` holds each contract's cashflows. Inference gives `collect` of a coupon bond only as one of
# two vector types (a bond without cashflows collects to `Union{}[]`), and so `map` over the
# contracts as a union that includes the abstract `Vector{Vector}`, which does not split. The matrix
# is assembled here, behind a call that knows the vectors' concrete type.
function __cashflows_timepoints(cfs)
    T = __time_type([cf.time for contract_cashflows in cfs for cf in contract_cashflows])
    # A time of -0.0 is the instant 0.0; adding zero makes it so for `unique` and the lookup.
    timepoint(cf) = convert(T, cf.time) + zero(T)
    times = sort!(unique!(T[timepoint(cf) for contract_cashflows in cfs for cf in contract_cashflows]))
    row = Dict(zip(times, eachindex(times)))

    # Keep the amounts' numeric type (BigFloat, dual numbers), but sum in floating point:
    # amounts at the same time accumulate, and a small integer type would wrap. An empty, untyped
    # quote set carries no amount type, and there is no curve here to type the zero matrix by
    # (unlike an empty present value), so it is Float64.
    amounts = [cf.amount for contract_cashflows in cfs for cf in contract_cashflows]
    m = zeros(__float_eltype(amounts), length(times), length(cfs))

    for (q, contract_cashflows) in enumerate(cfs), cf in contract_cashflows
        m[row[timepoint(cf)], q] += cf.amount
    end
    return m, times
end

function cashflows_timepoints(qs::Vector{Q}) where {Q <: Quote}
    return cashflows_timepoints([q.instrument for q in qs])
end

"""
    InterestRateSwap(curve, tenor; frequency, model_key="OIS")

A convenience method for creating an interest rate swap given a curve and a tenor via a `Composite` contract consisting of receiving a [fixed bond](@ref Bond.Fixed) and paying (i.e. the negative of) a [floating bond](@ref Bond.Floating).

The notional is a unit (1.0) amount, and both legs settle `frequency` times per period. `frequency` is an integer or a `Periodic`, and is required because swap conventions differ by market; overnight index swaps on SOFR, €STR, and SONIA settle annually (`frequency = 1`). The fixed rate is the annualized par coupon for the tenor's schedule on `curve`, so the swap prices to zero at inception — including non-whole tenors, whose first period is a short stub accruing its actual length.


A swap reads its index curve under `model_key`: value it with
`present_value(Models(curve), swap)`, and list its cashflows with
`collect(Projection(swap, Dict("OIS" => curve)))`.

# Examples

```julia-repl

julia> curve = Yield.Constant(0.05);

julia> swap = InterestRateSwap(curve, 10; frequency = 4);

julia> Projection(swap,Dict("OIS" => curve),CashflowProjection()) |> collect
80-element Vector{Cashflow{Float64, Float64}}:
Cashflow{Float64, Float64}(0.012272234429039283, 0.25)
Cashflow{Float64, Float64}(0.012272234429039283, 0.5)
⋮
Cashflow{Float64, Float64}(-0.012272234429039353, 9.75)
Cashflow{Float64, Float64}(-1.0122722344290394, 10.0)

```

"""
function InterestRateSwap(curve, tenor; frequency, model_key = "OIS")
    frequency = __frequency(frequency)
    # the annualized par coupon for the tenor's schedule (true accrual on any
    # front stub), so the swap prices to zero at inception for any tenor —
    # `par`'s yield quote is not the coupon on stub schedules
    fixed_rate = Bond.__par_coupon(curve, tenor, frequency.frequency)
    fixed_leg = Bond.Fixed(fixed_rate, frequency, tenor)
    float_leg = Bond.Floating(0.0, frequency, tenor, model_key) |> Map(-)
    return Composite(fixed_leg, float_leg)
end
