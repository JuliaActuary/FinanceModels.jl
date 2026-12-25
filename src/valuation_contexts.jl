"""
    Models(model, store)
    Models(model; index = model)

A valuation context: the model that values contracts, and the models they read by key.
`model` discounts (`discount(ctx, t)`) and prices (`valuation_model(ctx)`); the models a contract
reads by key, such as the index curve of a `Bond.Floating` or the FX model of an `FX.Converted` leg,
come from `store` (`ctx[key]`), any collection indexed by key (a `Dict` or a `NamedTuple`).
`Models(model; index)` returns `index` for every key. `Models(curve)` is its single-curve case, with
`index = curve`.

Any model is a valuation context of its own: `present_value(curve, bond)` discounts on `curve`, and
`present_value(bsm, call)` prices on `bsm`. `Models` adds the models read by key:

```julia
curve = Yield.Constant(0.04)
swap = InterestRateSwap(curve, 5.0; frequency = 1)
present_value(Models(curve), swap)   # approximately zero
present_value(Models(ois; index = sofr), swap)
present_value(Models(ois, Dict("SOFR" => sofr, "EURUSD" => fx)), portfolio)
collect(Projection(swap, Models(curve)))   # its cashflows
```
"""
struct Models{M, S} <: AbstractModel
    model::M
    store::S
end
Models(model; index = model) = Models(model, __EveryKey(index))

# The store of `Models(model; index)`: `index` under every key.
struct __EveryKey{I}
    index::I
end
Base.getindex(s::__EveryKey, key) = s.index

for T in (:Models, :__EveryKey)
    @eval begin
        Base.:(==)(a::$T, b::$T) = __fields_equal(==, a, b)
        Base.isequal(a::$T, b::$T) = __fields_equal(isequal, a, b)
        Base.hash(m::$T, h::UInt) = __hash_fields(m, hash($(QuoteNode(T)), h))
    end
end

Base.getindex(m::Models, key) = m.store[key]
# An FX model reports in its quote currency, also as the model of `Models` (see `__denomination`)
__denomination(m::Models{<:FX.Forwards}) = __denomination(m.model)
FinanceCore.discount(m::Models, t...) = FinanceCore.discount(m.model, t...)

"""
    valuation_model(ctx)

The model that values contracts in the valuation context `ctx`: the `model` of a [`Models`](@ref)
context, and any other model itself. A contract with a closed-form value reads the model it needs
through it, so that the formula applies alike to `present_value(model, c)` and to
`present_value(Models(model, store), c)`:

```julia
FinanceCore.present_value(ctx, c::MyOption) = FinanceModels.closed_form(valuation_model(ctx), c)
FinanceModels.closed_form(m::MyModel, c::MyOption) = ...
```
A context whose model does not price the contract fails in the formula, with a `MethodError`. See
[`closed_form`](@ref FinanceModels.closed_form).
"""
valuation_model(m::Models) = m.model
valuation_model(m) = m

# FinanceModels' closed-form contracts, valued by the context's model (`closed_form`).
const __ClosedFormContract = Union{
    Option.EuroCall, Option.EuroPut, Option.ZCBCall, Option.ZCBPut, Option.Cap, Option.Floor, Option.Swaption,
}
FinanceCore.present_value(ctx, c::__ClosedFormContract) = closed_form(valuation_model(ctx), c)
