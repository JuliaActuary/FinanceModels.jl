# SmithWilson
## Originally developed by kasperrisager


using ..LinearAlgebra
using ..FinanceCore

"""
    Yield.SmithWilson(u, qb; ufr=ufr, α=α)
    Yield.SmithWilson(;ufr=ufr, α=α)

    
Create a yield curve object that implements the Smith-Wilson interpolation/extrapolation scheme.

To calibrate a curve, you generally want to construct the object without the `u` and `qb` arguments and call [`fit`](@ref FinanceModels.fit) in conjunction with Quotes (`fit` requires no third parameter for SmithWilson curves). See **Examples** for what this looks like.
Positional arguments to construct a curve:
- A curve can be with `u` is the timepoints coming from the calibration, and `qb` is the internal parameterization of the curve that ensures that the calibration is correct. Users may prefer the other constructors but this mathematical constructor is also available.

The curve keeps its own copies of `u` and `qb`, as read-only vectors: it stores terms computed from `u`, so they cannot be written to afterwards. To change a parameter, rebuild the curve, with the constructor or with `Accessors.@set` (`@set curve.α = 0.2`, `@set curve.qb[1] = 0.5`). Two curves are equal (`==`, `isequal`) when `u`, `qb`, `ufr` and `α` are.

Required keyword arguments:

- `ufr` is the Ultimate Forward Rate, the forward interest rate to which the yield curve tends: a number, read as continuously compounded, or a `Rate`, converted to its continuously compounded value. The `ufr` field holds that number.
- `α` is the parameter that governs the speed of convergence towards the Ultimate Forward Rate. It can be typed with `\\alpha[TAB]`

# Examples

```julia
times = [1.0, 2.5, 5.6]
prices = [0.9, 0.7, 0.5]
qs = ZCBPrice.(prices, times)

ufr = 0.03
α = 0.1

model = fit(Yield.SmithWilson(ufr=ufr, α=α), qs)
```

# Extended Help

## References

- [Smith-Wilson Yields Curves](http://gli.lu/2017/12/smith-wilson-yield-curves/)
- [A Technical Note on the Smith-Wilson Method](http://www.ressources-actuarielles.net/EXT/ISFA/fp-isfa.nsf/2b0481298458b3d1c1256f8a0024c478/bd689cce9bb2aeb5c1257998001ede2b/\$FILE/A_Technical_Note_on_the_Smith-Wilson_Method_100701.pdf)

"""
struct SmithWilson{TU <: AbstractVector, TQb <: AbstractVector, U, A, K <: AbstractVector} <: AbstractYieldModel
    u::TU
    qb::TQb
    ufr::U
    α::A
    # Per knot, the parts of `__H(α, uᵢ, t)` that do not depend on `t` (see `__smith_wilson_s`).
    _knots::K

    # The inner constructor checks that the vector lengths match, stores the ufr as a continuous
    # number, and keeps `u` and `qb` as read-only vectors of its own: `_knots` is computed from `u`
    # here, so a later write to it would leave them stale, and `qb` is owned alike.
    function SmithWilson(u::AbstractVector, qb::AbstractVector, ufr, α::A) where {A}
        if length(u) != length(qb)
            throw(ArgumentError("SmithWilson: u and qb must have equal lengths, got $(length(u)) and $(length(qb))"))
        end
        z = __continuous(ufr)
        u, qb = __owned(u), __owned(qb)
        knots = [(α * uᵢ, sinh(-α * uᵢ), exp(-α * uᵢ)) for uᵢ in u]
        return new{typeof(u), typeof(qb), typeof(z), A, typeof(knots)}(u, qb, z, α, knots)
    end
end

# `_knots` is derived: the properties are the constructor's arguments, and reconstruction (by
# `Accessors.@set`, for one) goes through the constructor, which computes it again. As for the knot
# curves, a patch to `_knots` or to an unknown key is a MethodError, and
# `setproperties(sw, getproperties(sw)) == sw`.
Base.propertynames(sw::SmithWilson, private::Bool = false) =
    private ? fieldnames(typeof(sw)) : (:u, :qb, :ufr, :α)
Accessors.ConstructionBase.getproperties(sw::SmithWilson) = (; sw.u, sw.qb, sw.ufr, sw.α)
__reconstruct_smith_wilson(; u, qb, ufr, α) = SmithWilson(u, qb, ufr, α)
Accessors.ConstructionBase.setproperties(sw::SmithWilson, patch::NamedTuple) =
    __reconstruct_smith_wilson(; merge(Accessors.ConstructionBase.getproperties(sw), patch)...)
Accessors.ConstructionBase.constructorof(::Type{<:SmithWilson}) = (u, qb, ufr, α, _...) -> SmithWilson(u, qb, ufr, α)

# Structural equality on the construction inputs, from which `_knots` is rebuilt. `isequal` is
# fieldwise so that `isequal(a, b)` implies `hash(a) == hash(b)`.
Base.:(==)(a::SmithWilson, b::SmithWilson) = a.u == b.u && a.qb == b.qb && a.ufr == b.ufr && a.α == b.α
Base.isequal(a::SmithWilson, b::SmithWilson) =
    isequal(a.u, b.u) && isequal(a.qb, b.qb) && isequal(a.ufr, b.ufr) && isequal(a.α, b.α)
Base.hash(sw::SmithWilson, h::UInt) = hash(sw.α, hash(sw.ufr, hash(sw.qb, hash(sw.u, hash(:SmithWilson, h)))))

# Print the construction call, which rebuilds an equal curve.
function Base.show(io::IO, sw::SmithWilson)
    print(io, "Yield.SmithWilson(")
    show(io, collect(sw.u))
    print(io, ", ")
    show(io, collect(sw.qb))
    print(io, "; ufr = ")
    show(io, sw.ufr)
    print(io, ", α = ")
    show(io, sw.α)
    return print(io, ")")
end


function SmithWilson(u, qb; ufr, α)
    return SmithWilson(u, qb, ufr, α)
end

# uninitialized rates used for `fit`
function SmithWilson(; ufr, α)
    return SmithWilson(Float64[], Float64[]; ufr, α)
end


function SmithWilson(times::AbstractVector, cashflows::AbstractMatrix, prices::AbstractVector; ufr, α)
    Q = Diagonal(exp.(-__continuous(ufr) * times)) * cashflows
    q = vec(sum(Q, dims = 1))  # We want q to be a column vector
    QHQ = Q' * __H(α, times) * Q
    b = QHQ \ (prices - q)
    Qb = Q * b
    return SmithWilson(times, Qb; ufr = ufr, α = α)
end

# D(t) = exp(-ufr·t)·(1 + s(t)) with s(t) = Σ __H(α, uᵢ, t)·qbᵢ (0 at t = 0), accumulated in a loop.
# A knot's kernel is
#
#   uᵢ < t:  α·uᵢ + exp(-α·t)·sinh(-α·uᵢ) = aᵢ + exp(-α·t)·sᵢ
#   uᵢ ≥ t:  α·t + exp(-α·uᵢ)·sinh(-α·t) = α·t + eᵢ·sinh(-α·t)
#
# with (aᵢ, sᵢ, eᵢ) = (α·uᵢ, sinh(-α·uᵢ), exp(-α·uᵢ)) stored in `_knots`, so a discount factor takes
# one `exp` and one `sinh` however many knots there are, where calling `__H` took both for every
# knot. The cases are told apart by αuᵢ < αt, which are floats also where uᵢ or t is a `Rational`
# (see `__knot_time`). These are `__H`'s operations in its order, and qbᵢ multiplies the kernel last,
# as it did, so the sum is `__H`'s to the bit. Fitted to arbitrary prices, 1 + s can be negative, and
# so can the discount factor.
function __smith_wilson_s(sw::SmithWilson, t)
    αt = sw.α * t
    decay, growth = exp(-αt), sinh(-αt)
    s = __smith_wilson_term(sw, 1, αt, decay, growth)
    @inbounds for i in 2:length(sw.u)
        s += __smith_wilson_term(sw, i, αt, decay, growth)
    end
    return s
end
Base.@propagate_inbounds function __smith_wilson_term(sw, i, αt, decay, growth)
    a, sh, e = sw._knots[i]
    return (a < αt ? a + decay * sh : αt + e * growth) * sw.qb[i]
end

function FinanceCore.discount(sw::SmithWilson, t)
    isempty(sw.u) && return exp(-sw.ufr * t)
    return exp(-sw.ufr * t) * (1 + __smith_wilson_s(sw, t))
end

# The interval factor exp(-ufr·(to − from))·(1 + s(to))/(1 + s(from)) is exact for either sign of
# 1 + s and stays finite where both discount factors underflow. s(0) = 0, so from an exact 0 (every
# present value) it is `discount(sw, to)` and needs one sum; a time dual at 0 still takes the ratio.
function FinanceCore.discount(sw::SmithWilson, from, to)
    d = exp(-sw.ufr * (to - from))
    if !isempty(sw.u)
        g = 1 + __smith_wilson_s(sw, to)
        d *= iszero(from) ? g : g / (1 + __smith_wilson_s(sw, from))
    end
    return from == to ? one(d) : d
end

# L(t) = ufr·t − log1p(s(t)), for `zero` and `forward`; it is undefined where 1 + s ≤ 0 (a DomainError).
__log_discount(sw::SmithWilson, t) = isempty(sw.u) ? sw.ufr * t : sw.ufr * t - log1p(__smith_wilson_s(sw, t))

# L(to) − L(from) as the log of the interval factor above: real wherever that factor is positive,
# including where both discount factors are negative, and finite in the far tail. From an exact 0 it
# needs one sum, as the factor does.
function __log_interval(sw::SmithWilson, from, to)
    L = sw.ufr * (to - from)
    isempty(sw.u) && return L
    g = 1 + __smith_wilson_s(sw, to)
    return L - log(iszero(from) ? g : g / (1 + __smith_wilson_s(sw, from)))
end


"""
    __H_ordered(α, t_min, t_max)

The Smith-Wilson H function with ordered arguments (for better performance than using min and max).
"""
@inline function __H_ordered(α, t_min, t_max)
    return α * t_min + exp(-α * t_max) * sinh(-α * t_min)
end

"""
    __H(α, t1, t2)

The Smith-Wilson H function implemented in a faster way.
"""
@inline function __H(α, t1::T, t2::T) where {T}
    return t1 < t2 ? __H_ordered(α, t1, t2) : __H_ordered(α, t2, t1)
end

__H(α, t1, t2) = __H(α, promote(t1, t2)...)

__H(α, t1vec::AbstractVector, t2vec::AbstractVector) = [__H(α, t1, t2) for t1 in t1vec, t2 in t2vec]

# The matrix of one vector of dates, as `__H(α, tvec, tvec)`. The three terms of `__H_ordered` that
# depend on one date, α·t, exp(-α·t) and sinh(-α·t), are computed once per date rather than for
# every element, and each element adds them in `__H_ordered`'s order, so the matrix is the same to
# the bit.
function __H(α, tvec::AbstractVector)
    terms = map(t -> (t, α * t, exp(-α * t), sinh(-α * t)), tvec)
    return [__H_terms(x, y) for x in terms, y in terms]
end

@inline function __H_terms((t1, a1, e1, s1), (t2, a2, e2, s2))
    return t1 < t2 ? a1 + e2 * s1 : a2 + e1 * s2
end
