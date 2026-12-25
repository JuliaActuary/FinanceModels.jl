module Yield
import ..AbstractModel
import ..FinanceCore
import ..Spline as Sp
import ..ReadOnlyVector
import ..DataInterpolations
import ..Bond: coupon_times, __regular_schedule, __par_coupon, ZCBPrice, ZCBYield, CMTYield, OISYield, ParYield
import ..__implicit_root, ..__primal, ..__ad_depth, ..__evalpoly_exact, ..__float_eltype, ..__continuous, ..__frequency
import ..__strong_zero_mul, ..__strong_zero_log, ..__wexp, ..__decay_integral
import ..__fields_equal, ..__hash_fields
import ..ForwardDiff
import ..Roots
import ..Accessors
import ..Compat
import ..__PrimalResidual

using ..FinanceCore: Continuous, Periodic, discount, accumulation, forward, pv, AbstractContract

export discount, zero, forward, par, implied_quote, quote_shift, pv, instantaneous_forward, knot_rates, knot_tenors, reconstruct
Compat.@compat public force_of_interest

abstract type AbstractYieldModel <: AbstractModel end

include("Yield/Interface.jl")
include("Yield/LogTail.jl")
include("Yield/Constant.jl")
include("Yield/KnotGrid.jl")
include("Yield/InterpolatedCurves.jl")
include("Yield/Extrapolation.jl")
include("Yield/Kinks.jl")
include("Yield/DataInterpolationsCurve.jl")
include("Yield/ConstantForward.jl")
include("Yield/ExponentialForward.jl")
include("Yield/SmithWilson.jl")
include("Yield/NelsonSiegelSvensson.jl")
include("Yield/CairnsPritchard.jl")
include("Yield/MonotoneConvex.jl")
include("Yield/ZeroRateCurve.jl")
include("Yield/ImpliedQuote.jl")
include("Yield/Blend.jl")
include("Yield/Composition.jl")
include("Yield/YieldShifts.jl")
include("Yield/QuoteShift.jl")

# The curves that hold other curves are equal when their fields are, as the curves they hold are.
for T in (:CompositeYield, :ScaledYield, :ForwardStarting, :ExponentialForward, :Blend, :TenorShift, :ProjectedShift)
    @eval begin
        Base.:(==)(a::$T, b::$T) = __fields_equal(==, a, b)
        Base.isequal(a::$T, b::$T) = __fields_equal(isequal, a, b)
        Base.hash(c::$T, h::UInt) = __hash_fields(c, hash($(QuoteNode(T)), h))
    end
end

end
