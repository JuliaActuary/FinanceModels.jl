using ForwardDiff

@testset "SmithWilson" begin

    ufr = 0.03
    α = 0.1
    u = [5.0, 7.0]
    qb = [2.3, -1.2]

    # Basic behaviour
    sw = Yield.SmithWilson(u, qb; ufr = ufr, α = α)
    @test sw.ufr == ufr
    @test sw.α == α
    @test sw.u == u
    @test sw.qb == qb
    @test_throws ArgumentError Yield.SmithWilson(u, [2.4, -3.4, 8.9], ufr = ufr, α = α)

    # Empty u and Qb should result in a flat yield curve
    # Use this to test methods expected from <:AbstractYieldCurve
    # Only discount and zero are explicitly implemented, so the others should follow automatically
    sw_flat = Yield.SmithWilson(Float64[], Float64[]; ufr = ufr, α = α)
    @test discount(sw_flat, 10.0) == exp(-ufr * 10.0)
    @test accumulation(sw_flat, 10.0) ≈ exp(ufr * 10.0)
    @test zero(sw_flat, 8.0) ≈ Continuous(ufr)
    @test discount.(sw_flat, [5.0, 10.0]) ≈ exp.(-ufr .* [5.0, 10.0])
    @test forward(sw_flat, 5.0, 8.0) ≈ Continuous(ufr)

    # A trivial Qb vector (=0) should result in a flat yield curve
    ufr_curve = Yield.SmithWilson(u, [0.0, 0.0]; ufr = ufr, α = α)
    @test discount(ufr_curve, 10.0) == exp(-ufr * 10.0)

    # A single payment at time 4, zero interest
    curve_with_zero_yield = Yield.SmithWilson([4.0], reshape([1.0], 1, 1), [1.0]; ufr = ufr, α = α)
    @test discount(curve_with_zero_yield, 4.0) == 1.0

    # In the long end it's still just UFR
    @test forward(curve_with_zero_yield, 1000.0, 2000.0) ≈ Continuous(ufr)

    # Three maturities have known discount factors
    times = [1.0, 2.5, 5.6]
    prices = [0.9, 0.7, 0.5]
    qs = ZCBPrice.(prices, times)


    curve_three = fit(Yield.SmithWilson(ufr = ufr, α = α), qs)
    @test [pv(curve_three, q.instrument) for q in qs] ≈ prices

    # Two cash flows with payments at three times
    prices = [1.0, 0.9]
    times = [1.0, 2.5, 5.6]
    cfs = [
        0.1 0.1
        1.1 0.1
        0.0 1.1
    ]
    qs = [Quote(q[1], Cashflow.(q[2], times)) for q in zip(prices, eachcol(cfs))]
    curve_nondiag = Yield.SmithWilson(times, cfs, prices; ufr = ufr, α = α)
    @test transpose(cfs) * discount.(curve_nondiag, times) ≈ prices
    curve_nondiag = fit(Yield.SmithWilson(ufr = ufr, α = α), qs)
    @test transpose(cfs) * discount.(curve_nondiag, times) ≈ prices

    # Round-trip zero coupon quotes
    zcq_times = [1.2, 4.5, 5.6]
    zcq_prices = [1.0, 0.9, 1.2]
    qs = ZCBPrice.(zcq_prices, zcq_times)
    sw_zcq = fit(Yield.SmithWilson(ufr = ufr, α = α), qs)
    @testset "ZeroCouponQuotes round-trip" for idx in 1:length(zcq_times)
        @test discount(sw_zcq, zcq_times[idx]) ≈ zcq_prices[idx]
    end

    # Round-trip swap quotes
    maturities = [1.2, 2.5, 3.6]
    coupon = [-0.02, 0.3, 0.04]
    frequency = Periodic.(2)
    qs = Quote.(
        ones(length(maturities)),
        Bond.Fixed.(coupon, frequency, maturities)
    )

    sw_swq = fit(Yield.SmithWilson(ufr = ufr, α = α), qs)
    swq_payments, swq_times = FinanceModels.cashflows_timepoints(qs)
    # rows are the sorted payment times across contracts; one contract's payments at a time are summed
    mixed_payments, mixed_times = FinanceModels.cashflows_timepoints([[Cashflow(0.5, 2.0), Cashflow(1.0, 1.0), Cashflow(0.25, 2.0)], [Cashflow(3.0, 3.0), Cashflow(2.0, 1.0)]])
    @test mixed_times == [1.0, 2.0, 3.0]
    @test mixed_payments isa Matrix{Float64}
    @test mixed_payments == [1.0 2.0; 0.75 0.0; 0.0 3.0]
    big_payments, _ = FinanceModels.cashflows_timepoints([Cashflow(big"1.000000000000000000000000000001", 1.0)])
    @test eltype(big_payments) == BigFloat
    @test big_payments[1] == big"1.000000000000000000000000000001"
    dual_amount = ForwardDiff.Dual(1.0, 1.0)
    dual_payments, _ = FinanceModels.cashflows_timepoints([Cashflow(dual_amount, 1.0)])
    @test dual_payments[1] == dual_amount
    # amounts at the same time are summed in floating point, keeping their numeric type
    int_payments, _ = FinanceModels.cashflows_timepoints([[Cashflow(Int8(100), 1.0), Cashflow(Int8(100), 1.0)]])
    @test eltype(int_payments) == Float64
    @test int_payments == fill(200.0, 1, 1)
    big_sum, _ = FinanceModels.cashflows_timepoints([[Cashflow(big"0.1", 1.0), Cashflow(big"0.2", 1.0)]])
    @test eltype(big_sum) == BigFloat
    @test big_sum[1] == big"0.1" + big"0.2"
    dual_sum, _ = FinanceModels.cashflows_timepoints([[Cashflow(dual_amount, 1.0), Cashflow(dual_amount, 1.0)]])
    @test dual_sum[1] == 2 * dual_amount
    # maturities of several number types become one, so the curve's knots are concretely typed
    mixed = [ZCBPrice(0.97, 1), ZCBPrice(0.93, 2.0), ZCBPrice(0.9, 5 // 2)]
    @test FinanceModels.cashflows_timepoints(mixed)[2] isa Vector{Float64}
    floats = [ZCBPrice(0.97, 1.0), ZCBPrice(0.93, 2.0), ZCBPrice(0.9, 2.5)]
    unfitted = Yield.SmithWilson(ufr = 0.03, α = 0.1)
    @test typeof(fit(unfitted, mixed)) == typeof(fit(unfitted, floats))
    @test fit(unfitted, mixed) == fit(unfitted, floats)
    # a Float32 maturity does not round the others, and exact ones stay exact
    narrow = [ZCBPrice(0.97, 1.0f0), ZCBPrice(exp(-1.0), 100 // 3)]
    @test discount(fit(unfitted, narrow), 100 // 3) ≈ exp(-1.0) rtol = 1.0e-13
    @test FinanceModels.cashflows_timepoints([ZCBPrice(0.97, 1), ZCBPrice(0.9, 100 // 3)])[2] == [1, 100 // 3]
    # an empty quote set keeps a concrete amount type; an untyped one has none and gives Float64
    @test eltype(first(FinanceModels.cashflows_timepoints(Cashflow{Float32, Float64}[]))) == Float32
    @test eltype(first(FinanceModels.cashflows_timepoints(Cashflow{BigFloat, Float64}[]))) == BigFloat
    @test eltype(first(FinanceModels.cashflows_timepoints(Any[]))) == Float64
    # payments at -0.0 and 0.0 are at the same instant, so they share a row
    @test FinanceModels.cashflows_timepoints([[Cashflow(1.0, 0.0), Cashflow(2.0, -0.0)]]) == (fill(3.0, 1, 1), [0.0])
    # the matrix is assembled behind a call that knows the cashflows' type
    bonds = [q.instrument for q in ParYield.([0.04, 0.02, 0.04], [1, 4, 4])]
    payments, payment_times = @inferred FinanceModels.__cashflows_timepoints(map(collect, bonds))
    @test (payments, payment_times) == FinanceModels.cashflows_timepoints(bonds)
    @test payments isa Matrix{Float64} && payment_times isa Vector{Float64} && payment_times == 0.5:0.5:4.0
    @test vec(sum(payments; dims = 1)) ≈ [1.04, 1.08, 1.16]
    @testset "SwapQuotes round-trip" for swapIdx in 1:length(coupon)
        @test sum(discount.(sw_swq, swq_times) .* swq_payments[:, swapIdx]) ≈ 1.0
    end
    @testset "SW ForwardStarting" begin
        fwd_time = 1.0
        fwd = Yield.ForwardStarting(sw_swq, fwd_time)

        @test discount(fwd, 3.7) ≈ discount(sw_swq, fwd_time, fwd_time + 3.7)
    end

    # Round-trip bullet bond quotes (reuse data from swap quotes)
    bbq_prices = [1.3, 0.1, 4.5]
    qs = Quote.(
        bbq_prices,
        Bond.Fixed.(coupon, frequency, maturities)
    )
    sw_bbq = fit(Yield.SmithWilson(ufr = ufr, α = α), qs)
    @testset "BulletBondQuotes round-trip" for bondIdx in 1:length(bbq_prices)
        @test sum(discount.(sw_bbq, swq_times) .* swq_payments[:, bondIdx]) ≈ bbq_prices[bondIdx]
    end

    @testset "coupon sensitivities" begin
        # the closed-form fit carries dual coupon amounts through the cashflow matrix
        coupon_curve(x) = fit(Yield.SmithWilson(ufr = ufr, α = α), [Quote(1.0, Bond.Fixed(x, Periodic(2), 2.0))])
        coupon_discount(x) = discount(coupon_curve(x), 3.0)
        d = ForwardDiff.derivative(coupon_discount, 0.04)
        @test ForwardDiff.value(coupon_discount(ForwardDiff.Dual(0.04, 1.0))) ≈ coupon_discount(0.04) rtol = 1.0e-14
        @test d ≈ (coupon_discount(0.04 + 1.0e-6) - coupon_discount(0.04 - 1.0e-6)) / 2.0e-6 rtol = 1.0e-8
        # at 256 bits a BigFloat central difference is exact far below Float64 precision
        big_d = setprecision(BigFloat, 256) do
            x, h = big(0.04), big"1e-30"
            (coupon_discount(x + h) - coupon_discount(x - h)) / 2h
        end
        @test d ≈ big_d rtol = 1.0e-12

        # each quote's coupon moves its own column of the matrix
        swap_discount(c) = discount(fit(Yield.SmithWilson(ufr = ufr, α = α), Quote.(1.0, Bond.Fixed.(c, frequency, maturities))), 5.0)
        big_grad = setprecision(BigFloat, 256) do
            c, h = big.(coupon), big"1e-30"
            map(eachindex(c)) do i
                e = h .* (eachindex(c) .== i)
                (swap_discount(c .+ e) - swap_discount(c .- e)) / 2h
            end
        end
        @test ForwardDiff.gradient(swap_discount, coupon) ≈ big_grad rtol = 1.0e-11
    end


    # EIOPA risk free rate (no VA), 31 August 2021.
    # https://www.eiopa.europa.eu/sites/default/files/risk_free_interest_rate/eiopa_rfr_20210831.zip
    eiopa_output_qb = [
        -0.595565345863908
        -0.0744222471345392
        -0.341931819876824
        1.54054875814153
        -2.15552046042343
        0.735592907522219
        1.89365225129089
        -2.7592777311624
        2.24893737130629
        -1.51625404117395
        0.192848596238174
        1.13410725406271
        0.00153268224642171
        0.00147942301778158
        -1.85022125156483
        0.00336230229850928
        0.00324546553910162
        0.00313268874430658
        0.00302383083427276
        1.36047951448615
    ]
    eiopa_output_u = 1:20
    eiopa_ufr = log(1.036)
    eiopa_α = 0.133394
    sw_eiopa_expected = Yield.SmithWilson(eiopa_output_u, eiopa_output_qb; ufr = eiopa_ufr, α = eiopa_α)

    eiopa_eurswap_maturities = [1:12; 15; 20]
    # Reverse engineered from output curve. This is the full precision of market quotes.
    eiopa_eurswap_rates = [
        -0.00615, -0.00575, -0.00535, -0.00485, -0.00425, -0.00375, -0.003145,
        -0.00245, -0.00185, -0.00125, -0.000711, -0.00019, 0.00111, 0.00215,
    ]
    eiopa_eurswap_quotes = Quote.(1.0, Bond.Fixed.(eiopa_eurswap_rates, Periodic(1), eiopa_eurswap_maturities))
    sw_eiopa_actual = fit(Yield.SmithWilson(ufr = eiopa_ufr, α = eiopa_α), eiopa_eurswap_quotes)

    @testset "Match EIOPA calculation" begin
        @test sw_eiopa_expected.u ≈ sw_eiopa_actual.u
        @test sw_eiopa_expected.qb ≈ sw_eiopa_actual.qb
    end
end

@testset "Smith-Wilson ufr: a continuous number or a Rate" begin
    # a `Rate` is converted to its continuous value (a Periodic ufr gave a wrong zero rate, and
    # discount threw)
    times = [1.0, 2.5, 5.6]
    qs = ZCBPrice.([0.9, 0.7, 0.5], times)
    z = rate(Continuous(Periodic(0.03, 1)))
    ref = fit(Yield.SmithWilson(ufr = z, α = 0.1), qs)
    for ufr in (Periodic(0.03, 1), Continuous(z))
        @test Yield.SmithWilson(ufr = ufr, α = 0.1).ufr === z
        @test discount(Yield.SmithWilson(ufr = ufr, α = 0.1), 7.0) == exp(-7z)
        fitted = fit(Yield.SmithWilson(ufr = ufr, α = 0.1), qs)
        @test fitted.ufr === z && fitted.qb == ref.qb
        @test zero(fitted, 30.0) == zero(ref, 30.0) && discount(fitted, 30.0) == discount(ref, 30.0)
        @test Yield.SmithWilson(fitted.u, fitted.qb; ufr, α = 0.1).ufr === z
    end
    cm, ts = FinanceModels.cashflows_timepoints(qs)
    prices = [q.price for q in qs]
    @test Yield.SmithWilson(ts, cm, prices; ufr = Periodic(0.03, 1), α = 0.1).qb ==
        Yield.SmithWilson(ts, cm, prices; ufr = z, α = 0.1).qb
    @test rate(zero(Yield.SmithWilson(ufr = Periodic(0.03, 1), α = 0.1), 5.0)) ≈ log(1.03) rtol = 1.0e-14
end

@testset "Smith-Wilson knot terms" begin
    # `discount` sums terms stored per knot; the reference sums the kernel H over the knots, with
    # the same operations in the same order, so the two agree to the bit
    H(α, u, t) = α * min(u, t) + exp(-α * max(u, t)) * sinh(-α * min(u, t))
    reference(sw, t) = exp(-sw.ufr * t) * (1 + sum(H(sw.α, u, t) * q for (u, q) in zip(sw.u, sw.qb)))
    times = [0.5, 1.0, 2.5, 5.6, 10.0, 20.0]
    sw = fit(Yield.SmithWilson(ufr = 0.035, α = 0.12), ZCBPrice.([0.99, 0.975, 0.93, 0.84, 0.72, 0.5], times))
    for t in (0.0, 0.25, 0.5, 1.0, 3.0, 5.6, 20.0, 20.5, 60.0, 150.0, -1.0)
        @test discount(sw, t) === reference(sw, t)
    end
    # a large knot term that the kernel keeps finite: qb multiplies the kernel last
    far = Yield.SmithWilson([700.0], [1.0e5]; ufr = 0.03, α = 1.0)
    @test isfinite(discount(far, 701.0)) && discount(far, 701.0) === reference(far, 701.0)
    @test discount(sw, 3) === discount(sw, 3.0)
    @test discount(sw, 2.0, 7.0) ≈ reference(sw, 7.0) / reference(sw, 2.0) rtol = 1.0e-14
    @test rate(zero(sw, 7.0)) ≈ -log(reference(sw, 7.0)) / 7.0 rtol = 1.0e-13
    # derivatives in time, between knots and at one, and in the fitted prices, ufr and α
    for t in (3.0, 5.6)
        @test ForwardDiff.derivative(t -> discount(sw, t), t) ≈ ForwardDiff.derivative(t -> reference(sw, t), t) rtol = 1.0e-12
    end
    curve(p) = Yield.SmithWilson([1.0, 5.0, 10.0], [1.0 0 0; 0 1.0 0; 0 0 1.0], p[1:3]; ufr = p[4], α = p[5])
    p = [0.98, 0.86, 0.7, 0.03, 0.1]
    @test ForwardDiff.gradient(p -> discount(curve(p), 7.3), p) ≈ ForwardDiff.gradient(p -> reference(curve(p), 7.3), p) rtol = 1.0e-12

    # the curve holds its own read-only copies of the vectors its terms come from
    u, qb = [5.0, 7.0], [2.3, -1.2]
    sw = Yield.SmithWilson(u, qb; ufr = 0.03, α = 0.1)
    d = discount(sw, 6.0)
    qb[1] = 100.0
    u[2] = 9.0
    @test sw.u == [5.0, 7.0] && sw.qb == [2.3, -1.2] && discount(sw, 6.0) == d
    @test_throws CanonicalIndexError sw.qb[1] = 1.0
    @test_throws CanonicalIndexError sw.u[1] = 1.0
    # a rebuilt curve has its own terms
    sw_α = @set sw.α = 0.2
    @test sw_α.α == 0.2 && sw_α.qb == sw.qb
    @test discount(sw_α, 6.0) ≈ reference(sw_α, 6.0) rtol = 1.0e-14
    sw_qb = @set sw.qb[1] = 0.5
    @test sw_qb.qb == [0.5, -1.2]
    @test discount(sw_qb, 6.0) ≈ reference(sw_qb, 6.0) rtol = 1.0e-14
    @test discount(sw, 6.0) == d
    # any vectors: a range of times, integer times
    @test discount(Yield.SmithWilson(5:2:7, [2.3, -1.2]; ufr = 0.03, α = 0.1), 6.0) == d
    @test propertynames(sw) == (:u, :qb, :ufr, :α)
    @test repr(sw) == "Yield.SmithWilson([5.0, 7.0], [2.3, -1.2]; ufr = 0.03, α = 0.1)"
    @test repr(Yield.SmithWilson(ufr = 0.03, α = 0.1)) == "Yield.SmithWilson(Float64[], Float64[]; ufr = 0.03, α = 0.1)"

    # curves built from equal inputs are equal, and so is a rebuilt one
    CB = Accessors.ConstructionBase
    same = Yield.SmithWilson([5.0, 7.0], [2.3, -1.2]; ufr = 0.03, α = 0.1)
    @test sw == same && isequal(sw, same) && hash(sw) == hash(same)
    @test CB.setproperties(sw, CB.getproperties(sw)) == sw
    @test CB.constructorof(typeof(sw))(CB.getfields(sw)...) == sw
    @test sw_α != sw && !isequal(sw_α, sw)
    @test isequal(Yield.SmithWilson([5.0], [-0.0]; ufr = 0.03, α = 0.1), Yield.SmithWilson([5.0], [0.0]; ufr = 0.03, α = 0.1)) == false
    @test_throws MethodError CB.setproperties(sw, (; β = 1.0))
    # and the printed call rebuilds it, in its number types
    sw32 = Yield.SmithWilson(Float32[5, 7], Float32[2.3, -1.2]; ufr = 0.03f0, α = 0.1f0)
    @test repr(sw32) == "Yield.SmithWilson(Float32[5.0, 7.0], Float32[2.3, -1.2]; ufr = 0.03f0, α = 0.1f0)"
    @test Core.eval(@__MODULE__, Meta.parse(repr(sw32))) == sw32
end

@testset "Smith-Wilson kernel matrix" begin
    # The matrix of one vector of dates computes each date's terms once; its elements are the
    # kernel's, to the bit, for unsorted and repeated dates, mixed number types and a dual α.
    H = FinanceModels.Yield.__H
    for α in (0.1, 1.2, ForwardDiff.Dual(0.1, 1.0)), dates in ([0.5, 1.0, 2.5, 30.0], [3.0, 1.0, 2.0, 1.0, 0.25], Real[1, 2.5, 3], 1:4, [5.0])
        matrix = H(α, dates)
        @test typeof(matrix) == typeof(H(α, dates, dates))
        @test all(matrix .=== H(α, dates, dates))
        @test all(matrix[i, j] === H(α, dates[i], dates[j]) for i in eachindex(dates), j in eachindex(dates))
    end
end
