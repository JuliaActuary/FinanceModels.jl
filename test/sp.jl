using ForwardDiff

# Cashflows
@testset "Cashflows" begin
    c = Cashflow(1.0, 1.0)

    p = Projection(c)

    @test collect(p) == [c]
    @test collect(c) == [c]
end

# fixed bonds
@testset "Fixed Bonds" begin
    c = Bond.Fixed(0.05, Periodic(1), 3.0)
    p = Projection(c)

    @test collect(p) == [Cashflow(0.05, 1.0), Cashflow(0.05, 2.0), Cashflow(1.05, 3.0)]
    @test collect(c) == [Cashflow(0.05, 1.0), Cashflow(0.05, 2.0), Cashflow(1.05, 3.0)]
    # non-whole maturity: the short first stub accrues its actual length (0.5y)
    @test collect(Bond.Fixed(0.05, Periodic(1), 2.5)) == [Cashflow(0.025, 0.5), Cashflow(0.05, 1.5), Cashflow(1.05, 2.5)]
    @test collect(Bond.Fixed(0.05, Periodic(1), 1)) == [Cashflow(1.05, 1.0)]

    @test pv(Yield.Constant(0.05), Bond.Fixed(0.05, Periodic(1), 3.0)) ≈ 1.0
    @test pv(Yield.Constant(0.05), collect(p)) ≈ 1.0
end

@testset "Quote IRR" begin
    bond = Bond.Fixed(0.05, Periodic(1), 3.0)
    bond_quote = Quote(1.0, bond)
    @test rate(irr(bond_quote)) ≈ 0.05 atol = 1.0e-10

    price = pv(Yield.Constant(0.04), bond)
    bond_quote_at_price = Quote(price, bond)
    @test rate(irr(bond_quote_at_price)) ≈ 0.04 atol = 1.0e-10

    cashflow_quote = Quote(0.95, Cashflow(1.0, 1.0))
    @test rate(irr(cashflow_quote)) ≈ (1 / 0.95 - 1) atol = 1.0e-10

    semi_bond = Bond.Fixed(0.05, Periodic(2), 2.0)
    semi_bond_quote = Quote(1.0, semi_bond)
    expected_rate = rate(convert(Periodic(1), Rate(semi_bond.coupon_rate, semi_bond.frequency)))
    @test rate(irr(semi_bond_quote)) ≈ expected_rate atol = 1.0e-10
    @test irr(semi_bond_quote).compounding == Periodic(1)

    # the derivative with respect to the price is the reciprocal of the price's derivative with
    # respect to the annual yield, -Σ tᵢ cᵢ (1 + y)^(-tᵢ - 1)
    long_bond = Bond.Fixed(0.05, Periodic(2), 30.0)
    y = rate(irr(Quote(0.97, long_bond)))
    dprice = -sum(cf.time * cf.amount * (1 + y)^(-cf.time - 1) for cf in collect(long_bond))
    @test ForwardDiff.derivative(p -> rate(irr(Quote(p, long_bond))), 0.97) ≈ 1 / dprice rtol = 1.0e-12
    # a dual price and plain coupons make one concrete vector of cashflows for `irr`
    dual_price = ForwardDiff.Dual(0.97, 1.0)
    @test isconcretetype(eltype(FinanceModels.__priced_cashflows(dual_price, 0.0, collect(long_bond))))
    @test FinanceModels.__priced_cashflows(0.97, 0.0, Any[Cashflow(1.0, 1.0)]) == [Cashflow(-0.97, 0.0), Cashflow(1.0, 1.0)]
end

@testset "AbstractArray of contracts" begin
    c = Bond.Fixed(0.05, Periodic(1), 3.0)
    p = Projection([c, c])
    @test length(collect(p)) == 6
    @test pv(Yield.Constant(0.0), [c, c]) ≈ 2.3
    p = Projection([c, c |> Map(-)])
    @test length(collect(p)) == 6
    @test pv(Yield.Constant(0.0), [c, c |> Map(-)]) ≈ 0.0


end
@testset "Floating Bonds" begin
    p = Projection(
        Bond.Floating(0.02, Periodic(1), 3.0, "SOFR"),
        Dict("SOFR" => Yield.Constant(0.05)),
        CashflowProjection(),
    )

    @test all(collect(p) .≈ [Cashflow(0.07, 1.0), Cashflow(0.07, 2.0), Cashflow(1.07, 3.0)])
end

@testset "Floating Bond: fix-in-advance" begin
    # A non-flat curve discriminates the two possible conventions:
    #   in-advance: coupon paid at t uses forward(t - Δ, t)
    #   in-arrears: coupon paid at t uses forward(t, t + Δ)
    base = FinanceModels.ZeroRateCurve(
        [0.02, 0.03, 0.04, 0.05],
        [1.0, 2.0, 3.0, 4.0],
        FinanceModels.Spline.Linear(),
    )
    floater = Bond.Floating(0.0, Periodic(1), 3.0, "BASE")
    p = Projection(floater, Dict("BASE" => base), CashflowProjection())
    cfs = collect(p)

    fwd01 = rate(Periodic(1)(forward(base, 0.0, 1.0)))
    fwd12 = rate(Periodic(1)(forward(base, 1.0, 2.0)))
    fwd23 = rate(Periodic(1)(forward(base, 2.0, 3.0)))
    @test cfs[1].amount ≈ fwd01
    @test cfs[2].amount ≈ fwd12
    @test cfs[3].amount ≈ fwd23 + 1.0
end

@testset "Composite Contracts" begin
    a = Bond.Fixed(0.05, Periodic(1), 3.0)
    b = Bond.Fixed(0.1, Periodic(4), 3.0)
    c = FinanceCore.Composite(a, b)

    p = Projection(c)
    @test collect(p) == [collect(a); collect(b)]


    # a swap value with the same curve used to parameterize should have
    # zero value at inception
    curve = Yield.Constant(0.05)
    swap = InterestRateSwap(curve, 10; frequency = 4)
    proj = Projection(swap, Dict("OIS" => curve), CashflowProjection())
    @test pv(0.04, proj |> collect) ≈ 0.0 atol = 1.0e-12
end

@testset "Transduced Contracts" begin

    @test (Bond.Fixed(0.05, Periodic(1), 3) |> Map(-) |> collect) == [
        Cashflow{Float64, Float64}(-0.05, 1.0),
        Cashflow{Float64, Float64}(-0.05, 2.0),
        Cashflow{Float64, Float64}(-1.05, 3.0),
    ]

    @test (Bond.Fixed(0.05, Periodic(1), 3) |> Map(-) |> Map(x -> x * 2) |> collect) == [
        Cashflow{Float64, Float64}(-0.1, 1.0),
        Cashflow{Float64, Float64}(-0.1, 2.0),
        Cashflow{Float64, Float64}(-2.1, 3.0),
    ]


end

@testset "Fit Models" begin

    @testset "Yield Models" begin
        qs = [
            Quote(1.0, Bond.Fixed(0.05, Periodic(1), 3.0)),
            Quote(1.0, Bond.Fixed(0.07, Periodic(1), 3.0)),
        ]
        @test fit(Yield.Constant(), qs, Fit.Loss(x -> abs2(x))).rate ≈ Yield.Constant(0.0602).rate atol = 1.0e-4

    end

end
@testset "Yield Models" begin
    y = Yield.Constant(0.05)
    @test Yield.discount(y, 5) ≈ 1 / (1.05)^5
end
