using FinanceModels
using Documenter
using DocumenterCodeBlocks

makedocs(;
    modules = [FinanceModels, FinanceCore],
    authors = "Alec Loudenback <alecloudenback@gmail.com> and contributors",
    repo = Remotes.GitHub("JuliaActuary", "FinanceModels.jl"),
    sitename = "FinanceModels.jl",
    format = Documenter.HTML(;
        prettyurls = get(ENV, "CI", "false") == "true",
        canonical = "https://docs.juliaactuary.org/FinanceModels/stable/",
        assets = String[]
    ),
    pages = [
        "Home" => "index.md",
        "Guide" => [
            "Introduction" => "introduction.md",
            "Models, Valuation, and Fitting" => "models.md",
            "Stochastic Models" => "stochastic.md",
            "Interpolation Methods" => "interpolation.md",
            "Fitting a Curve to a Bond Portfolio" => "bond_portfolio_fit.md",
            "EIOPA Risk-free Curves" => "eiopa.md",
            "Sensitivities Through Calibration" => "calibration_sensitivities.md",
            "Contracts" => "contracts.md",
            "Rates" => "Rates.md",
            "Yield Curve Arithmetic" => "yield_arithmetic.md",
            "Foreign Exchange" => "fx.md",
            "Migration Guide" => "migration.md",
        ],
        "Modules" => [
            "FinanceModels" => "API/FinanceModels.md",
            "FinanceCore" => "API/FinanceCore.md",
            "Spline" => "API/Spline.md",
            "Fit" => "API/Fit.md",
            "Yield" => "API/Yield.md",
            "Bond" => "API/Bond.md",
            "Equity" => "API/Equity.md",
            "FX" => "API/FX.md",
            "Option" => "API/Option.md",
            "Volatility" => "API/Volatility.md",
            "ShortRate" => "API/ShortRate.md",
        ],
        "FAQs" => "faq.md",
        "Extensions" => "extensions.md",
    ],
    plugins = [CodeBlocks()]
)

deploydocs(;
    repo = "github.com/JuliaActuary/FinanceModels.jl"
)
