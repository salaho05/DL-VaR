# Deep Learning for Value-at-Risk

**Do GANs actually beat classical models at forecasting market risk?**
A leakage-free comparison of 10 Value-at-Risk / Expected Shortfall methods on real S&P 500 portfolios (2010–2025), from historical simulation and GARCH to conditional GANs and neural quantile regression.

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![PyTorch](https://img.shields.io/badge/PyTorch-GAN%20%7C%20cGAN%20%7C%20QR--NN-EE4C2C?logo=pytorch&logoColor=white)
![Optuna](https://img.shields.io/badge/Optuna-TPE-2C5BB4)
![arch](https://img.shields.io/badge/arch-GARCH-4B8BBE)
![Kaggle](https://img.shields.io/badge/Run%20on-Kaggle-20BEFF?logo=kaggle&logoColor=white)
![License](https://img.shields.io/badge/License-MIT-green)

---

## TL;DR

| Question | Answer from the data |
|---|---|
| Does an unconditional GAN learn the return distribution? | **Yes** — Kolmogorov–Smirnov not rejected (p = 0.52), good 5% quantile. |
| Is its VaR usable? | **No** — like historical simulation, its violations **cluster in crises**: independence test failed on **100%** of portfolios at 5%. |
| Does conditioning on market state fix it? | **Yes** — a conditional GAN with **conformal calibration** passes the conditional-coverage test on **87%** of portfolios (best of all 10 methods), vs 13% uncalibrated. |
| Does deep learning beat a simple volatility-scaled benchmark? | **No** — no network is significantly better than FHS-EWMA (Diebold–Mariano) on **any** portfolio; the most accurate model is still **AR-GARCH**. |

> **Takeaway:** most of the gain comes from *scaling by volatility*, not from the neural network. A negative result, reported honestly — and the reason the benchmark choice matters.

![Coverage vs accuracy](figures/00_coverage_vs_accuracy.png)

*Top-left is best (accurate and well-calibrated). Unconditional methods (orange) cluster at the bottom: right number of violations, wrong timing.*

---

## Why this project

VaR is the loss threshold that should only be exceeded with probability α on a given day. Many papers show GANs reproducing the *distribution* of returns and conclude they make better risk models. But a risk model is not judged on its histogram — it is judged on **when** it fails. This project tests that claim properly:

- **real data**, not simulations;
- **survivorship-bias control** (point-in-time universe);
- **strict out-of-sample protocol** (tuning on 2018–2019, testing on 2020–2025, never the reverse);
- a **strong, simple benchmark** (FHS-EWMA) that uses the same volatility scaling as the neural models, so the network's own contribution is isolated;
- **statistical significance** of differences (Diebold–Mariano), not just point estimates.

## Data

| Item | Value |
|---|---|
| Universe | S&P 500 constituents **as of 1 Jan 2010** ([FinRL-Trading](https://github.com/AI4Finance-Foundation/FinRL-Trading) historical constituents) → 499 stocks |
| Prices | Yahoo Finance adjusted close via `yfinance`, 2010–2025 |
| Kept | 322 stocks with ≥ 98% price coverage (177 excluded → residual survivorship bias, risk likely *under*-estimated) — see [`data/universe_report.txt`](data/universe_report.txt) |
| Returns | daily log-returns, 3,989 trading days; incomplete days dropped (never zero-filled) |
| Portfolios | equal-weight, 10 / 50 / 100 stocks, 100 random draws per size (seed 42) — composition in [`data/portfolios_composition.csv`](data/portfolios_composition.csv) |
| Evaluated | first **5 portfolios per size = 15 portfolios**, identical for all methods |
| Test period | **2 Jan 2020 → 30 Dec 2025 (1,507 days)** — includes the COVID crash, 2022 rate hikes, April 2025 tariff shock |

## Methods

| Family | Method | Idea |
|---|---|---|
| Unconditional | Historical simulation | empirical quantile of the last 250 days |
| | Normal / Student-t | parametric quantile on 250-day mean & std (ν re-estimated every 60 days) |
| | **GAN** | MLP generator/discriminator (64-64, LeakyReLU) learns the standardized 250-day window; VaR/ES from 50,000 samples; retrained every 20 days |
| Conditional econometric | AR(1)-GARCH(1,1)-t | volatility clustering model, refit every 60 days |
| | **FHS-EWMA** (benchmark) | filtered historical simulation: residuals scaled by RiskMetrics EWMA volatility (λ = 0.94) |
| Conditional deep learning | **cGAN** | conditional GAN on EWMA-standardized residuals, conditioned on 4 market-state features known at t−1 |
| | **QR-NN** | neural quantile regression with non-crossing 5% / 1% outputs (pinball loss) |
| | **cGAN-cal, QR-NN-cal** | + split-conformal shift computed only on past days (no leakage) |

Conditioning features: `log(σ_EWMA / σ_250)`, `log(σ_20 / σ_250)`, previous residual `ε_{t−1}` and `|ε_{t−1}|`.
Networks are retrained every 60 days on the last 1,000 days with **early stopping** on validation pinball loss; hyper-parameters tuned with **Optuna (TPE)** on 2018–2019 only.

### Evaluation

| Level | Tools |
|---|---|
| VaR coverage | Kupiec POF, Christoffersen independence (IF) and conditional coverage (CC) |
| ES coverage | Acerbi–Székely Z₁ and Z₂ (critical value simulated), McNeil–Frey bootstrap test |
| Accuracy | pinball loss (VaR), FZ0 joint VaR–ES loss (Fissler–Ziegel / Patton–Ziegel–Chen) |
| Significance | Diebold–Mariano vs FHS-EWMA with Newey–West variance |

See [`docs/methodology.md`](docs/methodology.md) for formulas.

## Results

### VaR at 5% (15 portfolios, 2020–2025)

| Method | Violation rate | POF pass | IF pass | **CC pass** | Pinball ×10³ | DM better / worse vs FHS |
|---|---|---|---|---|---|---|
| Historical | 5.36% | 100% | **0%** | 0% | 1.819 | 0% / 0% |
| Normal | 4.82% | 100% | **0%** | 7% | 1.832 | 0% / 0% |
| Student-t | 5.69% | 93% | **0%** | 0% | 1.785 | 0% / 0% |
| GAN | 5.39% | 100% | **0%** | 13% | 1.796 | 0% / 0% |
| AR-GARCH | 6.28% | 33% | 73% | 27% | **1.502** | **80%** / 0% |
| FHS-EWMA | 5.43% | 100% | 60% | 73% | 1.604 | — |
| cGAN | 6.87% | 13% | 87% | 13% | 1.694 | 0% / 20% |
| **cGAN-cal** | 5.68% | 93% | 80% | **87%** | 1.758 | 0% / 67% |
| QR-NN | 5.95% | 73% | 80% | 60% | 1.703 | 0% / 40% |
| QR-NN-cal | 5.97% | 73% | **93%** | 80% | 1.741 | 0% / 60% |

### VaR at 1%

Every method under-estimates extreme risk (1.4%–2.6% violations instead of 1%). FHS-EWMA is closest (1.38%, POF passed on 93% of portfolios); FHS-EWMA and cGAN-cal tie for the best CC pass rate (40%). Full table: [`results/05_final_summary.csv`](results/05_final_summary.csv).

### Expected Shortfall

| α | Best ES method | Z₂ pass | McNeil–Frey pass |
|---|---|---|---|
| 5% | **FHS-EWMA** (only method reliable on all portfolios) | 100% | 100% |
| 1% | **FHS-EWMA** | 67% | 80% |

All other methods have negative Z₂ (risk under-estimated). AR-GARCH has the best FZ0 score but fails the Z₂ test — accurate day-to-day, too optimistic on average.

> ⚠️ The **cGAN's mean FZ0 is not interpretable** (> 10⁴): on some days the generator collapses and forecasts a *positive* 5% VaR and an ES close to zero; FZ0 divides by the ES, so the loss explodes. This is a genuine failure mode of the cGAN, kept visible in the results rather than hidden.

### Mean rank (1 = best)

| Method | Pinball 5% | Pinball 1% | FZ0 5% | FZ0 1% |
|---|---|---|---|---|
| **AR-GARCH** | **1.00** | **1.27** | **1.27** | **1.40** |
| FHS-EWMA | 2.20 | 2.07 | 2.13 | 1.73 |
| cGAN | 4.27 | 3.87 | 6.67 | 5.80 |
| QR-NN | 4.13 | 5.27 | — | — |
| cGAN-cal | 6.27 | 4.27 | 5.27 | 4.00 |
| QR-NN-cal | 5.60 | 4.60 | — | — |
| GAN | 7.53 | 7.53 | 4.13 | 5.00 |
| Historical | 8.40 | 7.67 | 4.27 | 4.33 |

### The March 2020 crash

![COVID crash](figures/05_covid_crash_2020.png)

1% VaR violations on portfolio P50_000, Feb–Jun 2020 (≈1 expected): **GAN 10, historical 9, AR-GARCH 4, FHS-EWMA 3, cGAN-cal 2**. Unconditional VaRs only drift down as losses enter the 250-day window, then stay frozen for months; conditional models react the next day. cGAN-cal pays for its low count with very conservative forecasts (down to −28% in a day in April 2020).

<details>
<summary><b>More figures</b></summary>

| | |
|---|---|
| ![](figures/01_ewma_volatility.png) | ![](figures/03_gan_fit_losses_qqplot.png) |
| EWMA volatility and standardized residuals | GAN training losses, density and QQ-plot |
| ![](figures/03_gan_var_p50.png) | ![](figures/04_conditioning_control.png) |
| GAN VaR vs historical VaR (clustered violations) | Observed vs predicted 5% residual quantile by feature bin, 3 seeds |
| ![](figures/04_violation_rates_all_methods.png) | ![](figures/05_portfolio_size_alpha_5.png) |
| Violation rates across portfolios | Test pass rates by portfolio size (α = 5%) |

</details>

## Why the networks don't win

- **Very little tail data**: a 1,000-day window holds ~50 observations below the 5% quantile and ~10 below the 1% quantile — too few to learn how the quantile moves with 4 features.
- **Regime shift**: the cGAN beat FHS-EWMA by 8% in pinball loss on the calm 2018–2019 validation period; the test period contains shocks absent from validation.
- **GAN instability**: the learned conditional effect varies strongly across seeds (between-seed std of the predicted quantile 0.187 for cGAN vs 0.078 for QR-NN), and the generator occasionally produces degenerate forecasts.
- **A strong benchmark**: FHS-EWMA already combines volatility scaling with a non-parametric residual distribution — exactly what the networks try to learn.

## Repository structure

```
DL-VaR/
├── notebooks/
│   ├── 01_data_universe_portfolios.ipynb        # point-in-time universe, prices, portfolios
│   ├── 02_classical_var_backtesting.ipynb       # historical, normal, Student-t, AR-GARCH + Kupiec/Christoffersen
│   ├── 03_unconditional_gan.ipynb               # GAN VaR/ES, sanity check on a known law
│   ├── 04_conditional_gan_qrnn.ipynb            # cGAN, QR-NN, conformal calibration, Optuna
│   └── 05_expected_shortfall_final_comparison.ipynb  # ES tests, FZ0, Diebold–Mariano, final ranking
├── results/        # all backtest tables (CSV)
├── figures/        # figures used in this README
├── data/           # portfolio composition + survivorship report (raw prices not versioned)
├── docs/methodology.md
└── scripts/make_summary_figure.py
```

## Reproduce

The notebooks were written for **Kaggle** (CPU only, 4 cores) and run in order; each one saves its day-by-day forecasts so the last notebook can recompute every test on aligned series.

1. Create a Kaggle dataset with `sp500_historical_constituents.csv` from FinRL-Trading.
2. Run `01` with *Internet ON* (Yahoo download) → `portfolios.parquet`, `portfolios_composition.csv`.
3. Run `02` → `03` → `04` → `05`, adding the previous notebooks' outputs as inputs (`Add Input → Notebook Output Files`). Input paths are set in the first code cell of each notebook.

| Notebook | Runtime (15 portfolios) |
|---|---|
| 02 classical VaR | 2 min |
| 03 GAN | 18 min |
| 04 Optuna + cGAN/QR-NN | 4 + 24 min |
| 05 final comparison | ~2 min |

Locally: `pip install -r requirements.txt` and replace the `/kaggle/...` paths.

## Limitations

- 15 portfolios (5 per size) sharing stocks and market shocks: pass rates measure robustness, they are not independent tests. The code is parameterised to scale to 300.
- Residual survivorship bias (177 stocks of the 2010 universe excluded).
- Low power of ES tests at 1% (~15 expected violations).
- Hyper-parameters tuned on one portfolio and one validation period.

## Next steps

Conformal calibration of AR-GARCH (best accuracy, weak coverage) · pooled training across portfolios to get more tail data · ensembling generators to stabilise the cGAN · scaling to all 300 portfolios.

## References

Goodfellow et al. (2014) *Generative Adversarial Nets* · Mirza & Osindero (2014) *Conditional GANs* · Kupiec (1995) · Christoffersen (1998) *Evaluating Interval Forecasts* · Acerbi & Székely (2014) *Backtesting Expected Shortfall* · McNeil & Frey (2000) · Fissler & Ziegel (2016) · Patton, Ziegel & Chen (2019) · Diebold & Mariano (1995) · Barone-Adesi et al. (1999) *Filtered Historical Simulation* · Romano, Patterson & Candès (2019) *Conformalized Quantile Regression*.

## Author

**Salaheddine Masmoudi** — Decision Science & Operations Research, INSEA (Rabat) · [GitHub @salaho05](https://github.com/salaho05)

Project inspired by an INSEA internship report on GAN-based VaR, extended to a larger market, a leakage-free protocol and a broader evaluation framework.
