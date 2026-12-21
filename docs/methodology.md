# Methodology

Notation: `r_t` daily log-return, `F_{t-1}` information up to the previous day, α ∈ {5%, 1%}.
VaR and ES are expressed **as returns** (negative numbers).

## Risk measures

- **VaR**: `VaR_{α,t} = q_α(r_t | F_{t-1})`, so that `P(r_t ≤ VaR_{α,t} | F_{t-1}) = α`.
  A day with `r_t ≤ VaR_{α,t}` is a **violation**, `I_t = 1{r_t ≤ VaR_{α,t}}`.
- **Expected Shortfall**: `ES_{α,t} = E[r_t | r_t ≤ VaR_{α,t}, F_{t-1}]`.

## Forecasting protocol

Rolling one-day-ahead forecasts, 250-day estimation window. Models are refit every K days
(K = 20 for the GAN, 60 otherwise) using only data strictly before the forecast day.

| Period | Dates | Use |
|---|---|---|
| History | 2010–2017 | estimation windows |
| Validation | 2018–2019 (503 days) | Optuna hyper-parameter search |
| Test | 2020-01-02 → 2025-12-30 (1,507 days) | all reported results |

## Classical methods

- Historical: empirical α-quantile of the window; ES = mean of returns below it.
- Normal: `VaR = μ + s·z_α`, `ES = μ − s·φ(z_α)/α`.
- Student-t (unit variance, κ = √((ν−2)/ν)): `VaR = μ + s·κ·t_α`,
  `ES = μ − s·κ·(ν + t_α²)/(ν − 1)·f_ν(t_α)/α`.
- AR(1)-GARCH(1,1)-t: `r_t = μ + φ r_{t−1} + ε_t`, `σ_t² = ω + a ε_{t−1}² + b σ_{t−1}²`, Student-t innovations.
- FHS-EWMA: `σ_t² = λ σ_{t−1}² + (1−λ) r_{t−1}²` (λ = 0.94), `VaR = σ_t · q_α(ε_{t−250..t−1})` with `ε = r/σ`.

## Deep learning methods

- **GAN** (Goodfellow et al., 2014), non-saturating loss, generator and discriminator MLP 64-64,
  noise dim 8, Adam (lr 2e-4, β₁ = 0.5), batch 128. Trained on the standardized 250-day window;
  VaR/ES = rescaled quantile / tail mean of 50,000 samples. (A WGAN-GP variant was tried and discarded: unstable on 250 points.)
- **cGAN** (Mirza & Osindero, 2014) on `ε_t = r_t/σ_t` given features
  `c_t = (log σ_t/σ²⁵⁰_t, log σ²⁰_t/σ²⁵⁰_t, ε_{t−1}, |ε_{t−1}|)`; 10,000 samples per day.
- **QR-NN**: MLP predicting `(q_5%, q_1%)` with `q_1% = q_5% − softplus(u)` (no crossing), pinball loss, weight decay.
- Training: every 60 days on the last 1,000 days, warm start, early stopping on the pinball loss of the most recent 20%.
- **Conformal calibration**: at each refit, shift the predicted quantile by the α-quantile of past errors
  `ε_s − q̂_α(c_s)` (validation days + already-observed test days only).

## Backtests and scores

- **Kupiec POF**: `LR = −2 ln[(1−α)^{T−N} α^N / ((1−p̂)^{T−N} p̂^N)] ~ χ²(1)`.
- **Christoffersen IF** (first-order Markov alternative) `~ χ²(1)`; **CC** = POF + IF `~ χ²(2)`.
- **Acerbi–Székely**: `Z₁ = 1 − (1/N) Σ_{I_t=1} r_t/ES_t`, `Z₂ = 1 − (1/(Tα)) Σ r_t I_t / ES_t`.
  The 5% critical value of Z₂ is simulated (10,000 paths of 1,507 days, normal and Student ν = 3, 5, 10);
  the lowest value is kept: −0.218 (α = 5%), −0.512 (α = 1%).
- **McNeil–Frey**: one-sided bootstrap test that `(r_t − ES_t)/σ_t` has zero mean on violation days.
- **Pinball loss**: `L = (α − I_t)(r_t − VaR_t)`.
- **FZ0** (Patton, Ziegel & Chen, 2019): `L = −I_t (v_t − r_t)/(α e_t) + v_t/e_t + ln(−e_t) − 1`.
- **Diebold–Mariano** vs FHS-EWMA on loss differences, Newey–West long-run variance; significant at 5%.
