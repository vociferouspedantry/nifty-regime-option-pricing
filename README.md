# Pricing Weekly NIFTY Options Around RBI Policy Regimes

## Regime-Switching Binomial Trees vs Hidden-Markov Monte Carlo

> *A quantitative derivatives pricing framework for Indian markets that explicitly models macroeconomic event risk, volatility regime transitions, and jump dynamics.*

This project develops and compares advanced option-pricing architectures for weekly NIFTY and BANKNIFTY derivatives under different market regimes.

Unlike traditional Black-Scholes models that assume constant volatility and continuous diffusion, this framework allows volatility, jump risk, and uncertainty to evolve dynamically across major Indian macroeconomic events.

The project integrates:

* Regime-Switching Binomial Trees
* Hidden Markov Models (HMM)
* GARCH Volatility Clustering
* Merton Jump Diffusion
* Longstaff-Schwartz Monte Carlo
* Volatility Surface Construction
* Event-Driven Derivatives Pricing
* Greeks Analysis

---

# Motivation

Weekly index options in India often trade around periods of heightened uncertainty:

* RBI Monetary Policy Committee meetings
* Union Budget announcements
* Election result periods
* Geopolitical shocks
* High India VIX environments

Market participants intuitively price these risks.

Classical Black-Scholes does not.

This project attempts to quantify how event-driven uncertainty propagates into:

* option prices,
* implied volatility surfaces,
* volatility smiles,
* Greeks,
* and early exercise decisions.

---

# Research Questions

1. How much do weekly ATM option premiums deviate from Black-Scholes during event weeks?

2. Do regime-switching binomial trees produce materially different valuations than HMM Monte Carlo models?

3. How does policy uncertainty affect implied volatility surfaces?

4. How do volatility smiles evolve across market regimes?

5. What role does volatility clustering play in short-dated index option pricing?

---

# Model Architecture

## Regime-Switching Binomial Tree

Extension of the Cox-Ross-Rubinstein framework incorporating:

* Time-varying volatility
* Regime-dependent transition probabilities
* Event-specific shocks
* American early exercise
* Regime persistence

### Market Regimes

| Regime             | Description                   |
| ------------------ | ----------------------------- |
| Calm Week          | Normal Market Conditions      |
| RBI MPC Week       | Monetary Policy Announcements |
| Union Budget       | Fiscal Event Risk             |
| Election Results   | Political Uncertainty         |
| Geopolitical Shock | External Event Risk           |

---

## Hidden-Markov Monte Carlo

The simulation engine combines:

### Hidden Markov Model

Captures transitions between volatility states.

### GARCH(1,1)

Models volatility clustering observed in Indian equity markets.

### Jump Diffusion

Introduces discontinuous price movements around event windows.

### Longstaff-Schwartz Regression

Used for American option valuation and early exercise estimation.

---

# Key Findings

## 1. Event Risk Commands Significant Premiums

Weekly ATM options experience substantial valuation increases during event regimes.

Budget announcements, RBI decisions, and election periods generate materially higher option premiums than calm market environments.

---

## 2. Black-Scholes Understates Event-Driven Uncertainty

Constant-volatility assumptions fail to capture:

* volatility clustering,
* jump risk,
* and regime persistence.

Both regime-switching trees and HMM Monte Carlo models consistently generate higher valuations during uncertainty periods.

---

## 3. Volatility Smiles Become Steeper During Event Regimes

Implied volatility surfaces exhibit:

* stronger downside skew,
* elevated term structures,
* and pronounced smile effects

during high-uncertainty environments.

---

## 4. BANKNIFTY Exhibits Higher Sensitivity

BANKNIFTY options demonstrate greater responsiveness to:

* interest rate expectations,
* monetary policy changes,
* and financial sector uncertainty.

This creates measurable divergence relative to NIFTY pricing.

---

## 5. Volatility Clustering Matters

GARCH-based simulations show that volatility persistence contributes materially to option valuation beyond simple event shocks.

---

# Visualizations

## Figure 1 — Regime Pricing Comparison

![Regime Pricing Comparison](Nifty1.png)

Comparison of:

* Black-Scholes
* Regime-Switching Binomial Tree
* HMM Monte Carlo

across all market regimes.

---

## Figure 2 — Volatility Smile Dynamics

![Volatility Smile Dynamics](Nifty2.png)

Regime-specific analysis of:

* Volatility Smile
* Volatility Skew
* Term Structure

across different maturities.

---

## Figure 3 — Local Volatility Surface

![Local Volatility Surface](Nifty3.png)

Heatmap visualization of implied volatility behaviour under changing market conditions.

---

## Figure 4 — NIFTY vs BANKNIFTY Divergence

![NIFTY vs BANKNIFTY Divergence](Nifty4.png)

Comparative analysis of:

* Index-level option pricing
* Sector concentration effects
* Policy sensitivity

---

## Figure 5 — Simulated Price Paths

![Simulated Price Paths](Nifty5.png)

Hidden-Markov Monte Carlo simulation of representative NIFTY price paths across regimes.

---

## Figure 6 — Greeks Analysis

![Greeks Analysis](Nifty6.png)

Sensitivity analysis of:

* Delta
* Gamma
* Theta
* Vega

under regime-dependent volatility assumptions.

---

## Figure 7 — Regime Transition Behaviour

![Regime Transitions](Nifty7.png)

Visualization of volatility state transitions and persistence dynamics.

---

## Figure 8 — Summary Dashboard

![Summary Dashboard](Nifty8.png)

Integrated overview of pricing, volatility, regime behaviour, and model outputs.

---

# Technology Stack

## Quantitative Finance

* Regime-Switching Models
* Hidden Markov Models
* GARCH(1,1)
* Merton Jump Diffusion
* Longstaff-Schwartz Monte Carlo
* Binomial Trees
* Implied Volatility Surface Construction
* Greeks Analysis

## Programming

* Python
* NumPy
* Pandas
* SciPy
* Matplotlib
* ReportLab

---

# Repository Structure

```plaintext
india-event-driven-options-pricing/

├── nifty_options_engine.py
├── nifty_report.py
├── nifty_viz.py

├── NIFTY_Options_Regime_Pricing_Report.pdf

├── Nifty1.png
├── Nifty2.png
├── Nifty3.png
├── Nifty4.png
├── Nifty5.png
├── Nifty6.png
├── Nifty7.png
├── Nifty8.png

├── requirements.txt
├── README.md
└── LICENSE
```

---

# Future Extensions

Potential improvements include:

* Live NSE option-chain calibration
* India VIX forecasting module
* Heston stochastic volatility framework
* Local volatility calibration
* Real-time macro event integration
* Machine learning based regime detection
* Interactive derivatives dashboard

---

# Author

**Sahej Verma**

Madras School of Economics

Research Interests:
Derivatives • Quantitative Finance • Asset Pricing • Risk Analytics • Financial Econometrics

