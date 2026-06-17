# Pricing Weekly NIFTY Options Around RBI Policy Regimes

## Regime-Switching Binomial Trees vs Hidden-Markov Monte Carlo

> "Indian volatility is political volatility translated into derivatives language."

A quantitative derivatives pricing framework for Indian index options that explicitly models macroeconomic event risk, regime transitions, volatility clustering, and jump dynamics.

This project develops and compares two advanced pricing architectures for weekly NIFTY and BANKNIFTY options:

- Regime-Switching Cox-Ross-Rubinstein Binomial Trees
- Hidden Markov Model Monte Carlo Simulation
- GARCH(1,1) Volatility Clustering
- Merton Jump Diffusion
- Longstaff-Schwartz American Option Pricing
- Volatility Surface Construction
- Regime-Specific Greeks Analysis

Unlike Black-Scholes, which assumes constant volatility and continuous diffusion, this framework allows volatility, jump risk, and market uncertainty to evolve across distinct macroeconomic regimes relevant to Indian financial markets.

---

## Motivation

Weekly NIFTY options are uniquely sensitive to scheduled macroeconomic events:

- RBI Monetary Policy Committee meetings
- Union Budget announcements
- Election result periods
- Geopolitical shocks
- Currency and oil price uncertainty

Traditional Black-Scholes pricing treats every week identically.

Market participants know this is unrealistic.

This project attempts to model what traders actually price:

**event-driven uncertainty.**

---

# Research Questions

1. How much do weekly ATM option premia deviate from Black-Scholes during event weeks?

2. Does a regime-switching binomial tree systematically differ from HMM Monte Carlo pricing?

3. How does BANKNIFTY's sensitivity to monetary policy create measurable early-exercise value?

4. How do implied volatility smiles evolve across macroeconomic regimes?

5. What happens to Greeks when volatility becomes regime-dependent?

---

# Model Architecture

## 1. Regime-Switching Binomial Tree

The standard Cox-Ross-Rubinstein framework is extended with:

- Hidden Markov regime transitions
- Time-varying volatility
- Ornstein-Uhlenbeck volatility evolution
- Event-driven jump multipliers
- Regime-specific risk-neutral probabilities
- American early exercise logic

### Regimes

| Regime | Annual Volatility |
|----------|----------|
| Calm Week | 14% |
| RBI MPC Week | 22% |
| Union Budget | 31% |
| Election Period | 26% |
| Geopolitical Shock | 28% |

---

## 2. Hidden-Markov Monte Carlo

The Monte Carlo engine combines:

### Hidden Markov Model

Captures transitions between volatility states.

### GARCH(1,1)

Captures volatility clustering observed in Indian equity markets.

### Jump Diffusion

Models discrete event shocks around policy announcements and elections.

### Longstaff-Schwartz Regression

Used for American-style BANKNIFTY option valuation.

---

# Key Findings

## 1. Event Weeks Matter More Than Black-Scholes Assumes

Weekly ATM option premiums increase substantially during event regimes.

Observed increases ranged from approximately:

- +52% during RBI weeks
- +112% during Budget periods

relative to calm market conditions.

This suggests a significant underpricing bias when using constant-volatility models.

---

## 2. Implied Volatility Is Regime-Dependent

Volatility surfaces shift dramatically across regimes.

Budget and Geopolitical regimes exhibit:

- Elevated volatility levels
- Steeper volatility smiles
- Stronger downside skew

The entire surface becomes upward-shifted as uncertainty increases.

---

## 3. Political Risk Produces Asymmetric Pricing

Negative policy surprises generate stronger pricing responses than positive surprises.

The framework consistently produces:

- Higher put implied volatility
- Stronger downside skew
- Larger left-tail jump premiums

particularly during RBI and geopolitical regimes.

---

## 4. BANKNIFTY Exhibits Meaningful Early-Exercise Value

Unlike NIFTY options, BANKNIFTY displays measurable early-exercise premium due to:

- Rate sensitivity
- Banking sector leverage
- Monetary policy transmission

This premium becomes most pronounced around RBI decision windows.

---

## 5. Volatility Clustering Matters

Monte Carlo simulations incorporating GARCH effects frequently produce different valuations than pure regime-switching trees.

This demonstrates that:

- Event risk alone is insufficient
- Volatility persistence contributes materially to option pricing

---

## 6. Regime Persistence Creates Predictable Risk Structures

The Hidden Markov transition matrix implies:

- Markets spend roughly 62% of time in calm states
- Approximately 38% of trading days occur in elevated uncertainty regimes

This persistence creates systematic patterns in option mispricing and implied volatility behaviour.

---

# Visualizations

The project includes:

### Regime Pricing Comparison

Comparison of:

- Black-Scholes
- Regime-Switching Binomial Tree
- HMM Monte Carlo

across all volatility states.

---

### Volatility Smile Dynamics

Regime-specific:

- Smile
- Skew
- Term Structure

visualizations.

---

### Local Volatility Surface Heatmaps

Comparison of:

- Calm periods
- RBI weeks
- Budget weeks
- Election periods
- Geopolitical shocks

---

### NIFTY vs BANKNIFTY Analysis

Comparison of:

- European pricing
- American pricing
- Early exercise premium

across all regimes.

---

# Technology Stack

### Quantitative Finance

- Hidden Markov Models
- GARCH(1,1)
- Merton Jump Diffusion
- Longstaff-Schwartz Monte Carlo
- Regime Switching Models
- Binomial Trees
- Greeks Analysis

### Programming

- Python
- NumPy
- Pandas
- SciPy
- Matplotlib
- ReportLab

---

# Repository Structure
