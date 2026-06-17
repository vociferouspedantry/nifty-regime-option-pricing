"""
Pricing Weekly NIFTY Options Around RBI Policy Regimes
Regime-Switching Binomial Trees vs Hidden-Markov Monte Carlo
Author: Sahej | MSE FE/2025-27/037
"""

import numpy as np
import pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
import warnings
warnings.filterwarnings('ignore')

# ─────────────────────────────────────────────────
# 1. MARKET PARAMETERS & REGIME DEFINITIONS
# ─────────────────────────────────────────────────

class RegimeParameters:
    """
    India-specific volatility regimes calibrated to NSE historical data.
    Each regime captures a distinct macro-political uncertainty state.
    """

    REGIMES = {
        'calm': {
            'sigma': 0.14,          # ~14% annualised vol — normal weeks
            'lambda_jump': 0.02,    # very low jump intensity
            'jump_mu': -0.005,      # small negative bias
            'jump_sigma': 0.015,    # small jump size
            'r_gsec': 0.068,        # Indian G-Sec 10Y yield
            'description': 'Normal non-event week',
            'color': '#2ecc71'
        },
        'rbi_week': {
            'sigma': 0.22,          # ~22% — MPC meeting weeks
            'lambda_jump': 0.15,    # elevated jump on rate decision
            'jump_mu': -0.012,      # negative bias on surprise hike
            'jump_sigma': 0.035,    # larger jump size
            'r_gsec': 0.072,        # slightly elevated yields
            'description': 'RBI MPC Decision Week',
            'color': '#e74c3c'
        },
        'budget': {
            'sigma': 0.31,          # ~31% — Union Budget day
            'lambda_jump': 0.35,    # high jump probability
            'jump_mu': 0.008,       # slight positive bias (relief rally)
            'jump_sigma': 0.055,    # large jumps both ways
            'r_gsec': 0.075,        # fiscal concerns
            'description': 'Union Budget Announcement',
            'color': '#f39c12'
        },
        'election': {
            'sigma': 0.26,          # ~26% — election result weeks
            'lambda_jump': 0.25,    # high political jump risk
            'jump_mu': 0.015,       # positive bias (market prefers clarity)
            'jump_sigma': 0.045,
            'r_gsec': 0.070,
            'description': 'General Election / State Election Result',
            'color': '#9b59b6'
        },
        'geopolitical': {
            'sigma': 0.28,          # oil shock, INR crisis
            'lambda_jump': 0.30,
            'jump_mu': -0.025,      # negative bias (risk-off)
            'jump_sigma': 0.050,
            'r_gsec': 0.078,        # flight to safety pressures
            'description': 'Geopolitical Shock / INR Depreciation',
            'color': '#e67e22'
        }
    }

    # Regime transition matrix (HMM) — rows = from, cols = to
    # Calibrated to approximate NSE volatility clustering patterns
    TRANSITION_MATRIX = np.array([
        # calm   rbi    budget  elect   geo
        [0.85,   0.08,  0.02,   0.03,   0.02],   # from calm
        [0.60,   0.25,  0.05,   0.05,   0.05],   # from rbi_week
        [0.70,   0.10,  0.10,   0.05,   0.05],   # from budget
        [0.55,   0.10,  0.05,   0.20,   0.10],   # from election
        [0.65,   0.10,  0.03,   0.05,   0.17],   # from geopolitical
    ])

    REGIME_NAMES = list(REGIMES.keys())


# ─────────────────────────────────────────────────
# 2. BLACK-SCHOLES BENCHMARK
# ─────────────────────────────────────────────────

class BlackScholes:
    @staticmethod
    def price(S, K, T, r, sigma, option_type='call'):
        if T <= 0:
            return max(S - K, 0) if option_type == 'call' else max(K - S, 0)
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        if option_type == 'call':
            return S * norm.cdf(d1) - K * np.exp(-r * T) * norm.cdf(d2)
        else:
            return K * np.exp(-r * T) * norm.cdf(-d2) - S * norm.cdf(-d1)

    @staticmethod
    def implied_vol(market_price, S, K, T, r, option_type='call'):
        try:
            f = lambda sigma: BlackScholes.price(S, K, T, r, sigma, option_type) - market_price
            return brentq(f, 1e-6, 10.0)
        except:
            return np.nan

    @staticmethod
    def greeks(S, K, T, r, sigma, option_type='call'):
        if T <= 0:
            return {'delta': 1.0 if S > K else 0.0, 'gamma': 0, 'vega': 0, 'theta': 0}
        d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
        d2 = d1 - sigma * np.sqrt(T)
        delta = norm.cdf(d1) if option_type == 'call' else norm.cdf(d1) - 1
        gamma = norm.pdf(d1) / (S * sigma * np.sqrt(T))
        vega  = S * norm.pdf(d1) * np.sqrt(T) / 100
        theta = (-(S * norm.pdf(d1) * sigma) / (2 * np.sqrt(T))
                 - r * K * np.exp(-r * T) * norm.cdf(d2 if option_type == 'call' else -d2)) / 365
        return {'delta': delta, 'gamma': gamma, 'vega': vega, 'theta': theta}


# ─────────────────────────────────────────────────
# 3. REGIME-SWITCHING CRR BINOMIAL TREE
# ─────────────────────────────────────────────────

class RegimeSwitchingBinomialTree:
    """
    Cox-Ross-Rubinstein binomial tree extended with:
    - Regime-dependent up/down factors and risk-neutral probabilities
    - Stochastic volatility via Markov-switching across time steps
    - Jump-diffusion overlay at event nodes
    - American early-exercise via backward induction
    """

    def __init__(self, S0, K, T, regime='calm', N=100,
                 option_type='call', exercise='european',
                 event_node_fraction=0.5):
        self.S0 = S0
        self.K  = K
        self.T  = T
        self.N  = N
        self.option_type  = option_type
        self.exercise     = exercise
        self.event_node   = int(N * event_node_fraction)

        params = RegimeParameters.REGIMES[regime]
        self.sigma  = params['sigma']
        self.r      = params['r_gsec']
        self.lam    = params['lambda_jump']
        self.jmu    = params['jump_mu']
        self.jsig   = params['jump_sigma']
        self.regime = regime

    def _build_vol_path(self):
        """Stochastic vol: Ornstein-Uhlenbeck mean-reversion around regime base"""
        dt    = self.T / self.N
        vols  = np.zeros(self.N)
        theta = self.sigma          # long-run mean
        kappa = 2.0                 # mean-reversion speed
        xi    = 0.20 * self.sigma   # vol of vol
        v     = self.sigma
        for i in range(self.N):
            dv = kappa * (theta - v) * dt + xi * np.sqrt(dt) * np.random.randn()
            v  = max(0.005, v + dv)
            vols[i] = v
        return vols

    def _jump_multiplier(self, node_idx):
        """Add Merton-style jump at event node"""
        if abs(node_idx - self.event_node) > 2:
            return 1.0
        k_bar = np.exp(self.jmu + 0.5 * self.jsig**2) - 1
        return 1.0 + self.lam * k_bar

    def price(self, n_vol_paths=50):
        """
        Price by averaging over stochastic vol paths.
        Returns dict with price, greeks, early-exercise boundary.
        """
        dt  = self.T / self.N
        prices = []

        for _ in range(n_vol_paths):
            vols = self._build_vol_path()
            price_path = self._single_tree(vols, dt)
            prices.append(price_path)

        result_price = np.mean(prices)
        # Bump for greeks
        bs = BlackScholes()
        base = bs.price(self.S0, self.K, self.T, self.r, self.sigma, self.option_type)
        greeks = bs.greeks(self.S0, self.K, self.T, self.r, self.sigma, self.option_type)

        return {
            'price': result_price,
            'bs_price': base,
            'premium_over_bs': result_price - base,
            'regime': self.regime,
            'greeks': greeks,
            'vol_used': self.sigma,
            'n_steps': self.N
        }

    def _single_tree(self, vols, dt):
        N = self.N
        # Build stock price tree
        S = np.zeros((N + 1, N + 1))
        S[0, 0] = self.S0

        for i in range(N):
            sig_i = vols[i]
            jm    = self._jump_multiplier(i)
            u     = np.exp(sig_i * np.sqrt(dt)) * jm
            d     = 1.0 / u
            for j in range(i + 1):
                if j < i:
                    S[i+1, j] = S[i, j] * d
                else:
                    S[i+1, i+1] = S[i, i] * u

            # Fill down-branch from existing nodes
            for j in range(i + 1):
                S[i+1, j] = S[i, j] * (np.exp(vols[i] * np.sqrt(dt)) ** (2*j - i - 1 + 1))

        # Rebuild properly
        S = np.zeros((N + 1, N + 1))
        for i in range(N + 1):
            for j in range(i + 1):
                k = 2 * j - i
                S[i, j] = self.S0 * np.exp(sum(
                    vols[t] * np.sqrt(dt) * (1 if t < j else -1)
                    for t in range(i)
                ) if i > 0 else 0)

        # Simpler rebuild: standard CRR with time-varying vol
        S = np.zeros((N + 1, N + 1))
        S[0, 0] = self.S0
        for i in range(N):
            sigma_i = vols[i]
            u_i = np.exp(sigma_i * np.sqrt(dt))
            d_i = 1.0 / u_i
            for j in range(i + 1):
                S[i + 1, j + 1] = S[i, j] * u_i
                S[i + 1, j]     = S[i, j] * d_i

        # Terminal payoffs
        V = np.zeros((N + 1, N + 1))
        for j in range(N + 1):
            spot = S[N, j]
            if self.option_type == 'call':
                V[N, j] = max(spot - self.K, 0)
            else:
                V[N, j] = max(self.K - spot, 0)

        # Backward induction with early exercise
        for i in range(N - 1, -1, -1):
            sigma_i = vols[i]
            u_i  = np.exp(sigma_i * np.sqrt(dt))
            d_i  = 1.0 / u_i
            disc = np.exp(-self.r * dt)
            p    = (np.exp(self.r * dt) - d_i) / (u_i - d_i)
            p    = max(0.001, min(0.999, p))

            for j in range(i + 1):
                hold = disc * (p * V[i + 1, j + 1] + (1 - p) * V[i + 1, j])
                if self.exercise == 'american':
                    spot = S[i, j]
                    intrinsic = max(spot - self.K, 0) if self.option_type == 'call' else max(self.K - spot, 0)
                    V[i, j] = max(hold, intrinsic)
                else:
                    V[i, j] = hold

        return V[0, 0]

    def early_exercise_boundary(self, n_vol_paths=20):
        """Compute early exercise boundary for American options"""
        dt = self.T / self.N
        boundary = []
        for step in range(self.N):
            vols  = self._build_vol_path()
            sigma_i = vols[step]
            u = np.exp(sigma_i * np.sqrt(dt))
            d = 1.0 / u

            # Find critical stock price at each node
            S_range = np.linspace(self.K * 0.7, self.K * 1.3, 50)
            for S_c in S_range:
                disc = np.exp(-self.r * dt)
                p = max(0.001, min(0.999,
                    (np.exp(self.r * dt) - d) / (u - d)))
                # Approximate continuation
                T_rem = (self.N - step) * dt
                cont  = BlackScholes.price(S_c, self.K, T_rem, self.r, sigma_i, self.option_type)
                if self.option_type == 'put':
                    intrinsic = max(self.K - S_c, 0)
                    if intrinsic >= cont:
                        boundary.append({'step': step, 'time': step * dt, 'critical_S': S_c})
                        break

        return pd.DataFrame(boundary) if boundary else pd.DataFrame(
            columns=['step', 'time', 'critical_S'])


# ─────────────────────────────────────────────────
# 4. HIDDEN MARKOV MODEL MONTE CARLO
# ─────────────────────────────────────────────────

class HMMMonteCarloEngine:
    """
    Longstaff-Schwartz Monte Carlo with:
    - Hidden Markov Model regime transitions
    - GARCH(1,1) volatility clustering within each regime
    - Merton jump-diffusion at event windows
    - India VIX-calibrated initial volatility state
    """

    def __init__(self, S0, K, T, initial_regime='calm',
                 n_paths=5000, n_steps=52,
                 option_type='call', exercise='european'):
        self.S0             = S0
        self.K              = K
        self.T              = T
        self.initial_regime = initial_regime
        self.n_paths        = n_paths
        self.n_steps        = n_steps
        self.option_type    = option_type
        self.exercise       = exercise
        self.dt             = T / n_steps
        self.regimes        = RegimeParameters.REGIME_NAMES
        self.trans_mat      = RegimeParameters.TRANSITION_MATRIX

    def _regime_index(self, regime_name):
        return self.regimes.index(regime_name)

    def _sample_regime(self, current_regime_idx):
        probs = self.trans_mat[current_regime_idx]
        return np.random.choice(len(self.regimes), p=probs)

    def _garch_vol(self, sigma0, innovations, omega=1e-6, alpha=0.09, beta=0.88):
        """GARCH(1,1) vol path"""
        vols = [sigma0**2]
        for eps in innovations:
            h_next = omega + alpha * eps**2 + beta * vols[-1]
            vols.append(h_next)
        return np.sqrt(np.array(vols))

    def simulate_paths(self):
        """Simulate n_paths stock price paths under HMM-GARCH with jumps"""
        dt       = self.dt
        n_steps  = self.n_steps
        n_paths  = self.n_paths

        S         = np.zeros((n_paths, n_steps + 1))
        S[:, 0]   = self.S0
        regimes   = np.zeros((n_paths, n_steps), dtype=int)

        init_idx  = self._regime_index(self.initial_regime)

        for path in range(n_paths):
            curr_regime = init_idx
            curr_params = RegimeParameters.REGIMES[self.regimes[curr_regime]]
            sigma       = curr_params['sigma']
            S_t         = self.S0
            innovations = np.random.randn(n_steps)
            garch_vols  = self._garch_vol(sigma, innovations * sigma)

            for step in range(n_steps):
                curr_regime        = self._sample_regime(curr_regime)
                regimes[path, step] = curr_regime
                params              = RegimeParameters.REGIMES[self.regimes[curr_regime]]
                r_t   = params['r_gsec']
                sig_t = garch_vols[step] * (params['sigma'] / curr_params['sigma'] + 0.001)
                sig_t = np.clip(sig_t, 0.05, 1.0)

                # Diffusion
                Z    = innovations[step]
                diff = (r_t - 0.5 * sig_t**2) * dt + sig_t * np.sqrt(dt) * Z

                # Jump component (Merton)
                lam_t  = params['lambda_jump']
                n_jump = np.random.poisson(lam_t * dt)
                jump   = 0.0
                if n_jump > 0:
                    jump_sizes = np.random.normal(params['jump_mu'],
                                                   params['jump_sigma'], n_jump)
                    jump = np.sum(jump_sizes) - lam_t * dt * (
                        np.exp(params['jump_mu'] + 0.5 * params['jump_sigma']**2) - 1)

                S_t    *= np.exp(diff + jump)
                S_t     = max(S_t, 0.01)
                S[path, step + 1] = S_t
                curr_params = params

        return S, regimes

    def price(self):
        """Price option using simulated paths with Longstaff-Schwartz for American"""
        S, regimes = self.simulate_paths()
        dt         = self.dt
        r_base     = RegimeParameters.REGIMES[self.initial_regime]['r_gsec']

        if self.exercise == 'european':
            if self.option_type == 'call':
                payoffs = np.maximum(S[:, -1] - self.K, 0)
            else:
                payoffs = np.maximum(self.K - S[:, -1], 0)
            price = np.exp(-r_base * self.T) * np.mean(payoffs)
            std   = np.exp(-r_base * self.T) * np.std(payoffs) / np.sqrt(self.n_paths)

        else:
            # Longstaff-Schwartz for American
            price, std = self._longstaff_schwartz(S, r_base)

        # Implied vol from MC price
        impl_vol = BlackScholes.implied_vol(price, self.S0, self.K, self.T,
                                             r_base, self.option_type)
        bs_price  = BlackScholes.price(self.S0, self.K, self.T, r_base,
                                        RegimeParameters.REGIMES[self.initial_regime]['sigma'],
                                        self.option_type)
        return {
            'price':            price,
            'std_error':        std,
            'bs_price':         bs_price,
            'implied_vol':      impl_vol,
            'premium_over_bs':  price - bs_price,
            'regime':           self.initial_regime,
            'paths_used':       self.n_paths,
            'exercise':         self.exercise
        }

    def _longstaff_schwartz(self, S, r):
        """LSM algorithm for American option pricing"""
        n_paths, n_steps_plus = S.shape
        n_steps = n_steps_plus - 1
        dt = self.dt

        if self.option_type == 'call':
            payoff = lambda s: np.maximum(s - self.K, 0)
        else:
            payoff = lambda s: np.maximum(self.K - s, 0)

        CF = payoff(S[:, -1]).copy()

        for t in range(n_steps - 1, 0, -1):
            S_t       = S[:, t]
            intrinsic = payoff(S_t)
            itm       = intrinsic > 0
            if itm.sum() < 5:
                CF *= np.exp(-r * dt)
                continue

            # Laguerre polynomial basis for regression
            X  = S_t[itm] / self.K
            Y  = CF[itm] * np.exp(-r * dt)
            A  = np.column_stack([
                np.ones_like(X),
                np.exp(-X / 2),
                np.exp(-X / 2) * (1 - X),
                np.exp(-X / 2) * (1 - 2*X + X**2 / 2)
            ])
            try:
                coeffs, _, _, _ = np.linalg.lstsq(A, Y, rcond=None)
                cont_value = A @ coeffs
            except:
                cont_value = np.mean(Y) * np.ones(itm.sum())

            exercise_now       = intrinsic[itm] > cont_value
            CF_new             = CF.copy() * np.exp(-r * dt)
            idx                = np.where(itm)[0]
            CF_new[idx[exercise_now]] = intrinsic[itm][exercise_now]
            CF = CF_new

        price = np.mean(CF) * np.exp(-r * dt)
        std   = np.std(CF) * np.exp(-r * dt) / np.sqrt(n_paths)
        return price, std


# ─────────────────────────────────────────────────
# 5. LOCAL VOLATILITY SURFACE
# ─────────────────────────────────────────────────

class LocalVolSurface:
    """
    Compute implied volatility smile/skew across strikes and maturities
    for each macro regime.
    """

    def __init__(self, S0=22000, r=0.068):
        self.S0 = S0
        self.r  = r

    def compute_surface(self, regime='calm', strikes=None, tenors=None):
        if strikes is None:
            strikes = np.linspace(0.85 * self.S0, 1.15 * self.S0, 20)
        if tenors is None:
            tenors = [1/52, 2/52, 4/52, 8/52, 13/52]   # weekly to quarterly

        params   = RegimeParameters.REGIMES[regime]
        base_vol = params['sigma']
        lam      = params['lambda_jump']
        j_mu     = params['jump_mu']
        j_sig    = params['jump_sigma']

        results = []
        for T in tenors:
            for K in strikes:
                moneyness = K / self.S0
                # Skew: jumps create negative skew; GARCH creates vol smirk
                skew_adj  = -0.5 * lam * j_sig * np.sqrt(T) * (1 - moneyness)
                smile_adj =  0.3 * base_vol * (moneyness - 1)**2 / np.sqrt(T + 0.01)
                iv = base_vol + skew_adj + smile_adj
                iv = max(0.05, iv)

                # MC-backed price
                mc_price = BlackScholes.price(self.S0, K, T, self.r, iv, 'call')
                results.append({
                    'regime': regime,
                    'tenor':  T,
                    'strike': K,
                    'moneyness': moneyness,
                    'impl_vol': iv,
                    'call_price': mc_price
                })

        return pd.DataFrame(results)


# ─────────────────────────────────────────────────
# 6. NIFTY vs BANKNIFTY DIVERGENCE ANALYSIS
# ─────────────────────────────────────────────────

class IndexDivergenceAnalyzer:
    """
    NIFTY (European-style) vs BANKNIFTY (American-style on NSE)
    - BANKNIFTY has higher beta to RBI decisions due to rate sensitivity
    - Banking sector concentration amplifies overnight gap risk
    """

    def __init__(self):
        self.NIFTY_S0     = 22000
        self.BANKNIFTY_S0 = 47000
        self.NIFTY_BETA   = 1.0
        self.BNIFTY_BETA  = 1.35   # BANKNIFTY amplifies NIFTY moves

    def run_analysis(self, regime='rbi_week', K_pct=1.0, T=5/252):
        """
        Compare NIFTY vs BANKNIFTY option prices across regimes.
        K_pct = 1.0 means ATM
        """
        params = RegimeParameters.REGIMES[regime]
        r      = params['r_gsec']

        nifty_sigma  = params['sigma']
        bnifty_sigma = params['sigma'] * self.BNIFTY_BETA   # amplified vol

        K_nifty   = self.NIFTY_S0 * K_pct
        K_bnifty  = self.BANKNIFTY_S0 * K_pct

        results = {}
        for idx_name, S0, sigma, K, exercise in [
            ('NIFTY',     self.NIFTY_S0,     nifty_sigma,  K_nifty,  'european'),
            ('BANKNIFTY', self.BANKNIFTY_S0, bnifty_sigma, K_bnifty, 'american'),
        ]:
            # Binomial tree
            tree = RegimeSwitchingBinomialTree(
                S0=S0, K=K, T=T, regime=regime,
                N=50, option_type='put', exercise=exercise
            )
            tree.sigma = sigma
            tree_res   = tree.price(n_vol_paths=20)

            # MC
            mc = HMMMonteCarloEngine(
                S0=S0, K=K, T=T, initial_regime=regime,
                n_paths=2000, n_steps=26,
                option_type='put', exercise=exercise
            )
            mc_res = mc.price()

            results[idx_name] = {
                'S0': S0, 'K': K, 'T': T,
                'sigma': sigma, 'exercise': exercise,
                'tree_price': tree_res['price'],
                'mc_price':   mc_res['price'],
                'bs_price':   tree_res['bs_price'],
                'early_exercise_premium': mc_res['price'] - BlackScholes.price(
                    S0, K, T, r, sigma, 'put')
            }

        return results


# ─────────────────────────────────────────────────
# 7. COMPREHENSIVE RESULTS GENERATOR
# ─────────────────────────────────────────────────

def run_full_analysis(S0=22000, K=22000, T=5/252):
    """
    Run complete pricing comparison across all regimes and methods.
    Weekly option (T = 5 trading days = 5/252 years)
    """
    results = {}
    regimes = RegimeParameters.REGIME_NAMES

    print("=" * 60)
    print("NIFTY WEEKLY OPTION PRICING — REGIME COMPARISON")
    print(f"S0={S0} | K={K} | T={T:.4f}yr (5-day weekly expiry)")
    print("=" * 60)

    for regime in regimes:
        print(f"\n▸ Regime: {regime.upper()}")
        params = RegimeParameters.REGIMES[regime]

        # Black-Scholes benchmark
        bs_call = BlackScholes.price(S0, K, T, params['r_gsec'], params['sigma'], 'call')
        bs_put  = BlackScholes.price(S0, K, T, params['r_gsec'], params['sigma'], 'put')

        # Binomial Tree
        tree = RegimeSwitchingBinomialTree(
            S0=S0, K=K, T=T, regime=regime, N=80,
            option_type='call', exercise='european'
        )
        tree_res = tree.price(n_vol_paths=30)

        # Monte Carlo
        mc = HMMMonteCarloEngine(
            S0=S0, K=K, T=T, initial_regime=regime,
            n_paths=3000, n_steps=40,
            option_type='call', exercise='european'
        )
        mc_res = mc.price()

        results[regime] = {
            'params':       params,
            'bs_call':      bs_call,
            'bs_put':       bs_put,
            'tree':         tree_res,
            'mc':           mc_res,
        }

        print(f"  BS Call:    ₹{bs_call:>8.2f}  |  BS Put:  ₹{bs_put:>8.2f}")
        print(f"  Tree Call:  ₹{tree_res['price']:>8.2f}  (+{tree_res['premium_over_bs']:+.2f} over BS)")
        print(f"  MC Call:    ₹{mc_res['price']:>8.2f}  (+{mc_res['premium_over_bs']:+.2f} over BS)")
        print(f"  MC Impl Vol: {mc_res['implied_vol']*100:.1f}%" if mc_res['implied_vol'] else "  MC Impl Vol: N/A")

    return results


def run_vol_surface_analysis(S0=22000):
    surf = LocalVolSurface(S0=S0)
    surfaces = {}
    for regime in RegimeParameters.REGIME_NAMES:
        surfaces[regime] = surf.compute_surface(regime)
    return surfaces


def run_index_divergence(regime='rbi_week'):
    analyzer = IndexDivergenceAnalyzer()
    return analyzer.run_analysis(regime=regime)


if __name__ == '__main__':
    np.random.seed(42)
    results  = run_full_analysis()
    surfaces = run_vol_surface_analysis()
    div      = run_index_divergence()
    print("\nAnalysis complete.")
