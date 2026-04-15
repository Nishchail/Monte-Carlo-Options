import streamlit as st
import numpy as np
import yfinance as yf
import matplotlib.pyplot as plt
from scipy.stats import norm
from dataclasses import dataclass
from copy import copy
import pandas as pd

# ---------------- CONFIG ----------------
st.set_page_config(page_title="Quant Finance Dashboard", layout="wide")
st.title("Quant Finance Portfolio Dashboard")

# ---------------- SIDEBAR ----------------
st.sidebar.header("Controls")

tickers = st.sidebar.text_input("Stock Symbols (comma separated)", "AAPL,MSFT,TSLA")
ticker_list = [t.strip().upper() for t in tickers.split(",")]

option_style = st.sidebar.selectbox("Option Style", ["European", "Asian", "Barrier"])
option_type = st.sidebar.selectbox("Option Type", ["call", "put"])

N = st.sidebar.slider("Simulations (N)", 1000, 50000, 10000, step=1000)
M = st.sidebar.slider("Time Steps (M)", 50, 300, 252)
r = st.sidebar.slider("Interest Rate", 0.0, 0.1, 0.05)
T = st.sidebar.slider("Time to Expiry (Years)", 0.1, 2.0, 1.0)

run = st.sidebar.button("Run Simulation")

# ---------------- DATA CLASS ----------------
@dataclass
class OptionParams:
    S0: float
    K: float
    r: float
    sigma: float
    T: float
    N: int
    M: int
    barrier: float = None

# ---------------- FUNCTIONS ----------------
def simulate_paths(p):
    dt = p.T / p.M
    Z = np.random.standard_normal((p.N, p.M))
    log_returns = (p.r - 0.5*p.sigma**2)*dt + p.sigma*np.sqrt(dt)*Z
    log_returns = np.hstack([np.zeros((p.N,1)), log_returns])
    return p.S0*np.exp(np.cumsum(log_returns, axis=1))

def price_option(paths, p, style, opt_type):
    ST = paths[:, -1]

    if style == "European":
        payoff = np.maximum(ST - p.K, 0) if opt_type=="call" else np.maximum(p.K - ST, 0)

    elif style == "Asian":
        avg = paths.mean(axis=1)
        payoff = np.maximum(avg - p.K, 0) if opt_type=="call" else np.maximum(p.K - avg, 0)

    elif style == "Barrier":
        alive = (paths.min(axis=1) > p.barrier)
        payoff = np.maximum(ST - p.K, 0) * alive

    return payoff * np.exp(-p.r*p.T)

def black_scholes(p, opt_type):
    d1 = (np.log(p.S0/p.K)+(p.r+0.5*p.sigma**2)*p.T)/(p.sigma*np.sqrt(p.T))
    d2 = d1 - p.sigma*np.sqrt(p.T)

    if opt_type=="call":
        return p.S0*norm.cdf(d1) - p.K*np.exp(-p.r*p.T)*norm.cdf(d2)
    else:
        return p.K*np.exp(-p.r*p.T)*norm.cdf(-d2) - p.S0*norm.cdf(-d1)

def compute_greeks(p, option_type):
    h_S = p.S0 * 0.01
    h_sigma = 0.001
    h_T = 1/252
    h_r = 0.001

    def bs(overrides):
        pp = copy(p)
        for k,v in overrides.items():
            setattr(pp,k,v)
        return black_scholes(pp, option_type)

    base = bs({})
    delta = (bs({'S0':p.S0+h_S}) - bs({'S0':p.S0-h_S}))/(2*h_S)
    gamma = (bs({'S0':p.S0+h_S}) - 2*base + bs({'S0':p.S0-h_S}))/(h_S**2)
    vega = (bs({'sigma':p.sigma+h_sigma}) - bs({'sigma':p.sigma-h_sigma}))/(2*h_sigma)*0.01
    theta = -(bs({'T':p.T-h_T}) - base)/h_T/365
    rho = (bs({'r':p.r+h_r}) - bs({'r':p.r-h_r}))/(2*h_r)*0.01

    return {"Delta":delta,"Gamma":gamma,"Vega":vega,"Theta":theta,"Rho":rho}

# ---------------- RUN ----------------
if run:

    portfolio_results = {}
    portfolio_greeks = {"Delta":0,"Gamma":0,"Vega":0,"Theta":0,"Rho":0}
    returns_data = {}

    all_paths = {}
    all_discounted = {}
    all_params = {}

    tab1, tab2, tab3, tab4 = st.tabs([
        "Overview", "Charts", "Convergence", "Portfolio Analytics"
    ])

    for ticker in ticker_list:

        data = yf.Ticker(ticker).history(period="1y")

        if data.empty:
            st.warning(f"{ticker} not found")
            continue

        S0 = float(data['Close'].iloc[-1])
        returns = np.log(data['Close']/data['Close'].shift(1)).dropna()
        sigma = float(returns.std()*np.sqrt(252))

        returns_data[ticker] = returns

        params = OptionParams(S0,S0,r,sigma,T,N,M,S0*0.85)
        paths = simulate_paths(params)
        discounted = price_option(paths, params, option_style, option_type)

        all_paths[ticker] = paths
        all_discounted[ticker] = discounted
        all_params[ticker] = params

        mc_price = discounted.mean()
        bs_price = black_scholes(params, option_type)
        greeks = compute_greeks(params, option_type)

        for g in portfolio_greeks:
            portfolio_greeks[g] += greeks[g]

        portfolio_results[ticker] = {
            "MC Price": mc_price,
            "BS Price": bs_price,
            "Volatility": sigma
        }

        with tab1:
            st.subheader(ticker)
            st.write(f"S0: {S0:.2f} | Volatility: {sigma:.2%}")
            st.write(f"MC: {mc_price:.2f} | BS: {bs_price:.2f}")
            st.json({k: round(v,4) for k,v in greeks.items()})

    # Charts
    with tab2:
        for ticker in all_paths:
            st.subheader(f"{ticker} Charts")
            paths = all_paths[ticker]
            discounted = all_discounted[ticker]

            fig, ax = plt.subplots()
            for i in range(20):
                ax.plot(paths[i])
            st.pyplot(fig)

            ST = paths[:, -1]
            fig2, ax2 = plt.subplots()
            ax2.hist(ST, bins=50)
            st.pyplot(fig2)

            fig3, ax3 = plt.subplots()
            ax3.hist(discounted, bins=50)
            st.pyplot(fig3)

    # Convergence
    with tab3:
        for ticker in all_params:
            st.subheader(f"{ticker} Convergence")

            params = all_params[ticker]
            steps = np.linspace(1000, params.N, 10, dtype=int)
            estimates = []

            for n in steps:
                temp = copy(params)
                temp.N = n
                temp_paths = simulate_paths(temp)
                temp_price = price_option(temp_paths, temp, option_style, option_type).mean()
                estimates.append(temp_price)

            fig, ax = plt.subplots()
            ax.plot(steps, estimates, marker='o')
            st.pyplot(fig)

    # Portfolio Analytics
    with tab4:

        df = pd.DataFrame(portfolio_results).T
        st.subheader("Portfolio Table")
        st.dataframe(df)

        st.subheader("Portfolio Greeks")
        st.json({k: round(v,4) for k,v in portfolio_greeks.items()})

        # Correlation
        st.subheader("Correlation Heatmap")
        returns_df = pd.DataFrame(returns_data)
        corr = returns_df.corr()

        fig, ax = plt.subplots()
        cax = ax.matshow(corr)
        plt.xticks(range(len(corr.columns)), corr.columns, rotation=90)
        plt.yticks(range(len(corr.columns)), corr.columns)
        fig.colorbar(cax)
        st.pyplot(fig)

        # Efficient Frontier with Sharpe optimization
        st.subheader("Efficient Frontier")

        mean_returns = returns_df.mean() * 252
        cov_matrix = returns_df.cov() * 252

        num_portfolios = 5000
        results = np.zeros((3, num_portfolios))
        weights_record = []

        for i in range(num_portfolios):
            weights = np.random.random(len(mean_returns))
            weights /= np.sum(weights)
            weights_record.append(weights)

            portfolio_return = np.sum(weights * mean_returns)
            portfolio_std = np.sqrt(np.dot(weights.T, np.dot(cov_matrix, weights)))

            results[0,i] = portfolio_std
            results[1,i] = portfolio_return
            results[2,i] = portfolio_return / portfolio_std

        max_sharpe_idx = np.argmax(results[2])
        min_vol_idx = np.argmin(results[0])

        fig2, ax2 = plt.subplots()
        ax2.scatter(results[0], results[1], c=results[2])

        ax2.scatter(results[0, max_sharpe_idx], results[1, max_sharpe_idx], marker='*', s=200)
        ax2.scatter(results[0, min_vol_idx], results[1, min_vol_idx], marker='X', s=200)

        ax2.set_xlabel("Risk (Std Dev)")
        ax2.set_ylabel("Return")

        st.pyplot(fig2)

        st.write("Max Sharpe Portfolio Weights:")
        st.write(dict(zip(mean_returns.index, weights_record[max_sharpe_idx])))

        st.write("Minimum Risk Portfolio Weights:")
        st.write(dict(zip(mean_returns.index, weights_record[min_vol_idx])))

        # Value at Risk
        st.subheader("Value at Risk (95%)")

        portfolio_returns = returns_df.mean(axis=1)
        var_95 = np.percentile(portfolio_returns, 5)

        st.write(f"VaR (95%): {var_95:.4f}")