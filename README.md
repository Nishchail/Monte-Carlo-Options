# Quant Finance Portfolio Dashboard

A Monte Carlo simulation-based quantitative finance dashboard for pricing options and analyzing portfolios. Built with Streamlit, NumPy, and yfinance.

![Python](https://img.shields.io/badge/Python-3.8+-blue.svg)
![License](https://img.shields.io/badge/License-MIT-green.svg)

## Features

### Option Pricing
- **Monte Carlo Simulation** with configurable number of paths and time steps
- **Black-Scholes analytical pricing** for comparison
- Support for multiple option styles:
  - European options
  - Asian options (average price)
  - Barrier options (down-and-out)
- **Antithetic variate** variance reduction technique for faster convergence

### Greeks Calculation
- Delta, Gamma, Vega, Theta, and Rho
- Numerical finite difference approximation

### Portfolio Analytics
- **Efficient Frontier** visualization with Sharpe ratio optimization
- **Minimum variance portfolio** allocation
- **Correlation heatmap** across portfolio holdings
- **Value at Risk (VaR)** at 95% confidence level

## Installation

```bash
pip install streamlit numpy yfinance matplotlib scipy pandas
```

## Usage

```bash
streamlit run app.py
```

## Project Structure

| File | Description |
|------|-------------|
| `app.py` | Main Streamlit dashboard |
| `untitled1.py` | Standalone Python script with the same functionality |

## Configuration

Adjust parameters in the sidebar:

| Parameter | Description | Default |
|-----------|-------------|---------|
| Stock Symbols | Comma-separated ticker list | AAPL,MSFT,TSLA |
| Option Style | European, Asian, or Barrier | European |
| Option Type | Call or Put | call |
| Simulations (N) | Number of Monte Carlo paths | 10,000 |
| Time Steps (M) | Discretization steps | 252 |
| Interest Rate | Risk-free rate | 5% |
| Time to Expiry | Years until expiration | 1.0 |

## Methodology

### Monte Carlo Simulation
Stock paths are simulated using geometric Brownian motion:

```
dS = (r - 0.5σ²)dt + σ√dtdZ
```

### Variance Reduction
Antithetic variates are used to reduce variance:
- Instead of generating N paths, generate N/2 pairs
- Second path uses `-Z` to mirror the first

### Greeks Computation
Computed via finite differences on the Black-Scholes formula:
- **Delta**: ∂V/∂S
- **Gamma**: ∂²V/∂S²
- **Vega**: ∂V/∂σ
- **Theta**: ∂V/∂T
- **Rho**: ∂V/∂r

## Dashboard Tabs

1. **Overview** - Per-ticker results: prices, Greeks, volatility
2. **Charts** - Simulated paths, terminal distribution, payoff distribution
3. **Convergence** - MC price vs. number of simulations
4. **Portfolio Analytics** - Correlation heatmap, efficient frontier, VaR

## License

MIT
