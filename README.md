# quant-alpha 📈

**AI-powered stock research, backtesting, portfolio comparison, and paper trading system.**

---

## Architecture

```
┌─────────────────────────────────────────────────────────────────────┐
│                          Streamlit Dashboard                         │
│   Portfolio Import │ Model Studio │ Backtest │ Compare │ Advice     │
└───────────────────────────────┬─────────────────────────────────────┘
                                 │  httpx (REST)
┌───────────────────────────────▼─────────────────────────────────────┐
│                         FastAPI  (:8000)                             │
│  /portfolio  /models  /backtests  /advice  /health                  │
└──────┬────────────┬────────────────┬────────────────┬───────────────┘
       │            │                │                │
┌──────▼──────┐ ┌───▼──────────┐ ┌──▼────────┐ ┌────▼────────────┐
│ Data        │ │ Temperature  │ │ Backtest  │ │ Comparison      │
│ Provider    │ │ Model Builder│ │ Engine    │ │ Engine          │
│ (Alpaca /   │ │ (strategies/)│ │(vectorbt) │ │ (user vs AI)    │
│  yfinance)  │ └──────────────┘ └───────────┘ └─────────────────┘
└─────────────┘
       │
┌──────▼──────┐    ┌─────────────┐
│  SQLModel   │    │  Alpaca     │
│  (SQLite /  │    │  TradingClient│
│  Postgres)  │    │  (paper)    │
└─────────────┘    └─────────────┘
```

---

## Prerequisites

| Tool | Version |
|------|---------|
| Python | 3.11+ |
| Poetry | 1.8+ |
| Git | any |

Optional (for paper trading):
- An [Alpaca Markets](https://alpaca.markets/) account with **paper** API keys.

---

## Installation

```bash
# Clone the repository
git clone https://github.com/your-username/quant-alpha.git
cd quant-alpha

# Install dependencies
poetry install

# Activate the virtual environment
poetry shell
```

---

## Environment Setup

```bash
cp .env.example .env
```

Edit `.env` and fill in your credentials:

```env
# Alpaca paper trading keys
ALPACA_API_KEY=your_paper_api_key_here
ALPACA_SECRET_KEY=your_paper_secret_key_here
ALPACA_BASE_URL=https://paper-api.alpaca.markets

# App
APP_ENV=development
DATABASE_URL=sqlite:///./quant_alpha.db
LOG_LEVEL=INFO

# Scheduler (optional)
ENABLE_SCHEDULER=false
MARKET_DATA_REFRESH_MINUTES=5
```

> **Note:** The system works without Alpaca keys — market data will fall back to yfinance.

---

## Portfolio CSV Format

Upload or import a CSV with these columns:

| Column | Required | Description | Example |
|--------|----------|-------------|---------|
| `ticker` | ✅ | Ticker symbol | `AAPL` |
| `quantity` | ✅ | Number of shares | `50` |
| `average_price` | ✅ | Cost basis per share | `165.00` |
| `entry_date` | ✅ | Purchase date (ISO) | `2023-01-15` |
| `sector` | ❌ | Sector override | `Technology` |
| `notes` | ❌ | Free-form note | `Core position` |

See `data/example_portfolio.csv` for a ready-to-use example.

---

## Temperature Model

Temperature is a scalar in **[0.0, 1.0]** that controls how aggressive the model is:

| Temperature | Risk Profile | Sharpe Threshold | Momentum Window | Vol Cap | Market Cap Min | Rebalance |
|-------------|-------------|-----------------|----------------|---------|----------------|-----------|
| 0.0 – 0.3 | **Conservative** | 1.5 | 60 days | 15% | $50B | Monthly |
| 0.4 – 0.7 | **Balanced Growth** | 0.8 | 30 days | 25% | $5B | Weekly |
| 0.8 – 1.0 | **Speculative** | 0.3 | 14 days | 45% | $500M | Daily |

Values between tiers are linearly interpolated.

**How it works:**
1. Each ticker is scored by `momentum / volatility` (a Sharpe proxy) over the momentum window.
2. Tickers that exceed the volatility cap or fail the Sharpe threshold are excluded.
3. Surviving tickers are weighted proportionally to their score.
4. Individual positions are capped at `max_position_size`.

---

## Creating a Model

### Via CLI script
```bash
python scripts/create_model.py \
  --temperature 0.65 \
  --tickers AAPL,MSFT,GOOGL,AMZN,NVDA,META \
  --name "alpha-v1"
```

### Via API
```bash
curl -X POST http://localhost:8000/models/create \
  -H "Content-Type: application/json" \
  -d '{
    "name": "alpha-v1",
    "temperature": 0.65,
    "tickers": ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "META"],
    "lookback_days": 365
  }'
```

---

## Running a Backtest

### Via CLI script
```bash
python scripts/run_backtest.py \
  --model-id 1 \
  --start 2022-01-01 \
  --end 2024-01-01
```

### Via API
```bash
curl -X POST http://localhost:8000/backtests/run \
  -H "Content-Type: application/json" \
  -d '{
    "model_id": 1,
    "start_date": "2022-01-01",
    "end_date": "2024-01-01",
    "initial_capital": 100000
  }'
```

---

## Importing a Portfolio

### Via CLI script
```bash
python scripts/import_portfolio.py \
  --file data/example_portfolio.csv \
  --name "My Portfolio"
```

### Via API
```bash
curl -X POST http://localhost:8000/portfolio/import-csv \
  -F "file=@data/example_portfolio.csv" \
  -F "portfolio_name=My Portfolio"
```

---

## Comparing AI vs User Portfolio

The comparison engine runs both the user's portfolio and the AI allocation
over the same date range and produces side-by-side metrics:

| Metric | Description |
|--------|-------------|
| `total_return_user/ai` | Cumulative return |
| `sharpe_user/ai` | Annualised Sharpe (rf=0) |
| `max_drawdown_user/ai` | Peak-to-trough drawdown |
| `volatility_user/ai` | Annualised daily vol |
| `overlap_pct` | % of tickers shared |
| `outperformance` | AI return − user return |

### Via API
```bash
curl -X POST http://localhost:8000/advice/generate \
  -H "Content-Type: application/json" \
  -d '{
    "temperature": 0.65,
    "tickers": ["AAPL", "MSFT", "NVDA", "GOOGL"],
    "user_portfolio_id": 1
  }'
```

---

## Running the API

```bash
# Development (auto-reload)
uvicorn app.api.main:app --reload --port 8000

# Production
uvicorn app.api.main:app --host 0.0.0.0 --port 8000 --workers 4
```

Interactive docs: http://localhost:8000/docs

---

## Running the Dashboard

```bash
streamlit run dashboard/app.py
```

The dashboard will open at http://localhost:8501.

> **Note:** Make sure the FastAPI server is running at `http://localhost:8000` before using the dashboard.

---

## Running Tests

```bash
pytest tests/ -v
```

With coverage:
```bash
pytest tests/ -v --cov=app --cov-report=term-missing
```

---

## Pre-commit Hooks

```bash
pre-commit install
pre-commit run --all-files
```

---

## Project Structure

```
quant-alpha/
├── app/
│   ├── api/            # FastAPI routers
│   ├── backtesting/    # BacktestEngine (vectorbt + pandas fallback)
│   ├── comparison/     # User vs AI comparison engine
│   ├── config/         # Pydantic settings
│   ├── core/           # Orchestrator (wires subsystems together)
│   ├── data/           # DataProvider (Alpaca + yfinance)
│   ├── execution/      # AlpacaExecutor (paper trading)
│   ├── models/         # SQLModel database tables
│   ├── portfolio/      # PortfolioConstructor + performance metrics
│   ├── strategies/     # Temperature model builder
│   └── visualization/  # Plotly chart builders
├── dashboard/          # Streamlit app
├── scripts/            # CLI scripts
├── tests/              # pytest test suite
└── data/               # Example CSV and JSON files
```

---

## ⚠️ Risk Disclaimer

**THIS SOFTWARE IS FOR EDUCATIONAL AND RESEARCH PURPOSES ONLY.**

- This system does NOT provide financial advice.
- Past performance does not guarantee future results.
- All backtests are subject to look-ahead bias and survivorship bias.
- Paper trading results may differ significantly from live trading.
- The authors accept no liability for any financial losses arising from the use of this software.
- Always consult a qualified financial advisor before making investment decisions.
- Never invest money you cannot afford to lose.
