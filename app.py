"""
Streamlit Web App: RSI + MACD -> Top 5 -> Minimum Variance Portfolio Optimization
Chuyển thể trung thực từ notebook RSI_MACD_Top5_MinimumVariance_HOSE_2020_2023.ipynb.
"""

from __future__ import annotations

import hashlib
import io
import itertools
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from scipy.optimize import brentq, minimize
from sklearn.covariance import LedoitWolf
import streamlit as st

# =============================================================================
# CẤU HÌNH TRANG & CSS
# =============================================================================
st.set_page_config(
    page_title="Tối ưu hóa Danh mục Đầu tư | RSI + MACD → Min Variance",
    page_icon="📈",
    layout="wide",
    initial_sidebar_state="expanded",
)

CUSTOM_CSS = """
<style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1400px;
    }
    .hero-box {
        background: linear-gradient(135deg, rgba(15, 23, 42, 0.96) 0%, rgba(30, 58, 138, 0.92) 60%, rgba(13, 148, 136, 0.88) 100%);
        color: #f8fafc;
        padding: 1.4rem 1.8rem;
        border-radius: 14px;
        margin-bottom: 1.1rem;
        box-shadow: 0 8px 24px rgba(15, 23, 42, 0.14);
    }
    .hero-box h1 {
        font-size: 1.7rem;
        font-weight: 700;
        margin: 0 0 0.35rem 0;
        color: #ffffff;
        letter-spacing: -0.02em;
    }
    .hero-box p {
        font-size: 0.95rem;
        margin: 0;
        color: #e2e8f0;
        line-height: 1.5;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.45rem;
        margin-top: 0.8rem;
    }
    .hero-badge {
        display: inline-block;
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.24);
        color: #f1f5f9;
        padding: 0.2rem 0.65rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 500;
    }
    .kpi-card {
        border: 1px solid rgba(148, 163, 184, 0.28);
        border-radius: 12px;
        padding: 0.9rem 1.05rem;
        background: rgba(148, 163, 184, 0.06);
        height: 100%;
    }
    .kpi-label {
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.75;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        font-size: 1.45rem;
        font-weight: 700;
        line-height: 1.2;
        margin-bottom: 0.2rem;
    }
    .kpi-delta {
        font-size: 0.8rem;
        font-weight: 500;
    }
    .kpi-pos { color: #16a34a; }
    .kpi-neg { color: #dc2626; }
    .kpi-neu { opacity: 0.7; }
    .check-pass {
        border-left: 4px solid #16a34a;
        background: rgba(22, 163, 74, 0.08);
        padding: 0.65rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
    }
    .check-fail {
        border-left: 4px solid #dc2626;
        background: rgba(220, 38, 38, 0.08);
        padding: 0.65rem 0.9rem;
        border-radius: 6px;
        margin-bottom: 0.5rem;
    }
    .stTabs [data-baseweb="tab-list"] {
        gap: 0.4rem;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.45rem 0.9rem;
        font-weight: 600;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEFAULT_CSV_NAME = "HOSE_2020_2023.csv"
APP_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = APP_DIR / DEFAULT_CSV_NAME

MACD_PRESETS: List[Tuple[int, int, int]] = [
    (12, 26, 9),
    (8, 21, 5),
    (5, 35, 5),
    (10, 20, 9),
]


# =============================================================================
# CẤU TRÚC DỮ LIỆU & MÔ HÌNH ĐỊNH LƯỢNG (KHỚP 100% VỚI NOTEBOOK)
# =============================================================================
@dataclass(frozen=True)
class Config:
    rsi_period: int = 14
    macd_fast: int = 12
    macd_slow: int = 26
    macd_signal: int = 9
    rsi_min: float = 50.0
    rsi_max: float = 80.0
    weight_rsi: float = 0.5
    top_n: int = 5
    max_weight: float = 0.25
    lookback: int = 126


@st.cache_data(show_spinner=False)
def make_demo_data() -> pd.DataFrame:
    """Tạo dữ liệu giả định giống hàm make_demo() trong notebook."""
    rng = np.random.default_rng(42)
    dates = pd.bdate_range("2017-01-02", "2023-12-29")
    tickers = [f"DEMO{i:02d}" for i in range(1, 16)]
    market = rng.normal(0.00025, 0.009, len(dates))
    frames = []
    for j, ticker in enumerate(tickers):
        phase = np.sin(np.arange(len(dates)) / 65 + j) * 0.0012
        r = market + phase + rng.normal(0.0002, 0.009 + j * 0.0004, len(dates))
        close = (15 + j) * np.exp(np.cumsum(r))
        op = np.r_[close[0], close[:-1]] * np.exp(rng.normal(0, 0.003, len(dates)))
        frames.append(
            pd.DataFrame(
                {
                    "date": dates,
                    "ticker": ticker,
                    "Open": op,
                    "Close": close,
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def prepare_data(raw: pd.DataFrame, date_format: Optional[str], adjusted: bool = True) -> pd.DataFrame:
    """Kiểm tra và chuẩn hóa dữ liệu giá đầu vào (giữ nguyên logic notebook)."""
    df = raw.copy()
    df.columns = df.columns.str.strip().str.lower()
    op, cl = ("adj_open", "adj_close") if adjusted else ("open", "close")
    required = ["date", "ticker", op, cl]
    missing = set(required) - set(df.columns)
    if missing:
        raise ValueError(
            f"Thiếu cột bắt buộc: {sorted(missing)}. "
            "Cần có date, ticker và open/close (hoặc adj_open/adj_close)."
        )
    if "volume" in df.columns:
        required.append("volume")
    df = df[required].rename(columns={op: "Open", cl: "Close", "volume": "Volume"})

    if "Volume" in df.columns:
        df["Volume"] = pd.to_numeric(df["Volume"], errors="raise")
        if (~np.isfinite(df["Volume"]) | (df["Volume"] < 0)).any():
            raise ValueError("Khối lượng (volume) bị thiếu, không hữu hạn hoặc âm.")

    if date_format:
        df["date"] = pd.to_datetime(df["date"], format=date_format, errors="raise")
    else:
        df["date"] = pd.to_datetime(df["date"], errors="raise")

    if df["date"].isna().any() or df["ticker"].isna().any():
        raise ValueError("Có dòng bị thiếu ngày (date) hoặc mã cổ phiếu (ticker).")

    df["ticker"] = df["ticker"].astype(str).str.strip().str.upper()
    if df["ticker"].eq("").any():
        raise ValueError("Có mã cổ phiếu (ticker) rỗng.")

    for col in ["Open", "Close"]:
        df[col] = pd.to_numeric(df[col], errors="raise")
        if (~np.isfinite(df[col]) | (df[col] <= 0)).any():
            raise ValueError(f"Giá {col} bị thiếu, không hữu hạn hoặc <= 0.")

    if df.duplicated(["date", "ticker"]).any():
        dup_n = int(df.duplicated(["date", "ticker"]).sum())
        raise ValueError(f"Phát hiện {dup_n} bản ghi trùng (date, ticker); vui lòng kiểm tra nguồn dữ liệu.")

    return df.sort_values(["ticker", "date"]).reset_index(drop=True)


@st.cache_data(show_spinner=False)
def load_and_prepare_csv(
    file_bytes: bytes,
    date_format: Optional[str],
    adjusted: bool,
) -> pd.DataFrame:
    raw = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig", low_memory=False)
    return prepare_data(raw, date_format=date_format, adjusted=adjusted)


@st.cache_data(show_spinner=False)
def parse_membership_csv(file_bytes: bytes, date_format: Optional[str]) -> Dict[pd.Timestamp, set]:
    raw_members = pd.read_csv(io.BytesIO(file_bytes), encoding="utf-8-sig")
    raw_members.columns = raw_members.columns.str.strip().str.lower()
    if not {"date", "ticker"}.issubset(raw_members.columns):
        raise ValueError("File lịch sử thành viên cần có cột: date, ticker.")
    if date_format:
        raw_members["date"] = pd.to_datetime(raw_members["date"], format=date_format, errors="raise")
    else:
        raw_members["date"] = pd.to_datetime(raw_members["date"], errors="raise")
    raw_members["ticker"] = raw_members["ticker"].astype(str).str.strip().str.upper()
    return {day: set(g["ticker"]) for day, g in raw_members.groupby("date")}


def compute_indicators(price_panel: pd.DataFrame, cfg: Config) -> Dict[str, pd.DataFrame]:
    """Tính RSI (Wilder EWM) và MACD (EMA) giống notebook."""
    if not (0 < cfg.macd_fast < cfg.macd_slow and cfg.rsi_period > 0 and cfg.macd_signal > 0):
        raise ValueError("Chu kỳ chỉ báo không hợp lệ (cần 0 < MACD fast < MACD slow).")
    delta = price_panel.diff()
    gains = delta.clip(lower=0)
    losses = -delta.clip(upper=0)
    avg_up = gains.ewm(alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period).mean()
    avg_down = losses.ewm(alpha=1 / cfg.rsi_period, adjust=False, min_periods=cfg.rsi_period).mean()
    rsi = 100 - 100 / (1 + avg_up / avg_down)
    rsi = rsi.mask((avg_up == 0) & (avg_down == 0), 50)

    fast = price_panel.ewm(span=cfg.macd_fast, adjust=False, min_periods=cfg.macd_fast).mean()
    slow = price_panel.ewm(span=cfg.macd_slow, adjust=False, min_periods=cfg.macd_slow).mean()
    macd = fast - slow
    signal = macd.ewm(span=cfg.macd_signal, adjust=False, min_periods=cfg.macd_signal).mean()
    hist = macd - signal
    return {
        "rsi": rsi,
        "macd": macd,
        "signal": signal,
        "hist": hist,
        "hist_norm": hist / price_panel,
    }


def allowed_at(
    day: pd.Timestamp,
    all_tickers: pd.Index,
    membership: Optional[Dict[pd.Timestamp, set]],
) -> set:
    if membership is None:
        return set(all_tickers)
    known = [d for d in membership if d <= day]
    return membership[max(known)] if known else set()


def select_stocks(
    day: pd.Timestamp,
    cfg: Config,
    ind: Dict[str, pd.DataFrame],
    closes: pd.DataFrame,
    returns: pd.DataFrame,
    membership: Optional[Dict[pd.Timestamp, set]],
    limit_top_n: bool = True,
) -> pd.DataFrame:
    if not (1 <= cfg.top_n <= 20) or not (0 <= cfg.weight_rsi <= 1):
        raise ValueError("Top N phải trong [1, 20]; trọng số RSI phải trong [0, 1].")
    frame = pd.DataFrame({k: v.loc[day] for k, v in ind.items()})
    frame["close"] = closes.loc[day]
    past = returns.loc[:day].tail(cfg.lookback)
    enough = (
        past.notna().all()
        if len(past) == cfg.lookback
        else pd.Series(False, index=closes.columns)
    )
    frame = frame.loc[frame.index.isin(allowed_at(day, closes.columns, membership))]
    frame = frame.loc[
        frame["rsi"].between(cfg.rsi_min, cfg.rsi_max)
        & frame["hist"].gt(0)
        & frame["close"].notna()
        & enough.reindex(frame.index, fill_value=False)
    ].copy()
    frame["rank_rsi"] = frame["rsi"].rank(pct=True)
    frame["rank_macd"] = frame["hist_norm"].rank(pct=True)
    frame["score"] = cfg.weight_rsi * frame["rank_rsi"] + (1 - cfg.weight_rsi) * frame["rank_macd"]
    frame = frame.rename_axis("ticker").reset_index()
    frame = frame.sort_values(["score", "ticker"], ascending=[False, True])
    return frame.head(cfg.top_n) if limit_top_n else frame


def optimize_weights(
    day: pd.Timestamp,
    selected: pd.DataFrame,
    cfg: Config,
    returns: pd.DataFrame,
    method: str = "min_variance",
) -> pd.Series:
    names = selected["ticker"].tolist()
    if not (0 < cfg.max_weight <= 1):
        raise ValueError("max_weight phải thuộc (0, 1].")
    if not names:
        return pd.Series(dtype=float)

    n = len(names)
    invested = min(1.0, n * cfg.max_weight)
    initial = np.full(n, invested / n)

    if method == "equal" or n == 1:
        return pd.Series(initial, index=names)
    if method != "min_variance":
        raise ValueError(f"Phương pháp không được hỗ trợ: {method}")

    r = returns.loc[:day, names].tail(cfg.lookback)
    if len(r) != cfg.lookback or r.isna().any().any():
        raise ValueError("Thiếu dữ liệu để ước lượng ma trận hiệp phương sai.")

    cov = LedoitWolf().fit(r.to_numpy()).covariance_
    scale = max(float(np.trace(cov) / n), 1e-12)
    cov = cov / scale

    if np.isclose(invested, n * cfg.max_weight):
        return pd.Series(initial, index=names)

    sol = minimize(
        lambda w: w @ cov @ w,
        initial,
        jac=lambda w: 2 * cov @ w,
        method="SLSQP",
        bounds=[(0, cfg.max_weight)] * n,
        constraints=[
            {
                "type": "eq",
                "fun": lambda w: w.sum() - invested,
                "jac": lambda w: np.ones(n),
            }
        ],
        options={"ftol": 1e-11, "maxiter": 500},
    )
    if not sol.success or not np.isfinite(sol.x).all():
        raise RuntimeError(f"Tối ưu hóa thất bại tại {day.date()}: {sol.message}")

    w = np.asarray(sol.x, dtype=float)
    if abs(w.sum() - invested) > 1e-7 or (w < -1e-8).any() or (w > cfg.max_weight + 1e-7).any():
        raise RuntimeError(f"Nghiệm tỷ trọng vi phạm ràng buộc tại {day.date()}.")
    return pd.Series(w, index=names)


def portfolio_backtest(
    cfg: Config,
    start: pd.Timestamp,
    end: pd.Timestamp,
    closes: pd.DataFrame,
    opens: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    returns: pd.DataFrame,
    schedule: Dict[pd.Timestamp, pd.Timestamp],
    membership: Optional[Dict[pd.Timestamp, set]],
    indicator_cache: Dict[Tuple[int, int, int, int], Dict[str, pd.DataFrame]],
    initial_cash: float,
    cost_rate: float,
    method: str = "min_variance",
    keep_details: bool = False,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    if not (0 <= cost_rate < 1):
        raise ValueError("Phí giao dịch phải nằm trong [0, 1).")

    ind_key = (cfg.rsi_period, cfg.macd_fast, cfg.macd_slow, cfg.macd_signal)
    if ind_key not in indicator_cache:
        indicator_cache[ind_key] = compute_indicators(closes, cfg)
    ind = indicator_cache[ind_key]

    dates = closes.index
    cash = float(initial_cash)
    holdings = pd.Series(dtype=float)
    daily: List[dict] = []
    rebals: List[dict] = []
    trades: List[dict] = []

    start_ts, end_ts = pd.Timestamp(start), pd.Timestamp(end)
    period = dates[(dates >= start_ts) & (dates <= end_ts)]
    if len(period) == 0:
        raise ValueError("Kỳ đánh giá rỗng.")

    for day in period:
        day_cost = 0.0
        blocked = (
            day in schedule
            and volumes is not None
            and len(holdings) > 0
            and volumes.loc[day].reindex(holdings.index).fillna(0).le(0).any()
        )
        if day in schedule and not blocked:
            signal_day = schedule[day]
            selected = select_stocks(signal_day, cfg, ind, closes, returns, membership)
            weights = optimize_weights(signal_day, selected, cfg, returns, method)
            op = opens.loc[day]
            if op.reindex(holdings.index).isna().any():
                raise ValueError(f"Thiếu giá Open của mã đang giữ tại {day.date()}; kiểm tra dữ liệu.")

            unavailable = op.reindex(weights.index).isna()
            if volumes is not None:
                unavailable |= volumes.loc[day].reindex(weights.index).fillna(0).le(0)
            missing_buy = weights.index[unavailable]
            if len(missing_buy):
                weights = weights.copy()
                weights.loc[missing_buy] = 0.0

            all_names = holdings.index.union(weights.index)
            old_value = holdings.reindex(all_names, fill_value=0) * op.reindex(all_names).fillna(0)
            w = weights.reindex(all_names, fill_value=0)
            before = cash + old_value.sum()
            if before <= 0:
                raise RuntimeError(f"Equity không dương tại {day.date()}.")

            def balance(net: float) -> float:
                return net + cost_rate * (net * w - old_value).abs().sum() - before

            net = brentq(balance, 0, before) if cost_rate else before
            target = net * w
            trade_values = target - old_value
            day_cost = cost_rate * trade_values.abs().sum()
            cash = before - day_cost - target.sum()
            if cash < -1e-5:
                raise RuntimeError(f"Tiền mặt âm tại {day.date()}.")
            cash = max(float(cash), 0.0)
            active = target[target > 1e-9]
            holdings = active / op.reindex(active.index)

            if keep_details:
                scores = selected.set_index("ticker")["score"] if not selected.empty else pd.Series(dtype=float)
                for ticker in all_names:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": ticker,
                            "score": scores.get(ticker, np.nan),
                            "prior_weight": old_value[ticker] / before,
                            "target_weight": w[ticker],
                            "method": method,
                            "cash_weight": cash / net,
                            "unfilled_buy": ticker in missing_buy,
                        }
                    )
                    if abs(trade_values[ticker]) > 1e-9:
                        trades.append(
                            {
                                "date": day,
                                "signal_date": signal_day,
                                "ticker": ticker,
                                "side": "BUY" if trade_values[ticker] > 0 else "SELL",
                                "value": abs(trade_values[ticker]),
                                "open_price": op[ticker],
                                "quantity": abs(trade_values[ticker]) / op[ticker],
                                "cost": abs(trade_values[ticker]) * cost_rate,
                                "method": method,
                            }
                        )
                if len(all_names) == 0:
                    rebals.append(
                        {
                            "signal_date": signal_day,
                            "execution_date": day,
                            "ticker": "CASH",
                            "target_weight": 1.0,
                            "cash_weight": 1.0,
                            "method": method,
                        }
                    )
            turnover = trade_values.abs().sum() / before
        else:
            turnover = 0.0
            if blocked and keep_details:
                rebals.append(
                    {
                        "signal_date": schedule[day],
                        "execution_date": day,
                        "ticker": "BLOCKED",
                        "method": method,
                        "reason": "Held stock volume = 0; rebalance skipped",
                    }
                )

        marks = closes.loc[day].reindex(holdings.index)
        if marks.isna().any():
            raise ValueError(f"Thiếu giá Close của mã đang giữ tại {day.date()}; kiểm tra dữ liệu.")
        equity = cash + (holdings * marks).sum()
        daily.append(
            {
                "date": day,
                "equity": equity,
                "cash": cash,
                "cost": day_cost,
                "turnover": turnover,
                "holdings": len(holdings),
                "blocked_rebalance": bool(blocked),
            }
        )

    curve = pd.DataFrame(daily).set_index("date")
    curve["return"] = curve["equity"].pct_change()
    curve.iloc[0, curve.columns.get_loc("return")] = curve["equity"].iloc[0] / initial_cash - 1
    peak = curve["equity"].cummax().clip(lower=initial_cash)
    curve["drawdown"] = curve["equity"] / peak - 1
    return curve, pd.DataFrame(rebals), pd.DataFrame(trades)


def calc_metrics(curve: pd.DataFrame, initial_cash: float, risk_free_annual: float) -> Dict[str, float]:
    r = curve["return"]
    excess = r - ((1 + risk_free_annual) ** (1 / 252) - 1)
    sigma = r.std(ddof=1)
    sharpe = np.sqrt(252) * excess.mean() / sigma if sigma > 0 else np.nan
    total = curve["equity"].iloc[-1] / initial_cash - 1
    return {
        "Return": float(total),
        "CAGR": float((1 + total) ** (252 / len(curve)) - 1),
        "Volatility": float(sigma * np.sqrt(252)),
        "Sharpe": float(sharpe) if np.isfinite(sharpe) else np.nan,
        "MaxDrawdown": float(curve["drawdown"].min()),
        "TotalCost": float(curve["cost"].sum()),
        "TotalTurnover": float(curve["turnover"].sum()),
        "AvgHoldings": float(curve["holdings"].mean()),
        "InvestedDays": int(curve["holdings"].gt(0).sum()),
        "BlockedRebalances": int(curve["blocked_rebalance"].sum()),
    }


def generate_configs(
    base_cfg: Config,
    run_grid_search: bool,
    grid_rsi: Tuple[int, ...],
    grid_macd: Tuple[Tuple[int, int, int], ...],
    grid_w_rsi: Tuple[float, ...],
    grid_max_w: Tuple[float, ...],
    grid_lookback: Tuple[int, ...],
) -> List[Config]:
    configs = [base_cfg]
    if run_grid_search:
        for rsi_p, (fast, slow, sig), w_rsi, max_w, lb in itertools.product(
            grid_rsi, grid_macd, grid_w_rsi, grid_max_w, grid_lookback
        ):
            c = replace(
                base_cfg,
                rsi_period=int(rsi_p),
                macd_fast=int(fast),
                macd_slow=int(slow),
                macd_signal=int(sig),
                weight_rsi=float(w_rsi),
                max_weight=float(max_w),
                lookback=int(lb),
            )
            if c != base_cfg and c not in configs:
                configs.append(c)
    return configs


def build_excel_bytes(
    summary: pd.DataFrame,
    config_table: pd.DataFrame,
    grid_results: pd.DataFrame,
    train_curve: pd.DataFrame,
    test_curve: pd.DataFrame,
    equal_curve: pd.DataFrame,
    test_rebals: pd.DataFrame,
    test_trades: pd.DataFrame,
    train_rebals: pd.DataFrame,
    train_trades: pd.DataFrame,
    equal_rebals: pd.DataFrame,
    equal_trades: pd.DataFrame,
) -> bytes:
    """Xuất file Excel gồm đủ 12 sheet giống notebook."""
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        summary.to_excel(writer, sheet_name="Summary")
        config_table.to_excel(writer, sheet_name="Config", index=False)
        grid_results.replace([np.inf, -np.inf], np.nan).to_excel(
            writer, sheet_name="Training_Grid", index=False
        )
        train_curve.to_excel(writer, sheet_name="Train_Equity")
        test_curve.to_excel(writer, sheet_name="Test_Equity")
        equal_curve.to_excel(writer, sheet_name="Equal_Equity")
        test_rebals.to_excel(writer, sheet_name="Test_Weights", index=False)
        test_trades.to_excel(writer, sheet_name="Test_Trades", index=False)
        train_rebals.to_excel(writer, sheet_name="Train_Weights", index=False)
        train_trades.to_excel(writer, sheet_name="Train_Trades", index=False)
        equal_rebals.to_excel(writer, sheet_name="Equal_Weights", index=False)
        equal_trades.to_excel(writer, sheet_name="Equal_Trades", index=False)
    buf.seek(0)
    return buf.getvalue()


def run_sanity_checks(
    test_curve: pd.DataFrame,
    test_rebals: pd.DataFrame,
    train_trades: pd.DataFrame,
    test_trades: pd.DataFrame,
    equal_trades: pd.DataFrame,
    volumes: Optional[pd.DataFrame],
    test_start: pd.Timestamp,
    best_cfg: Config,
) -> List[Tuple[str, bool, str]]:
    """Thực hiện các kiểm định cơ bản tương ứng Mục 15 của notebook."""
    checks: List[Tuple[str, bool, str]] = []

    c1 = bool(test_curve.index.min() >= test_start)
    checks.append(
        (
            "Không rò rỉ mốc thời gian Test",
            c1,
            f"Phiên đầu Test: {test_curve.index.min().date()} ≥ {test_start.date()}",
        )
    )

    c2 = bool((test_curve["cash"] >= -1e-6).all())
    checks.append(
        (
            "Tiền mặt luôn không âm",
            c2,
            f"Giá trị tiền mặt nhỏ nhất: {test_curve['cash'].min():,.2f}",
        )
    )

    c3 = bool((test_curve["holdings"] <= best_cfg.top_n).all())
    checks.append(
        (
            f"Số mã nắm giữ không vượt Top {best_cfg.top_n}",
            c3,
            f"Số mã nắm giữ tối đa ghi nhận: {int(test_curve['holdings'].max())}",
        )
    )

    if not test_rebals.empty:
        c4 = bool((test_rebals["signal_date"] < test_rebals["execution_date"]).all())
        checks.append(
            (
                "Ngày tín hiệu luôn trước ngày khớp lệnh (T < T+1)",
                c4,
                f"Đã kiểm tra {len(test_rebals)} dòng tái cân bằng Test.",
            )
        )

        noncash = test_rebals[~test_rebals["ticker"].isin(["CASH", "BLOCKED"])]
        if not noncash.empty:
            max_tw = float(noncash["target_weight"].max())
            c5 = bool((noncash["target_weight"] <= best_cfg.max_weight + 1e-6).all())
            checks.append(
                (
                    f"Tỷ trọng từng mã ≤ max_weight ({best_cfg.max_weight:.0%})",
                    c5,
                    f"Tỷ trọng mục tiêu lớn nhất: {max_tw:.2%}",
                )
            )

            diffs = [
                abs(float(g["target_weight"].sum()) + float(g["cash_weight"].iloc[0]) - 1.0)
                for _, g in noncash.groupby("execution_date")
            ]
            max_diff = max(diffs) if diffs else 0.0
            c6 = bool(max_diff < 1e-6)
            checks.append(
                (
                    "Tổng tỷ trọng cổ phiếu + tiền mặt = 100%",
                    c6,
                    f"Sai số tuyệt đối lớn nhất: {max_diff:.2e}",
                )
            )
        else:
            checks.append(
                ("Tỷ trọng cổ phiếu + tiền mặt = 100%", True, "Danh mục Test hoàn toàn bằng tiền mặt.")
            )

    if volumes is not None:
        all_ok = True
        total_checked = 0
        for logs in (train_trades, test_trades, equal_trades):
            if logs.empty:
                continue
            for row in logs.itertuples():
                total_checked += 1
                if volumes.at[row.date, row.ticker] <= 0:
                    all_ok = False
                    break
        checks.append(
            (
                "Không khớp lệnh tại phiên volume = 0",
                all_ok,
                f"Đã kiểm tra {total_checked:,} dòng lệnh (Train + Test MinVar + Test EW).",
            )
        )
    else:
        checks.append(
            (
                "Kiểm tra volume = 0",
                True,
                "Dữ liệu không có cột volume; bỏ qua kiểm tra không phát sinh giao dịch.",
            )
        )

    return checks


@st.cache_data(show_spinner=False)
def run_full_pipeline_cached(
    data_key: str,
    file_bytes: Optional[bytes],
    use_demo: bool,
    date_format: Optional[str],
    adjusted: bool,
    membership_bytes: Optional[bytes],
    initial_cash: float,
    cost_rate: float,
    risk_free_annual: float,
    train_ratio: float,
    base_cfg: Config,
    run_grid_search: bool,
    grid_rsi: Tuple[int, ...],
    grid_macd: Tuple[Tuple[int, int, int], ...],
    grid_w_rsi: Tuple[float, ...],
    grid_max_w: Tuple[float, ...],
    grid_lookback: Tuple[int, ...],
) -> dict:
    """Chạy toàn bộ pipeline: chuẩn bị dữ liệu, chia Train/Test, Grid Search, Backtest, Kiểm định."""
    _ = data_key  # khóa cache để phân biệt nguồn file

    if use_demo:
        data = make_demo_data()
    else:
        assert file_bytes is not None
        data = load_and_prepare_csv(file_bytes, date_format=date_format, adjusted=adjusted)

    membership = (
        parse_membership_csv(membership_bytes, date_format=date_format)
        if membership_bytes is not None
        else None
    )

    closes = data.pivot(index="date", columns="ticker", values="Close").sort_index()
    opens = data.pivot(index="date", columns="ticker", values="Open").reindex_like(closes)
    volumes = (
        data.pivot(index="date", columns="ticker", values="Volume").reindex_like(closes)
        if "Volume" in data.columns
        else None
    )
    dates = closes.index
    returns = closes.pct_change(fill_method=None)

    month_end = dates.to_series().groupby(dates.to_period("M")).last()
    schedule = {dates[dates.get_loc(t) + 1]: t for t in month_end if dates.get_loc(t) + 1 < len(dates)}

    max_lb = max(grid_lookback) if (run_grid_search and grid_lookback) else base_cfg.lookback
    warmup = max(252, base_cfg.lookback + 1, max_lb + 1)
    if len(dates) < warmup + 126:
        raise ValueError(
            f"Dữ liệu quá ngắn ({len(dates)} phiên). Cần tối thiểu {warmup + 126} phiên để warm-up và kiểm định."
        )

    evaluation_dates = dates[warmup:]
    months = evaluation_dates.to_period("M").unique()
    split = int(len(months) * train_ratio)
    if not (2 <= split <= len(months) - 2):
        raise ValueError("Không đủ số tháng để chia tập Training và Test. Hãy điều chỉnh tỷ lệ Train.")

    train_start = evaluation_dates[0]
    train_end = evaluation_dates[evaluation_dates.to_period("M") == months[split - 1]][-1]
    test_start = evaluation_dates[evaluation_dates.to_period("M") == months[split]][0]
    test_end = evaluation_dates[-1]

    indicator_cache: Dict[Tuple[int, int, int, int], Dict[str, pd.DataFrame]] = {}
    configs = generate_configs(
        base_cfg,
        run_grid_search,
        grid_rsi,
        grid_macd,
        grid_w_rsi,
        grid_max_w,
        grid_lookback,
    )

    search_rows: List[dict] = []
    best_cfg: Optional[Config] = None
    best_score = -np.inf

    for cfg in configs:
        curve, _, _ = portfolio_backtest(
            cfg=cfg,
            start=train_start,
            end=train_end,
            closes=closes,
            opens=opens,
            volumes=volumes,
            returns=returns,
            schedule=schedule,
            membership=membership,
            indicator_cache=indicator_cache,
            initial_cash=initial_cash,
            cost_rate=cost_rate,
            method="min_variance",
            keep_details=False,
        )
        m = calc_metrics(curve, initial_cash, risk_free_annual)
        score = m["Sharpe"] if m["InvestedDays"] > 0 and np.isfinite(m["Sharpe"]) else -np.inf
        row = {**asdict(cfg), **m, "objective": score}
        row["macd_label"] = f"{cfg.macd_fast}/{cfg.macd_slow}/{cfg.macd_signal}"
        search_rows.append(row)
        if score > best_score:
            best_cfg, best_score = cfg, score

    if best_cfg is None:
        raise RuntimeError("Không có cấu hình nào có Sharpe hợp lệ trên tập Training.")

    grid_results = pd.DataFrame(search_rows).sort_values("objective", ascending=False).reset_index(drop=True)

    train_curve, train_rebals, train_trades = portfolio_backtest(
        best_cfg, train_start, train_end, closes, opens, volumes, returns, schedule,
        membership, indicator_cache, initial_cash, cost_rate, "min_variance", True
    )
    test_curve, test_rebals, test_trades = portfolio_backtest(
        best_cfg, test_start, test_end, closes, opens, volumes, returns, schedule,
        membership, indicator_cache, initial_cash, cost_rate, "min_variance", True
    )
    equal_curve, equal_rebals, equal_trades = portfolio_backtest(
        best_cfg, test_start, test_end, closes, opens, volumes, returns, schedule,
        membership, indicator_cache, initial_cash, cost_rate, "equal", True
    )

    summary = pd.DataFrame(
        {
            "Training Min Variance": calc_metrics(train_curve, initial_cash, risk_free_annual),
            "Test Min Variance": calc_metrics(test_curve, initial_cash, risk_free_annual),
            "Test Equal Weight": calc_metrics(equal_curve, initial_cash, risk_free_annual),
        }
    ).T

    config_table = pd.DataFrame(
        [
            {
                **asdict(best_cfg),
                "demo": use_demo,
                "initial_cash": initial_cash,
                "cost_rate": cost_rate,
                "risk_free": risk_free_annual,
                "train_start": train_start,
                "train_end": train_end,
                "test_start": test_start,
                "test_end": test_end,
                "membership_history": bool(membership),
            }
        ]
    )

    excel_bytes = build_excel_bytes(
        summary=summary,
        config_table=config_table,
        grid_results=grid_results,
        train_curve=train_curve,
        test_curve=test_curve,
        equal_curve=equal_curve,
        test_rebals=test_rebals,
        test_trades=test_trades,
        train_rebals=train_rebals,
        train_trades=train_trades,
        equal_rebals=equal_rebals,
        equal_trades=equal_trades,
    )

    sanity_checks = run_sanity_checks(
        test_curve, test_rebals, train_trades, test_trades, equal_trades,
        volumes, test_start, best_cfg
    )

    best_ind_key = (best_cfg.rsi_period, best_cfg.macd_fast, best_cfg.macd_slow, best_cfg.macd_signal)
    best_ind = indicator_cache.get(best_ind_key) or compute_indicators(closes, best_cfg)

    vol_zero_total = int(volumes.eq(0).sum().sum()) if volumes is not None else None
    vol_zero_by_ticker = (
        volumes.eq(0).sum().sort_values(ascending=False).loc[lambda s: s > 0]
        if volumes is not None
        else pd.Series(dtype=int)
    )

    return {
        "closes": closes,
        "opens": opens,
        "volumes": volumes,
        "returns": returns,
        "membership": membership,
        "best_cfg": best_cfg,
        "best_ind": best_ind,
        "grid_results": grid_results,
        "n_configs": len(configs),
        "train_start": train_start,
        "train_end": train_end,
        "test_start": test_start,
        "test_end": test_end,
        "warmup": warmup,
        "train_curve": train_curve,
        "train_rebals": train_rebals,
        "train_trades": train_trades,
        "test_curve": test_curve,
        "test_rebals": test_rebals,
        "test_trades": test_trades,
        "equal_curve": equal_curve,
        "equal_rebals": equal_rebals,
        "equal_trades": equal_trades,
        "summary": summary,
        "config_table": config_table,
        "excel_bytes": excel_bytes,
        "sanity_checks": sanity_checks,
        "vol_zero_total": vol_zero_total,
        "vol_zero_by_ticker": vol_zero_by_ticker,
        "missing_close_cells": int(closes.isna().sum().sum()),
        "n_rows_raw": int(len(data)),
    }


def render_kpi_card(label: str, value: str, delta: str = "", delta_cls: str = "kpi-neu") -> str:
    delta_html = f'<div class="kpi-delta {delta_cls}">{delta}</div>' if delta else ""
    return (
        f'<div class="kpi-card">'
        f'<div class="kpi-label">{label}</div>'
        f'<div class="kpi-value">{value}</div>'
        f"{delta_html}"
        f"</div>"
    )


def format_summary_table(summary: pd.DataFrame) -> pd.DataFrame:
    out = pd.DataFrame(index=summary.index)
    out["Tổng lợi suất"] = summary["Return"].map(lambda x: f"{x * 100:+.2f}%")
    out["CAGR"] = summary["CAGR"].map(lambda x: f"{x * 100:+.2f}%")
    out["Biến động (năm)"] = summary["Volatility"].map(lambda x: f"{x * 100:.2f}%")
    out["Sharpe"] = summary["Sharpe"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
    out["Max Drawdown"] = summary["MaxDrawdown"].map(lambda x: f"{x * 100:.2f}%")
    out["Tổng chi phí"] = summary["TotalCost"].map(lambda x: f"{x:,.2f}")
    out["Turnover (tổng)"] = summary["TotalTurnover"].map(lambda x: f"{x:.2f}×")
    out["Số mã TB"] = summary["AvgHoldings"].map(lambda x: f"{x:.2f}")
    out["Phiên có CP"] = summary["InvestedDays"].map(lambda x: f"{int(x):,}")
    out["Kỳ hoãn (vol=0)"] = summary["BlockedRebalances"].map(lambda x: f"{int(x)}")
    return out


# =============================================================================
# HEADER CHÍNH
# =============================================================================
st.markdown(
    """
    <div class="hero-box">
        <h1>📈 Tối ưu hóa Danh mục Đầu tư: RSI + MACD → Top 5 → Minimum Variance</h1>
        <p>
            Luồng nghiên cứu định lượng khép kín: <strong>Dữ liệu giá</strong> → <strong>RSI / MACD</strong> →
            <strong>Sàng lọc &amp; Chấm điểm</strong> → <strong>Top 5</strong> →
            <strong>Minimum Variance (Ledoit–Wolf)</strong> → <strong>Tái cân bằng hàng tháng</strong> →
            <strong>Backtest ngoài mẫu &amp; Đối chứng Equal Weight</strong>.
        </p>
        <div class="badge-row">
            <span class="hero-badge">Wilder RSI &amp; MACD Histogram</span>
            <span class="hero-badge">Ledoit–Wolf Shrinkage Covariance</span>
            <span class="hero-badge">Tái cân bằng T (Close) → T+1 (Open)</span>
            <span class="hero-badge">Bảo vệ thanh khoản Volume = 0</span>
            <span class="hero-badge">Xuất báo cáo Excel 12 Sheet</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)


# =============================================================================
# SIDEBAR CẤU HÌNH
# =============================================================================
with st.sidebar:
    st.header("⚙️ Cấu hình nghiên cứu")

    default_exists = DEFAULT_CSV_PATH.exists()
    source_options = []
    if default_exists:
        source_options.append(f"Dùng {DEFAULT_CSV_NAME} (có sẵn)")
    source_options.extend(["Tải lên file CSV giá", "Chế độ Demo (dữ liệu giả định)"])

    data_source = st.radio("1. Nguồn dữ liệu giá", options=source_options, index=0)

    uploaded_csv = None
    if data_source == "Tải lên file CSV giá":
        uploaded_csv = st.file_uploader(
            "Chọn file CSV (cần: date, ticker, open/close hoặc adj_open/adj_close)",
            type=["csv"],
            key="price_csv_uploader",
        )

    use_demo = data_source == "Chế độ Demo (dữ liệu giả định)"

    with st.expander("📄 Tùy chọn đọc CSV & Universe", expanded=False):
        fmt_choice = st.selectbox(
            "Định dạng ngày (date)",
            options=["%m/%d/%Y", "%Y-%m-%d", "%d/%m/%Y", "Tự động (Auto)"],
            index=0,
            help="File HOSE_2020_2023.csv sử dụng định dạng tháng/ngày/năm (%m/%d/%Y).",
        )
        date_format = None if fmt_choice == "Tự động (Auto)" else fmt_choice
        adjusted = st.checkbox(
            "Dùng giá điều chỉnh (adj_open / adj_close)",
            value=True,
        )
        membership_file = st.file_uploader(
            "CSV lịch sử thành viên Universe (tùy chọn: date, ticker)",
            type=["csv"],
            key="membership_csv_uploader",
        )

    with st.form("params_form"):
        st.subheader("2. Vốn, chi phí & chia mẫu")
        initial_cash = st.number_input(
            "Vốn ban đầu (cùng đơn vị giá)",
            min_value=1_000.0,
            value=1_000_000.0,
            step=100_000.0,
            format="%.0f",
        )
        cost_rate_pct = st.number_input(
            "Phí giao dịch mỗi chiều (%)",
            min_value=0.0,
            max_value=5.0,
            value=0.15,
            step=0.05,
            format="%.2f",
            help="Mặc định 0.15% mỗi chiều mua/bán giống notebook.",
        )
        rf_pct = st.number_input(
            "Lãi suất phi rủi ro năm (%)",
            min_value=0.0,
            max_value=20.0,
            value=0.0,
            step=0.5,
            format="%.2f",
        )
        train_ratio = st.slider(
            "Tỷ lệ tập Training (theo tháng)",
            min_value=0.50,
            max_value=0.85,
            value=0.70,
            step=0.05,
        )
        top_n = st.number_input(
            "Số mã tối đa (Top N)",
            min_value=1,
            max_value=20,
            value=5,
            step=1,
            help="Mặc định của notebook là Top 5.",
        )

        with st.expander("3. Cấu hình cơ sở (BASE)", expanded=False):
            c1, c2 = st.columns(2)
            base_rsi_period = c1.number_input("RSI period", min_value=2, max_value=50, value=14)
            base_lookback = c2.number_input("Lookback (phiên)", min_value=20, max_value=504, value=126)

            c3, c4 = st.columns(2)
            base_rsi_min = c3.number_input("RSI tối thiểu", min_value=0.0, max_value=100.0, value=50.0, step=1.0)
            base_rsi_max = c4.number_input("RSI tối đa", min_value=0.0, max_value=100.0, value=80.0, step=1.0)

            c5, c6, c7 = st.columns(3)
            base_macd_fast = c5.number_input("MACD fast", min_value=2, max_value=50, value=12)
            base_macd_slow = c6.number_input("MACD slow", min_value=3, max_value=100, value=26)
            base_macd_sig = c7.number_input("Signal", min_value=2, max_value=50, value=9)

            base_w_rsi = st.slider("Trọng số RSI trong điểm", 0.0, 1.0, 0.5, 0.05)
            base_max_w = st.slider("Trần tỷ trọng mỗi mã (max_weight)", 0.05, 1.0, 0.25, 0.05)

        with st.expander("4. Tối ưu hóa Grid Search (Training)", expanded=True):
            run_grid = st.checkbox("Bật Grid Search trên Training", value=True)
            grid_rsi = st.multiselect(
                "Chu kỳ RSI",
                options=[7, 10, 14, 21],
                default=[10, 14],
            )
            macd_options = [f"{f}/{s}/{sg}" for f, s, sg in MACD_PRESETS]
            grid_macd_str = st.multiselect(
                "Bộ tham số MACD (fast/slow/signal)",
                options=macd_options,
                default=["12/26/9", "8/21/5"],
            )
            grid_w_rsi = st.multiselect(
                "Trọng số RSI (weight_rsi)",
                options=[0.0, 0.2, 0.3, 0.5, 0.7, 0.8, 1.0],
                default=[0.3, 0.5, 0.7],
            )
            grid_max_w = st.multiselect(
                "Trần tỷ trọng (max_weight)",
                options=[0.20, 0.25, 0.30, 0.40, 0.50],
                default=[0.20, 0.30],
            )
            grid_lookback = st.multiselect(
                "Cửa sổ hiệp phương sai (lookback)",
                options=[63, 126, 189, 252],
                default=[63, 126],
            )

            n_grid_est = (
                len(grid_rsi) * len(grid_macd_str) * len(grid_w_rsi) * len(grid_max_w) * len(grid_lookback)
                if run_grid
                else 0
            )
            st.caption(
                f"Dự kiến kiểm tra tối đa **{n_grid_est + 1}** cấu hình (gồm BASE)."
                if run_grid
                else "Chỉ backtest cấu hình cơ sở (BASE)."
            )

        submitted = st.form_submit_button("🚀 Chạy Backtest & Tối ưu", type="primary", use_container_width=True)

# Xử lý dữ liệu đầu vào
file_bytes: Optional[bytes] = None
data_key = "demo"
source_label = "Dữ liệu giả định (Demo)"

if not use_demo:
    if data_source == "Tải lên file CSV giá":
        if uploaded_csv is None:
            st.info("👈 Vui lòng tải lên file CSV dữ liệu giá ở thanh bên trái (hoặc chọn dùng file có sẵn / chế độ Demo).")
            st.stop()
        file_bytes = uploaded_csv.getvalue()
        data_key = f"upload:{uploaded_csv.name}:{hashlib.md5(file_bytes).hexdigest()}"
        source_label = f"File tải lên: {uploaded_csv.name}"
    else:
        file_bytes = DEFAULT_CSV_PATH.read_bytes()
        data_key = f"local:{DEFAULT_CSV_NAME}:{hashlib.md5(file_bytes).hexdigest()}"
        source_label = f"Dữ liệu mặc định: {DEFAULT_CSV_NAME}"

membership_bytes: Optional[bytes] = membership_file.getvalue() if membership_file is not None else None
if membership_bytes is not None:
    data_key += f"|mem:{hashlib.md5(membership_bytes).hexdigest()}"

# Kiểm tra hợp lệ cơ bản
if base_rsi_min >= base_rsi_max:
    st.error("Giá trị `RSI tối thiểu` phải nhỏ hơn `RSI tối đa`.")
    st.stop()
if base_macd_fast >= base_macd_slow:
    st.error("Giá trị `MACD fast` phải nhỏ hơn `MACD slow`.")
    st.stop()
if run_grid and not all([grid_rsi, grid_macd_str, grid_w_rsi, grid_max_w, grid_lookback]):
    st.error("Khi bật Grid Search, mỗi danh sách tham số phải có ít nhất 1 giá trị.")
    st.stop()

grid_macd_tuples = tuple(
    tuple(int(x) for x in s.split("/")) for s in grid_macd_str
)
base_cfg = Config(
    rsi_period=int(base_rsi_period),
    macd_fast=int(base_macd_fast),
    macd_slow=int(base_macd_slow),
    macd_signal=int(base_macd_sig),
    rsi_min=float(base_rsi_min),
    rsi_max=float(base_rsi_max),
    weight_rsi=float(base_w_rsi),
    top_n=int(top_n),
    max_weight=float(base_max_w),
    lookback=int(base_lookback),
)

# Chạy pipeline (có cache)
try:
    with st.spinner("Đang tải dữ liệu, chạy Grid Search (Training) và Backtest ngoài mẫu..."):
        res = run_full_pipeline_cached(
            data_key=data_key,
            file_bytes=file_bytes,
            use_demo=use_demo,
            date_format=date_format,
            adjusted=adjusted,
            membership_bytes=membership_bytes,
            initial_cash=float(initial_cash),
            cost_rate=float(cost_rate_pct) / 100.0,
            risk_free_annual=float(rf_pct) / 100.0,
            train_ratio=float(train_ratio),
            base_cfg=base_cfg,
            run_grid_search=bool(run_grid),
            grid_rsi=tuple(int(x) for x in grid_rsi),
            grid_macd=grid_macd_tuples,
            grid_w_rsi=tuple(float(x) for x in grid_w_rsi),
            grid_max_w=tuple(float(x) for x in grid_max_w),
            grid_lookback=tuple(int(x) for x in grid_lookback),
        )
except Exception as exc:
    st.error(f"Đã xảy ra lỗi khi xử lý dữ liệu hoặc chạy mô hình: {exc}")
    st.stop()

# Giải nén kết quả
closes: pd.DataFrame = res["closes"]
opens: pd.DataFrame = res["opens"]
volumes: Optional[pd.DataFrame] = res["volumes"]
returns: pd.DataFrame = res["returns"]
membership = res["membership"]
best_cfg: Config = res["best_cfg"]
best_ind: Dict[str, pd.DataFrame] = res["best_ind"]
grid_results: pd.DataFrame = res["grid_results"]
summary: pd.DataFrame = res["summary"]
train_curve: pd.DataFrame = res["train_curve"]
test_curve: pd.DataFrame = res["test_curve"]
equal_curve: pd.DataFrame = res["equal_curve"]
train_rebals: pd.DataFrame = res["train_rebals"]
test_rebals: pd.DataFrame = res["test_rebals"]
equal_rebals: pd.DataFrame = res["equal_rebals"]
train_trades: pd.DataFrame = res["train_trades"]
test_trades: pd.DataFrame = res["test_trades"]
equal_trades: pd.DataFrame = res["equal_trades"]
train_start, train_end = res["train_start"], res["train_end"]
test_start, test_end = res["test_start"], res["test_end"]

# Banner trạng thái dữ liệu
if use_demo:
    st.warning("⚠️ **DỮ LIỆU GIẢ ĐỊNH (DEMO)** — Không phải dữ liệu thị trường thực tế; chỉ dùng để kiểm thử kỹ thuật.")
elif membership is None:
    st.info(
        f"ℹ️ **{source_label}** | **{len(closes):,} phiên × {closes.shape[1]} mã** "
        f"({closes.index.min().date()} → {closes.index.max().date()}) | "
        f"Train: `{train_start.date()} → {train_end.date()}` | "
        f"Test: `{test_start.date()} → {test_end.date()}` — "
        f"*Lưu ý: không có CSV lịch sử thành viên nên Universe có thể chịu survivorship bias.*"
    )
else:
    st.success(
        f"✅ **{source_label}** (có lịch sử thành viên Universe) | "
        f"**{len(closes):,} phiên × {closes.shape[1]} mã** "
        f"({closes.index.min().date()} → {closes.index.max().date()}) | "
        f"Train: `{train_start.date()} → {train_end.date()}` | "
        f"Test: `{test_start.date()} → {test_end.date()}`"
    )

# =============================================================================
# CÁC TAB NỘI DUNG
# =============================================================================
tab_overview, tab_portfolio, tab_grid, tab_ticker, tab_logs, tab_audit = st.tabs(
    [
        "📊 Tổng quan & Hiệu suất",
        "💼 Danh mục & Phân bổ",
        "🔍 Grid Search (Training)",
        "📈 Phân tích mã & Tín hiệu",
        "🧾 Nhật ký & Giao dịch",
        "✅ Kiểm định & Dữ liệu",
    ]
)

# -----------------------------------------------------------------------------
# TAB 1: TỔNG QUAN & HIỆU SUẤT
# -----------------------------------------------------------------------------
with tab_overview:
    mv_m = summary.loc["Test Min Variance"]
    ew_m = summary.loc["Test Equal Weight"]
    tr_m = summary.loc["Training Min Variance"]

    diff_ret = (mv_m["Return"] - ew_m["Return"]) * 100
    diff_cagr = (mv_m["CAGR"] - ew_m["CAGR"]) * 100
    diff_sharpe = mv_m["Sharpe"] - ew_m["Sharpe"] if (pd.notna(mv_m["Sharpe"]) and pd.notna(ew_m["Sharpe"])) else np.nan
    diff_mdd = (mv_m["MaxDrawdown"] - ew_m["MaxDrawdown"]) * 100
    diff_vol = (mv_m["Volatility"] - ew_m["Volatility"]) * 100

    k1, k2, k3, k4, k5, k6 = st.columns(6)
    with k1:
        st.markdown(
            render_kpi_card(
                "Lợi suất Test (MinVar)",
                f"{mv_m['Return'] * 100:+.2f}%",
                f"{diff_ret:+.2f}% vs Equal Weight",
                "kpi-pos" if diff_ret >= 0 else "kpi-neg",
            ),
            unsafe_allow_html=True,
        )
    with k2:
        st.markdown(
            render_kpi_card(
                "CAGR Test",
                f"{mv_m['CAGR'] * 100:+.2f}%",
                f"{diff_cagr:+.2f}% vs EW",
                "kpi-pos" if diff_cagr >= 0 else "kpi-neg",
            ),
            unsafe_allow_html=True,
        )
    with k3:
        s_txt = f"{mv_m['Sharpe']:.4f}" if pd.notna(mv_m["Sharpe"]) else "N/A"
        sd_txt = f"{diff_sharpe:+.4f} vs EW" if pd.notna(diff_sharpe) else ""
        st.markdown(
            render_kpi_card(
                "Sharpe Test",
                s_txt,
                sd_txt,
                "kpi-pos" if (pd.notna(diff_sharpe) and diff_sharpe >= 0) else "kpi-neg",
            ),
            unsafe_allow_html=True,
        )
    with k4:
        st.markdown(
            render_kpi_card(
                "Max Drawdown Test",
                f"{mv_m['MaxDrawdown'] * 100:.2f}%",
                f"{diff_mdd:+.2f}% vs EW",
                "kpi-pos" if diff_mdd >= 0 else "kpi-neg",
            ),
            unsafe_allow_html=True,
        )
    with k5:
        st.markdown(
            render_kpi_card(
                "Biến động năm",
                f"{mv_m['Volatility'] * 100:.2f}%",
                f"{diff_vol:+.2f}% vs EW",
                "kpi-pos" if diff_vol <= 0 else "kpi-neg",
            ),
            unsafe_allow_html=True,
        )
    with k6:
        st.markdown(
            render_kpi_card(
                "Số mã nắm giữ TB",
                f"{mv_m['AvgHoldings']:.2f} / {best_cfg.top_n}",
                f"Phí: {mv_m['TotalCost']:,.0f}",
                "kpi-neu",
            ),
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)

    # Bộ tham số khóa trước Test
    st.markdown("##### 🔒 Bộ tham số tối ưu đã khóa từ Training (trước khi xem Test)")
    p_cols = st.columns(6)
    p_cols[0].metric("RSI Period", f"{best_cfg.rsi_period}")
    p_cols[1].metric("MACD (F/S/Sig)", f"{best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal}")
    p_cols[2].metric("Trọng số RSI / MACD", f"{best_cfg.weight_rsi:.0%} / {1 - best_cfg.weight_rsi:.0%}")
    p_cols[3].metric("Trần tỷ trọng", f"{best_cfg.max_weight:.0%}")
    p_cols[4].metric("Lookback", f"{best_cfg.lookback} phiên")
    p_cols[5].metric("Cấu hình đã thử", f"{res['n_configs']}")

    # Biểu đồ Equity & Drawdown ngoài mẫu
    st.markdown("##### 📈 Đường cong vốn (Base 100) & Drawdown ngoài mẫu (Out-of-Sample)")
    show_train_chart = st.checkbox("Hiển thị thêm giai đoạn Training (chỉ mang tính tham khảo)", value=False)

    prefix_label = "DEMO - " if use_demo else ""
    fig_eq = make_subplots(
        rows=2,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.07,
        row_heights=[0.65, 0.35],
        subplot_titles=(
            f"{prefix_label}Out-of-sample Equity (Base 100)",
            "Drawdown (%)",
        ),
    )

    if show_train_chart:
        fig_eq.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["equity"] / initial_cash * 100,
                name="Training Min Variance",
                line=dict(color="#64748b", width=1.8, dash="dot"),
            ),
            row=1,
            col=1,
        )
        fig_eq.add_trace(
            go.Scatter(
                x=train_curve.index,
                y=train_curve["drawdown"] * 100,
                name="Training Drawdown",
                line=dict(color="#64748b", width=1.4, dash="dot"),
                showlegend=False,
            ),
            row=2,
            col=1,
        )

    fig_eq.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["equity"] / initial_cash * 100,
            name="Test Min Variance",
            line=dict(color="#2563eb", width=2.6),
            hovertemplate="%{x|%Y-%m-%d}<br>Equity: %{y:.2f}<extra>Min Variance</extra>",
        ),
        row=1,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["equity"] / initial_cash * 100,
            name="Test Equal Weight",
            line=dict(color="#f59e0b", width=2.1, dash="dash"),
            hovertemplate="%{x|%Y-%m-%d}<br>Equity: %{y:.2f}<extra>Equal Weight</extra>",
        ),
        row=1,
        col=1,
    )
    fig_eq.add_hline(y=100, line_width=1, line_dash="dot", line_color="rgba(148,163,184,0.6)", row=1, col=1)

    fig_eq.add_trace(
        go.Scatter(
            x=test_curve.index,
            y=test_curve["drawdown"] * 100,
            name="MinVar Drawdown",
            line=dict(color="#2563eb", width=1.8),
            fill="tozeroy",
            fillcolor="rgba(37, 99, 235, 0.14)",
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra>Min Variance</extra>",
        ),
        row=2,
        col=1,
    )
    fig_eq.add_trace(
        go.Scatter(
            x=equal_curve.index,
            y=equal_curve["drawdown"] * 100,
            name="EW Drawdown",
            line=dict(color="#f59e0b", width=1.5, dash="dash"),
            showlegend=False,
            hovertemplate="%{x|%Y-%m-%d}<br>DD: %{y:.2f}%<extra>Equal Weight</extra>",
        ),
        row=2,
        col=1,
    )

    fig_eq.update_yaxes(title_text="Equity (Base 100)", row=1, col=1)
    fig_eq.update_yaxes(title_text="Drawdown (%)", row=2, col=1)
    fig_eq.update_layout(
        height=560,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.05, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(fig_eq, use_container_width=True)

    # Bảng so sánh hiệu suất
    st.markdown("##### 📋 Bảng tổng hợp chỉ tiêu đánh giá")
    st.dataframe(format_summary_table(summary), use_container_width=True)

    # Heatmap lợi suất theo tháng (Test Min Variance)
    st.markdown("##### 🗓️ Lợi suất theo tháng — Test Min Variance (%)")
    monthly_ret = (1 + test_curve["return"]).resample("ME").prod() - 1
    if not monthly_ret.empty:
        m_df = pd.DataFrame(
            {
                "Năm": monthly_ret.index.year,
                "Tháng": monthly_ret.index.month,
                "ReturnPct": monthly_ret.values * 100,
            }
        )
        piv = m_df.pivot(index="Năm", columns="Tháng", values="ReturnPct")
        piv.columns = [f"T{c}" for c in piv.columns]
        fig_hm = go.Figure(
            data=go.Heatmap(
                z=piv.values,
                x=piv.columns.tolist(),
                y=[str(y) for y in piv.index.tolist()],
                colorscale="RdYlGn",
                zmid=0,
                text=[[f"{v:+.2f}%" if pd.notna(v) else "" for v in row] for row in piv.values],
                texttemplate="%{text}",
                textfont={"size": 12},
                hovertemplate="Năm %{y} - %{x}: %{z:+.2f}%<extra></extra>",
            )
        )
        fig_hm.update_layout(
            height=max(180, 60 * len(piv) + 90),
            margin=dict(l=20, r=20, t=20, b=20),
        )
        st.plotly_chart(fig_hm, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 2: DANH MỤC & PHÂN BỔ
# -----------------------------------------------------------------------------
with tab_portfolio:
    st.markdown("##### 🥧 Tỷ trọng mục tiêu kỳ tái cân bằng (Test Min Variance)")

    if test_rebals.empty:
        st.warning("Không có kỳ tái cân bằng nào trong giai đoạn Test.")
    else:
        completed = test_rebals.loc[test_rebals["ticker"].ne("BLOCKED")].copy()
        if completed.empty:
            st.warning("Tất cả các kỳ tái cân bằng trong giai đoạn Test đều bị hoãn do mã đang giữ có volume = 0.")
        else:
            exec_dates = sorted(completed["execution_date"].unique(), reverse=True)

            sel_col, info_col = st.columns([2, 3])
            with sel_col:
                chosen_exec = st.selectbox(
                    "Chọn ngày tái cân bằng để xem chi tiết",
                    options=exec_dates,
                    index=0,
                    format_func=lambda d: pd.Timestamp(d).strftime("%Y-%m-%d"),
                )
            chosen_df = completed.loc[completed["execution_date"].eq(chosen_exec)].copy()
            sig_date = pd.Timestamp(chosen_df["signal_date"].iloc[0]).strftime("%Y-%m-%d")
            cash_w = float(chosen_df["cash_weight"].iloc[0]) if "cash_weight" in chosen_df.columns else 0.0

            with info_col:
                st.markdown(
                    f"**Ngày tín hiệu (T):** `{sig_date}` &nbsp;|&nbsp; "
                    f"**Ngày khớp lệnh (T+1):** `{pd.Timestamp(chosen_exec).strftime('%Y-%m-%d')}` &nbsp;|&nbsp; "
                    f"**Tỷ trọng tiền mặt sau phí:** `{cash_w:.2%}`"
                )

            # Bar chart + table
            bar_data = chosen_df.loc[chosen_df["target_weight"].gt(1e-9), ["ticker", "target_weight"]].copy()
            if "CASH" not in bar_data["ticker"].values and cash_w > 1e-6:
                bar_data = pd.concat(
                    [bar_data, pd.DataFrame([{"ticker": "CASH", "target_weight": cash_w}])],
                    ignore_index=True,
                )
            bar_data = bar_data.sort_values("target_weight", ascending=False).reset_index(drop=True)
            bar_data["weight_pct"] = bar_data["target_weight"] * 100
            bar_data["weight_label"] = bar_data["weight_pct"].map(lambda x: f"{x:.1f}%")

            ch_col1, ch_col2 = st.columns([1.2, 1.3])
            with ch_col1:
                fig_bar = px.bar(
                    bar_data,
                    x="ticker",
                    y="weight_pct",
                    text="weight_label",
                    color="ticker",
                    color_discrete_map={"CASH": "#94a3b8"},
                    labels={"ticker": "Mã", "weight_pct": "Tỷ trọng (%)"},
                    title=f"{prefix_label}Tỷ trọng mục tiêu ngày {pd.Timestamp(chosen_exec).strftime('%Y-%m-%d')}",
                )
                fig_bar.update_traces(textposition="outside")
                fig_bar.update_layout(
                    showlegend=False,
                    height=360,
                    yaxis_range=[0, max(35.0, float(bar_data["weight_pct"].max()) * 1.2)],
                    margin=dict(l=20, r=20, t=45, b=20),
                )
                st.plotly_chart(fig_bar, use_container_width=True)

            with ch_col2:
                display_cols = [
                    c
                    for c in ["ticker", "score", "prior_weight", "target_weight", "cash_weight", "unfilled_buy"]
                    if c in chosen_df.columns
                ]
                tbl = chosen_df[display_cols].sort_values("target_weight", ascending=False).copy()
                for col in ["prior_weight", "target_weight", "cash_weight"]:
                    if col in tbl.columns:
                        tbl[col] = tbl[col].map(lambda x: f"{x:.2%}" if pd.notna(x) else "")
                if "score" in tbl.columns:
                    tbl["score"] = tbl["score"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "—")
                st.dataframe(tbl, use_container_width=True, hide_index=True)

            # Kiểm tra kỳ bị hoãn (volume = 0)
            blocked_rows = test_rebals.loc[test_rebals["ticker"].eq("BLOCKED")]
            if not blocked_rows.empty:
                st.warning(
                    f"Có **{len(blocked_rows)}** kỳ tái cân bằng trong Test bị hoãn do mã đang nắm giữ có volume = 0: "
                    + ", ".join(pd.Timestamp(d).strftime("%Y-%m-%d") for d in blocked_rows["execution_date"])
                )

            # Biểu đồ phân bổ tích lũy theo thời gian
            st.markdown("##### ⏳ Diễn biến phân bổ tỷ trọng qua các kỳ tái cân bằng (Test)")
            noncash_all = completed.loc[completed["ticker"].ne("CASH")].copy()
            if not noncash_all.empty:
                alloc_piv = (
                    noncash_all.pivot_table(
                        index="execution_date",
                        columns="ticker",
                        values="target_weight",
                        aggfunc="sum",
                        fill_value=0.0,
                    )
                    .sort_index()
                )
                cash_series = completed.groupby("execution_date")["cash_weight"].first().reindex(alloc_piv.index).fillna(0.0)
                alloc_piv["CASH"] = cash_series

                # Giữ top mã xuất hiện nhiều, gộp phần còn lại vào MÃ KHÁC để dễ nhìn
                equity_cols = [c for c in alloc_piv.columns if c != "CASH"]
                top_cols = (
                    alloc_piv[equity_cols]
                    .sum()
                    .sort_values(ascending=False)
                    .head(12)
                    .index.tolist()
                )
                other_cols = [c for c in equity_cols if c not in top_cols]
                plot_alloc = alloc_piv[top_cols].copy()
                if other_cols:
                    plot_alloc["MÃ KHÁC"] = alloc_piv[other_cols].sum(axis=1)
                plot_alloc["CASH"] = alloc_piv["CASH"]

                fig_area = go.Figure()
                palette = px.colors.qualitative.Set2 + px.colors.qualitative.Pastel
                for idx, col in enumerate(plot_alloc.columns):
                    color = "#94a3b8" if col == "CASH" else ("#cbd5e1" if col == "MÃ KHÁC" else palette[idx % len(palette)])
                    fig_area.add_trace(
                        go.Bar(
                            x=[pd.Timestamp(d).strftime("%Y-%m-%d") for d in plot_alloc.index],
                            y=plot_alloc[col] * 100,
                            name=col,
                            marker_color=color,
                        )
                    )
                fig_area.update_layout(
                    barmode="stack",
                    height=390,
                    yaxis_title="Tỷ trọng (%)",
                    xaxis_title="Ngày tái cân bằng",
                    legend=dict(orientation="h", yanchor="top", y=-0.18, xanchor="center", x=0.5),
                    margin=dict(l=20, r=20, t=25, b=80),
                )
                st.plotly_chart(fig_area, use_container_width=True)

            # So sánh số tiền đầu tư dự kiến ở kỳ gần nhất
            st.markdown("##### 🧮 Gợi ý phân bổ vốn minh họa tại kỳ tái cân bằng gần nhất")
            latest_exec = exec_dates[0]
            latest_df = completed.loc[completed["execution_date"].eq(latest_exec)].copy()
            latest_cash_w = float(latest_df["cash_weight"].iloc[0]) if "cash_weight" in latest_df.columns else 0.0
            sim_capital = st.number_input(
                "Nhập số vốn giả định để xem quy đổi tỷ trọng mục tiêu",
                min_value=10_000.0,
                value=float(initial_cash),
                step=50_000.0,
                format="%.0f",
            )
            alloc_calc = latest_df.loc[latest_df["target_weight"].gt(1e-9), ["ticker", "target_weight"]].copy()
            if "CASH" not in alloc_calc["ticker"].values and latest_cash_w > 1e-6:
                alloc_calc = pd.concat(
                    [alloc_calc, pd.DataFrame([{"ticker": "CASH", "target_weight": latest_cash_w}])],
                    ignore_index=True,
                )
            alloc_calc["Giá trị phân bổ"] = alloc_calc["target_weight"] * sim_capital
            alloc_calc["Tỷ trọng"] = alloc_calc["target_weight"].map(lambda x: f"{x:.2%}")
            alloc_calc["Giá trị phân bổ"] = alloc_calc["Giá trị phân bổ"].map(lambda x: f"{x:,.0f}")
            st.dataframe(
                alloc_calc[["ticker", "Tỷ trọng", "Giá trị phân bổ"]].rename(columns={"ticker": "Mã"}),
                use_container_width=True,
                hide_index=True,
            )

# -----------------------------------------------------------------------------
# TAB 3: GRID SEARCH (TRAINING)
# -----------------------------------------------------------------------------
with tab_grid:
    st.markdown(
        "##### 🔍 Kết quả Grid Search trên tập Training "
        f"({train_start.date()} → {train_end.date()}) — **{len(grid_results)}** cấu hình"
    )
    st.caption(
        "Mục tiêu phân bổ hàng tháng là Minimum Variance; mục tiêu vòng ngoài chọn tham số chiến lược là "
        "Sharpe Training sau phí. Cấu hình tốt nhất được khóa cứng trước khi đánh giá trên Test."
    )

    valid_grid = grid_results.loc[np.isfinite(grid_results["objective"])].copy()
    if not valid_grid.empty:
        valid_grid["is_best"] = np.arange(len(valid_grid)) == 0
        valid_grid["vol_pct"] = valid_grid["Volatility"] * 100
        valid_grid["ret_pct"] = valid_grid["Return"] * 100
        valid_grid["dot_size"] = valid_grid["is_best"].map({True: 18, False: 9})
        fig_sc = px.scatter(
            valid_grid,
            x="vol_pct",
            y="ret_pct",
            color="Sharpe",
            color_continuous_scale="Viridis",
            symbol="is_best",
            symbol_map={True: "star", False: "circle"},
            size="dot_size",
            hover_data=["rsi_period", "macd_label", "weight_rsi", "max_weight", "lookback", "MaxDrawdown"],
            labels={"vol_pct": "Biến động năm (%)", "ret_pct": "Tổng lợi suất Training (%)"},
            title="Không gian Rủi ro – Lợi suất của các cấu hình trên Training",
        )
        fig_sc.update_layout(height=420, margin=dict(l=20, r=20, t=45, b=20))
        st.plotly_chart(fig_sc, use_container_width=True)

        # Độ nhạy Sharpe theo từng nhóm tham số
        st.markdown("##### 📊 Độ nhạy Sharpe Training theo từng tham số")
        s1, s2, s3 = st.columns(3)
        for col_ui, param, label in [
            (s1, "rsi_period", "RSI Period"),
            (s2, "macd_label", "MACD (F/S/Sig)"),
            (s3, "weight_rsi", "Trọng số RSI"),
        ]:
            tmp_df = valid_grid.copy()
            tmp_df["param_str"] = tmp_df[param].astype(str)
            fig_b = px.box(
                tmp_df,
                x="param_str",
                y="Sharpe",
                points="all",
                labels={"param_str": label, "Sharpe": "Sharpe Training"},
                title=f"Theo {label}",
            )
            fig_b.update_layout(height=280, margin=dict(l=15, r=15, t=40, b=20))
            col_ui.plotly_chart(fig_b, use_container_width=True)

        s4, s5 = st.columns(2)
        for col_ui, param, label in [
            (s4, "max_weight", "Trần tỷ trọng (max_weight)"),
            (s5, "lookback", "Lookback (phiên)"),
        ]:
            tmp_df = valid_grid.copy()
            tmp_df["param_str"] = tmp_df[param].astype(str)
            fig_b = px.box(
                tmp_df,
                x="param_str",
                y="Sharpe",
                points="all",
                labels={"param_str": label, "Sharpe": "Sharpe Training"},
                title=f"Theo {label}",
            )
            fig_b.update_layout(height=280, margin=dict(l=15, r=15, t=40, b=20))
            col_ui.plotly_chart(fig_b, use_container_width=True)

    st.markdown("##### 📋 Bảng chi tiết tất cả cấu hình (sắp xếp theo Sharpe Training)")
    g_cols = [
        "rsi_period", "macd_label", "weight_rsi", "max_weight", "lookback",
        "Return", "CAGR", "Volatility", "Sharpe", "MaxDrawdown",
        "TotalTurnover", "AvgHoldings", "BlockedRebalances",
    ]
    g_view = grid_results[g_cols].copy()
    for pc in ["Return", "CAGR", "Volatility", "MaxDrawdown", "weight_rsi", "max_weight"]:
        g_view[pc] = g_view[pc].map(lambda x: f"{x * 100:.2f}%" if pd.notna(x) else "N/A")
    g_view["Sharpe"] = g_view["Sharpe"].map(lambda x: f"{x:.4f}" if pd.notna(x) else "N/A")
    g_view["TotalTurnover"] = g_view["TotalTurnover"].map(lambda x: f"{x:.2f}×")
    g_view["AvgHoldings"] = g_view["AvgHoldings"].map(lambda x: f"{x:.2f}")
    st.dataframe(g_view, use_container_width=True)

# -----------------------------------------------------------------------------
# TAB 4: PHÂN TÍCH MÃ & TÍN HIỆU
# -----------------------------------------------------------------------------
with tab_ticker:
    st.markdown("##### 📈 Biểu đồ kỹ thuật theo bộ tham số tối ưu")
    tickers_list = sorted(closes.columns.tolist())
    tc1, tc2 = st.columns([1.4, 2.6])
    with tc1:
        sel_ticker = st.selectbox("Chọn mã cổ phiếu", options=tickers_list, index=0)
    with tc2:
        lookback_view = st.slider(
            "Số phiên gần nhất hiển thị",
            min_value=60,
            max_value=min(1000, len(closes)),
            value=min(252, len(closes)),
            step=20,
        )

    sub_idx = closes.index[-lookback_view:]
    s_close = closes.loc[sub_idx, sel_ticker]
    s_rsi = best_ind["rsi"].loc[sub_idx, sel_ticker]
    s_macd = best_ind["macd"].loc[sub_idx, sel_ticker]
    s_sig = best_ind["signal"].loc[sub_idx, sel_ticker]
    s_hist = best_ind["hist"].loc[sub_idx, sel_ticker]

    fig_ind = make_subplots(
        rows=3,
        cols=1,
        shared_xaxes=True,
        vertical_spacing=0.06,
        row_heights=[0.46, 0.27, 0.27],
        subplot_titles=(
            f"{sel_ticker} — Giá Close",
            f"RSI ({best_cfg.rsi_period}) | Vùng lọc [{best_cfg.rsi_min:.0f}, {best_cfg.rsi_max:.0f}]",
            f"MACD ({best_cfg.macd_fast}/{best_cfg.macd_slow}/{best_cfg.macd_signal}) & Histogram",
        ),
    )
    fig_ind.add_trace(
        go.Scatter(x=sub_idx, y=s_close, name="Close", line=dict(color="#0f172a", width=2)),
        row=1, col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=sub_idx, y=s_rsi, name="RSI", line=dict(color="#2563eb", width=1.8)),
        row=2, col=1,
    )
    fig_ind.add_hrect(
        y0=best_cfg.rsi_min, y1=best_cfg.rsi_max,
        fillcolor="rgba(22, 163, 74, 0.12)", line_width=0, row=2, col=1,
    )
    fig_ind.add_hline(y=best_cfg.rsi_min, line_dash="dot", line_color="#16a34a", row=2, col=1)
    fig_ind.add_hline(y=best_cfg.rsi_max, line_dash="dot", line_color="#dc2626", row=2, col=1)

    hist_colors = ["#16a34a" if (pd.notna(v) and v > 0) else "#dc2626" for v in s_hist]
    fig_ind.add_trace(
        go.Bar(x=sub_idx, y=s_hist, name="Histogram", marker_color=hist_colors, opacity=0.7),
        row=3, col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=sub_idx, y=s_macd, name="MACD", line=dict(color="#2563eb", width=1.5)),
        row=3, col=1,
    )
    fig_ind.add_trace(
        go.Scatter(x=sub_idx, y=s_sig, name="Signal", line=dict(color="#f59e0b", width=1.5)),
        row=3, col=1,
    )
    fig_ind.update_layout(
        height=640,
        hovermode="x unified",
        legend=dict(orientation="h", yanchor="bottom", y=1.03, xanchor="right", x=1),
        margin=dict(l=20, r=20, t=55, b=20),
    )
    st.plotly_chart(fig_ind, use_container_width=True)

    # Bảng sàng lọc mới nhất
    last_day = closes.index[-1]
    st.markdown(f"##### 🔎 Kết quả sàng lọc RSI + MACD tại phiên cuối cùng dữ liệu (`{last_day.date()}`)")
    all_candidates = select_stocks(
        last_day, best_cfg, best_ind, closes, returns, membership, limit_top_n=False
    )
    if all_candidates.empty:
        st.info("Không có mã nào đạt đủ bộ lọc RSI và MACD tại phiên cuối cùng.")
    else:
        st.caption(
            f"Có **{len(all_candidates)}** mã đạt bộ lọc (RSI {best_cfg.rsi_min:.0f}–{best_cfg.rsi_max:.0f}, "
            f"MACD Histogram > 0, đủ {best_cfg.lookback} phiên lịch sử). "
            f"Hiển thị Top {min(15, len(all_candidates))} mã điểm cao nhất."
        )
        cand_view = all_candidates.head(15).copy()
        cand_view["Top"] = ["⭐ Top " + str(best_cfg.top_n) if i < best_cfg.top_n else "" for i in range(len(cand_view))]
        cand_view = cand_view[["Top", "ticker", "close", "rsi", "hist", "hist_norm", "rank_rsi", "rank_macd", "score"]].copy()
        cand_view["close"] = cand_view["close"].map(lambda x: f"{x:,.2f}")
        cand_view["rsi"] = cand_view["rsi"].map(lambda x: f"{x:.2f}")
        cand_view["hist"] = cand_view["hist"].map(lambda x: f"{x:.4f}")
        cand_view["hist_norm"] = cand_view["hist_norm"].map(lambda x: f"{x:.4%}")
        cand_view["rank_rsi"] = cand_view["rank_rsi"].map(lambda x: f"{x:.2%}")
        cand_view["rank_macd"] = cand_view["rank_macd"].map(lambda x: f"{x:.2%}")
        cand_view["score"] = cand_view["score"].map(lambda x: f"{x:.4f}")
        st.dataframe(cand_view, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 5: NHẬT KÝ & GIAO DỊCH
# -----------------------------------------------------------------------------
with tab_logs:
    st.markdown("##### 📥 Xuất báo cáo đầy đủ (giống file kết quả notebook)")
    dl1, dl2, dl3 = st.columns(3)
    with dl1:
        st.download_button(
            label="📊 Tải báo cáo Excel (12 sheet)",
            data=res["excel_bytes"],
            file_name="RSI_MACD_Portfolio_Results.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary",
            use_container_width=True,
        )
    with dl2:
        st.download_button(
            label="📄 Tải Test Equity (CSV)",
            data=test_curve.to_csv().encode("utf-8-sig"),
            file_name="Test_MinVariance_Equity.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with dl3:
        st.download_button(
            label="📄 Tải Test Trades (CSV)",
            data=test_trades.to_csv(index=False).encode("utf-8-sig"),
            file_name="Test_MinVariance_Trades.csv",
            mime="text/csv",
            use_container_width=True,
        )

    st.divider()
    log_choice = st.radio(
        "Chọn tập nhật ký hiển thị",
        options=["Test Min Variance", "Test Equal Weight", "Training Min Variance"],
        horizontal=True,
    )
    if log_choice == "Test Min Variance":
        r_df, t_df = test_rebals, test_trades
    elif log_choice == "Test Equal Weight":
        r_df, t_df = equal_rebals, equal_trades
    else:
        r_df, t_df = train_rebals, train_trades

    st.markdown(f"**Nhật ký tái cân bằng ({len(r_df):,} dòng)**")
    st.dataframe(r_df, use_container_width=True, hide_index=True)

    st.markdown(f"**Nhật ký giao dịch ({len(t_df):,} dòng)**")
    st.dataframe(t_df, use_container_width=True, hide_index=True)

# -----------------------------------------------------------------------------
# TAB 6: KIỂM ĐỊNH & DỮ LIỆU
# -----------------------------------------------------------------------------
with tab_audit:
    st.markdown("##### ✅ Kết quả kiểm định tự động (Mục 15 của notebook)")
    for title, ok, detail in res["sanity_checks"]:
        cls = "check-pass" if ok else "check-fail"
        icon = "✅" if ok else "❌"
        st.markdown(
            f'<div class="{cls}"><strong>{icon} {title}</strong><br><small>{detail}</small></div>',
            unsafe_allow_html=True,
        )

    st.markdown("##### 📦 Thống kê bộ dữ liệu đầu vào")
    d1, d2, d3, d4 = st.columns(4)
    d1.metric("Tổng bản ghi", f"{res['n_rows_raw']:,}")
    d2.metric("Số phiên × Số mã", f"{len(closes):,} × {closes.shape[1]}")
    d3.metric("Ô Close trống (NaN)", f"{res['missing_close_cells']:,}")
    d4.metric(
        "Dòng Volume = 0",
        f"{res['vol_zero_total']:,}" if res["vol_zero_total"] is not None else "Không có cột",
    )

    if not res["vol_zero_by_ticker"].empty:
        with st.expander("Xem các mã có phiên volume = 0"):
            vz = res["vol_zero_by_ticker"].rename("Số phiên volume = 0").reset_index()
            vz.columns = ["Mã", "Số phiên volume = 0"]
            st.dataframe(vz, use_container_width=True, hide_index=True)

    st.markdown("##### 📘 Quy ước, giả định & giới hạn nghiên cứu")
    st.markdown(
        """
        - **RSI theo động lượng** (không phải mua quá bán): làm mượt Wilder bằng `ewm(alpha=1/n, adjust=False)`.
        - **MACD Histogram chuẩn hóa**: `Histogram / Close` để so sánh công bằng giữa các cổ phiếu có thị giá khác nhau.
        - **Chấm điểm tương đối**: `Score = w_RSI × Rank_RSI + (1 − w_RSI) × Rank_MACD` (percentile rank trên tập đủ điều kiện tại ngày tín hiệu `T`).
        - **Minimum Variance (Ledoit–Wolf shrinkage)**: tối thiểu hóa `wᵀΣw` với ràng buộc `0 ≤ w_i ≤ max_weight`, `Σw_i = min(1, n × max_weight)`. Không dự báo lợi suất kỳ vọng.
        - **Lịch khớp lệnh & bảo vệ thanh khoản**: tín hiệu tính tại `Close` ngày cuối tháng (`T`), khớp tại `Open` phiên giao dịch kế tiếp (`T+1`). Nếu mã đang giữ có `volume = 0` tại `T+1`, hoãn toàn bộ lần tái cân bằng; nếu mã mới mua có `volume = 0` hoặc thiếu giá `Open`, giữ phần vốn đó bằng tiền mặt.
        - **Phí giao dịch chính xác**: giải phương trình `E_net = E_before − cost_rate × Σ|E_net·w − old_value|` bằng `brentq` để đảm bảo tiền mặt không âm.
        - **Giới hạn**: mô phỏng số lượng phân số, chưa mô phỏng đầy đủ lô 100 cp, bước giá, trần/sàn, thuế riêng, chu kỳ thanh toán T+2.5. Nếu không cung cấp lịch sử thành viên Universe, kết quả có thể bị *survivorship bias*. **Ứng dụng phục vụ nghiên cứu học thuật, không phải khuyến nghị đầu tư.**
        """
    )

# Footer
st.markdown("---")
st.caption(
    "RSI + MACD → Top 5 → Minimum Variance Portfolio Optimizer | "
    "Xây dựng trên nền tảng Streamlit & Plotly | Phục vụ mục đích nghiên cứu, không phải khuyến nghị đầu tư."
)
