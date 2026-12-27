"""지수 정기변경 편입 매매 계산.

규칙: 발표 다음 거래일 시가(시초 동시호가)에 편입 종목을 전부 같은 금액으로 사고,
변경이 적용되기 전 마지막 거래일의 종가(종가 동시호가)에 전부 판다. 헤지 없음.

이 파일에는 계산 함수만 있다. 파일 경로는 모두 인자로 받는다.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

ROUND_TRIP_COST = 0.23      # 왕복 비용 %: 매수·매도 수수료 0.015% x 2 + 매도 거래세 0.20%
COMMISSION = 0.015          # 수수료 %, 한쪽
MIN_HISTORY = 40            # 발표일보다 이만큼(거래일) 앞선 날의 종가가 있어야 표본에 넣는다

# 매도할 때 내는 세금 % (증권거래세 + 농어촌특별세). 비용을 해마다 다르게 볼 때만 쓴다.
SELL_TAX = {
    2015: 0.30, 2016: 0.30, 2017: 0.30, 2018: 0.30,
    2019: 0.25, 2020: 0.25, 2021: 0.23, 2022: 0.23,
    2023: 0.20, 2024: 0.18, 2025: 0.15, 2026: 0.20,
}


@dataclass(frozen=True)
class Window:
    """한 회차의 날짜. announce = 발표일, buy = 매수일, sell = 매도일."""

    announce: pd.Timestamp
    buy: pd.Timestamp
    sell: pd.Timestamp


# ---------------------------------------------------------------- 입력

def load_changes(path: str | Path, index_name: str) -> pd.DataFrame:
    """편입 목록 CSV를 읽어 한 지수의 편입 종목만 돌려준다."""
    table = pd.read_csv(path, dtype=str)
    need = {"index", "review", "announce_date", "effective_date", "action", "code"}
    missing = need - set(table.columns)
    if missing:
        raise ValueError(f"편입 목록에 없는 열: {sorted(missing)}")
    keep = (table["index"] == index_name) & (table["action"] == "in")
    table = table[keep].copy()
    for column in ("announce_date", "effective_date"):
        table[column] = pd.to_datetime(table[column])
    return table.reset_index(drop=True)


def load_prices(path: str | Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """일봉 CSV(date, code, open, close) → 날짜 x 종목 시가표, 종가표."""
    table = pd.read_csv(path, dtype={"code": str}, parse_dates=["date"],
                        usecols=["date", "code", "open", "close"])
    table = table[table["close"] > 0]
    opens = table.pivot(index="date", columns="code", values="open")
    closes = table.pivot(index="date", columns="code", values="close")
    return opens.where(opens > 0), closes


# ---------------------------------------------------------------- 날짜

def find_window(calendar: pd.DatetimeIndex, announce_date, effective_date) -> Window | None:
    """발표일·적용일 → 매수일·매도일.

    발표는 장 마감 뒤에 나온다고 보고, 발표일보다 뒤인 첫 거래일에 산다.
    매도일은 적용일보다 앞선 마지막 거래일이다(선물 만기일).
    """
    after = calendar.searchsorted(pd.Timestamp(announce_date), side="right")
    sell = calendar.searchsorted(pd.Timestamp(effective_date), side="left") - 1
    if after == 0 or after >= len(calendar) or sell <= after:
        return None
    return Window(calendar[after - 1], calendar[after], calendar[sell])


def has_history(closes: pd.DataFrame, calendar: pd.DatetimeIndex, code: str,
                announce: pd.Timestamp, days: int) -> bool:
    """발표일보다 days 거래일 앞선 날에 종가가 있는가(상장 직후 종목 거르기)."""
    if days <= 0:
        return True
    position = calendar.get_loc(announce) - days
    if position < 0 or calendar[position] not in closes.index:
        return False
    return pd.notna(closes.at[calendar[position], code])


# ---------------------------------------------------------------- 매매

def cost_percent(year: int, mode: str = "flat", slippage: float = 0.0) -> float:
    """왕복 비용 %. flat = 0.23% 고정, by_year = 그해 거래세. slippage 는 한쪽당 %."""
    if mode == "flat":
        base = ROUND_TRIP_COST
    elif mode == "by_year":
        base = SELL_TAX[year] + 2 * COMMISSION
    else:
        raise ValueError(f"모르는 비용 방식: {mode}")
    return base + 2 * slippage


def net_return(buy_price: float, sell_price: float, cost: float) -> float:
    """비용을 제외한 수익률 %."""
    return (sell_price / buy_price - 1) * 100 - cost


def build_trades(changes: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame,
                 calendar: pd.DatetimeIndex, cost_mode: str = "flat", slippage: float = 0.0,
                 min_history: int = MIN_HISTORY) -> tuple[pd.DataFrame, dict[str, int]]:
    """편입 종목마다 매매 한 건을 만든다. 제외한 종목은 이유별로 세어 돌려준다."""
    trades = []
    reasons = ("코드 없음", "날짜 없음", "가격 없음", "과거 종가 없음", "시가·종가 없음")
    dropped = dict.fromkeys(reasons, 0)
    for row in changes.itertuples():
        if not isinstance(row.code, str):
            dropped["코드 없음"] += 1
            continue
        window = find_window(calendar, row.announce_date, row.effective_date)
        if window is None:
            dropped["날짜 없음"] += 1
            continue
        if row.code not in closes.columns:
            dropped["가격 없음"] += 1
            continue
        if not has_history(closes, calendar, row.code, window.announce, min_history):
            dropped["과거 종가 없음"] += 1
            continue
        buy_price = opens.at[window.buy, row.code]
        sell_price = closes.at[window.sell, row.code]
        if pd.isna(buy_price) or pd.isna(sell_price):
            dropped["시가·종가 없음"] += 1
            continue
        cost = cost_percent(window.sell.year, cost_mode, slippage)
        trades.append({
            "review": row.review, "code": row.code,
            "announce": window.announce, "buy_day": window.buy, "sell_day": window.sell,
            "buy_price": float(buy_price), "sell_price": float(sell_price),
            "return_pct": net_return(buy_price, sell_price, cost),
        })
    return pd.DataFrame(trades), dropped


# ---------------------------------------------------------------- 집계

def review_table(trades: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame,
                 benchmark: str) -> pd.DataFrame:
    """회차마다 같은 금액 바구니 수익률과, 같은 구간(시가→종가) 지수 수익률."""
    rows = []
    for review, group in trades.groupby("review"):
        buy_day, sell_day = group["buy_day"].iloc[0], group["sell_day"].iloc[0]
        index_return = (closes.at[sell_day, benchmark] / opens.at[buy_day, benchmark] - 1) * 100
        rows.append({
            "review": review,
            "stocks": len(group),
            "winners": int((group["return_pct"] > 0).sum()),
            "return_pct": group["return_pct"].mean(),
            "index_pct": index_return,
        })
    return pd.DataFrame(rows).set_index("review")


def stats(returns: pd.Series) -> dict:
    """회차 수익률의 평균, t값(평균 ÷ 표준오차), 이익 회차 수, 최악·최고."""
    count = len(returns)
    t_value = None
    if count > 1:
        t_value = round(float(returns.mean() / (returns.std(ddof=1) / math.sqrt(count))), 2)
    return {
        "reviews": count,
        "mean_pct": round(float(returns.mean()), 2),
        "median_pct": round(float(returns.median()), 2),
        "t": t_value,
        "wins": int((returns > 0).sum()),
        "worst_pct": round(float(returns.min()), 2),
        "worst_review": returns.idxmin(),
        "best_pct": round(float(returns.max()), 2),
        "best_review": returns.idxmax(),
    }


def shifted_returns(trades: pd.DataFrame, opens: pd.DataFrame, closes: pd.DataFrame,
                    calendar: pd.DatetimeIndex, buy: tuple[int, str], sell: tuple[int, str],
                    cost: float = ROUND_TRIP_COST) -> pd.Series:
    """매수·매도 시점을 옮겼을 때의 회차별 평균 수익률.

    buy, sell 은 (기준일에서 옮길 거래일 수, "open" 또는 "close").
    """
    tables = {"open": opens, "close": closes}
    returns = []
    for row in trades.itertuples():
        buy_at = calendar.get_loc(row.buy_day) + buy[0]
        sell_at = calendar.get_loc(row.sell_day) + sell[0]
        if sell_at >= len(calendar):
            returns.append(float("nan"))
            continue
        buy_price = tables[buy[1]].at[calendar[buy_at], row.code]
        sell_price = tables[sell[1]].at[calendar[sell_at], row.code]
        returns.append(net_return(buy_price, sell_price, cost))
    return pd.Series(returns, index=trades["review"]).groupby(level=0).mean()
