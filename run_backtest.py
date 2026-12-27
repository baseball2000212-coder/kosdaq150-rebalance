"""편입 매매를 계산해 연도별 표(yearly.csv)와 요약(summary.json)을 쓴다.

--stocks 2026-12 처럼 회차를 주면 그 회차의 종목별 수익률도 stocks_2026-12.csv 로 쓴다. 가격은 쓰지 않는다.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

import rebalance as rb

BUDGET = 10_000_000         # 회차마다 넣는 금액(원). 누적 손익 그림에만 쓴다

# 매수·매도 시점을 옮겨 보는 표: (이름, 매수, 매도)
TIMINGS = [
    ("기본: 발표 다음 날 시가 매수, 만기일 종가 매도", (0, "open"), (0, "close")),
    ("매수를 발표 다음 날 종가로", (0, "close"), (0, "close")),
    ("매수를 발표 이틀 뒤 시가로", (1, "open"), (0, "close")),
    ("매도를 만기일 하루 전 종가로", (0, "open"), (-1, "close")),
    ("매도를 만기일 다음 날 시가로", (0, "open"), (1, "open")),
    ("매도를 만기일 5거래일 뒤 종가로", (0, "open"), (5, "close")),
]


def yearly_table(reviews: pd.DataFrame) -> pd.DataFrame:
    """회차 표 → 연도별 표. 6월·12월 회차의 수익률과 같은 기간 지수 수익률."""
    rows = []
    for year, group in reviews.groupby(reviews.index.str[:4]):
        by_month = group.set_index(group.index.str[5:])
        june = by_month.loc["06"] if "06" in by_month.index else {}
        december = by_month.loc["12"] if "12" in by_month.index else {}
        rows.append({
            "year": year,
            "reviews": len(group),
            "stocks": int(group["stocks"].sum()),
            "winning_stocks": int(group["winners"].sum()),
            "june_pct": june.get("return_pct"),
            "june_index_pct": june.get("index_pct"),
            "december_pct": december.get("return_pct"),
            "december_index_pct": december.get("index_pct"),
        })
    return pd.DataFrame(rows).round(2)


def stock_table(trades: pd.DataFrame, changes: pd.DataFrame, review: str) -> pd.DataFrame:
    """한 회차의 종목별 수익률(비용 제외), 높은 순서. 편입 목록에 name 열이 있어야 한다."""
    names = changes[changes["review"] == review].set_index("code")["name"]
    table = trades.loc[trades["review"] == review, ["code", "return_pct"]].copy()
    table.insert(1, "name", table["code"].map(names))
    return table.sort_values("return_pct", ascending=False).round(2)


def cost_table(changes, opens, closes, calendar, benchmark, past, min_history) -> list[dict]:
    """비용 가정을 바꿨을 때 과거 회차 평균."""
    cases = [
        ("왕복 0.23% 고정", "flat", 0.0),
        ("왕복 0.23% + 체결 손실 한쪽 0.1%", "flat", 0.1),
        ("왕복 0.23% + 체결 손실 한쪽 0.3%", "flat", 0.3),
        ("그해 거래세 + 수수료", "by_year", 0.0),
        ("그해 거래세 + 수수료 + 체결 손실 한쪽 0.1%", "by_year", 0.1),
    ]
    rows = []
    for name, mode, slippage in cases:
        trades, _ = rb.build_trades(changes, opens, closes, calendar, mode, slippage, min_history)
        table = rb.review_table(trades, opens, closes, benchmark)
        result = rb.stats(table.loc[past, "return_pct"])
        rows.append({"cost": name, "mean_pct": result["mean_pct"], "t": result["t"]})
    return rows


def timing_table(trades, opens, closes, calendar, past) -> list[dict]:
    """매수·매도 시점을 옮겼을 때 과거 회차 평균."""
    chosen = trades[trades["review"].isin(past)]
    rows = []
    for name, buy, sell in TIMINGS:
        result = rb.stats(rb.shifted_returns(chosen, opens, closes, calendar, buy, sell))
        rows.append({"timing": name, "mean_pct": result["mean_pct"], "t": result["t"],
                     "wins": result["wins"], "worst_pct": result["worst_pct"]})
    return rows


def weakest_run(returns: pd.Series, length: int = 5) -> dict:
    """이어진 length 회차 가운데 평균이 가장 낮았던 구간."""
    rolling = returns.rolling(length).mean().dropna()
    last = returns.index.get_loc(rolling.idxmin())
    return {"from": returns.index[last - length + 1], "to": returns.index[last],
            "mean_pct": round(float(rolling.min()), 2)}


def paused_reviews(returns: pd.Series, length: int = 4) -> list[str]:
    """쉬는 기준(직전 length 회 평균이 0% 이하)에 걸리는 회차. 그 회차 자신의 결과는 쓰지 않는다."""
    before = returns.rolling(length).mean().shift(1)
    return list(returns.index[before <= 0])


def without_best_stock(trades: pd.DataFrame) -> pd.Series:
    """회차마다 가장 많이 오른 종목 하나를 제외한 평균."""
    groups = trades.groupby("review")["return_pct"]
    return (groups.sum() - groups.max()) / (groups.size() - 1)


def summarize(reviews: pd.DataFrame, trades: pd.DataFrame, past: pd.Index) -> dict:
    """전체·과거·규칙 고정 뒤·약했던 구간·상위 회차 제외 통계."""
    returns = reviews["return_pct"]
    old = returns.loc[past]
    new = returns.drop(past)
    half = len(old) // 2
    out = {
        "past": rb.stats(old),
        "past_first_half": rb.stats(old.iloc[:half]),
        "past_second_half": rb.stats(old.iloc[half:]),
        "past_without_best3": rb.stats(old.drop(old.nlargest(3).index)),
        "past_without_best_stock": rb.stats(without_best_stock(trades).loc[past]),
        "past_weakest_5_in_a_row": weakest_run(old),
        "past_index": rb.stats(reviews.loc[past, "index_pct"]),
        "past_minus_index": rb.stats(old - reviews.loc[past, "index_pct"]),
        "all": rb.stats(returns),
    }
    paused = paused_reviews(old)
    out["past_pause_rule"] = {
        "paused": {review: round(float(old[review]), 2) for review in paused},
        "traded": rb.stats(old.drop(paused)),
    }
    if len(new):
        out["after_rule"] = [
            {"review": review, "return_pct": round(float(value), 2),
             "index_pct": round(float(reviews.at[review, "index_pct"]), 2)}
            for review, value in new.items()
        ]
    return out


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changes", required=True, help="편입 목록 CSV")
    parser.add_argument("--prices", required=True, help="일봉 CSV (편입 종목 + 지수)")
    parser.add_argument("--index", default="KOSDAQ150", help="편입 목록의 index 값")
    parser.add_argument("--benchmark", default="229200", help="일봉 CSV 안의 지수·지수 ETF 코드")
    parser.add_argument("--rule-date", default="2026-11-15", help="규칙을 고정한 날")
    parser.add_argument("--min-history", type=int, default=rb.MIN_HISTORY,
                        help="발표일 며칠 전 종가가 있어야 하는가(0이면 검사 안 함)")
    parser.add_argument("--stocks", help="종목별 수익률을 쓸 회차 (예: 2026-12)")
    parser.add_argument("--out", default="results", help="결과 폴더")
    args = parser.parse_args()

    changes = rb.load_changes(args.changes, args.index)
    opens, closes = rb.load_prices(args.prices)
    calendar = closes[args.benchmark].dropna().index
    trades, dropped = rb.build_trades(changes, opens, closes, calendar,
                                      min_history=args.min_history)
    reviews = rb.review_table(trades, opens, closes, args.benchmark)

    announce = trades.groupby("review")["announce"].first()
    past = reviews.index[announce <= pd.Timestamp(args.rule_date)]
    days = trades.groupby("review")[["buy_day", "sell_day"]].first()

    summary = {
        "index": args.index,
        "rule": "발표 다음 거래일 시가 매수, 적용 전 마지막 거래일 종가 매도, "
                "편입 종목 같은 금액, 헤지 없음",
        "cost_round_trip_pct": rb.ROUND_TRIP_COST,
        "rule_fixed_on": args.rule_date,
        "listed_stocks": len(changes),
        "used_stocks": len(trades),
        "dropped_stocks": dropped,
        "budget_krw_per_review": BUDGET,
        "stats": summarize(reviews, trades, past),
        "cost_sensitivity_past": cost_table(changes, opens, closes, calendar, args.benchmark,
                                            past, args.min_history),
        "timing_past": timing_table(trades, opens, closes, calendar, past),
        "reviews": [
            {"review": review,
             "buy_day": f"{days.at[review, 'buy_day']:%Y-%m-%d}",
             "sell_day": f"{days.at[review, 'sell_day']:%Y-%m-%d}",
             "stocks": int(row["stocks"]), "winning_stocks": int(row["winners"]),
             "return_pct": round(float(row["return_pct"]), 2),
             "index_pct": round(float(row["index_pct"]), 2),
             "after_rule": review not in past}
            for review, row in reviews.iterrows()
        ],
    }

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    yearly = yearly_table(reviews)
    yearly.to_csv(out / "yearly.csv", index=False, encoding="utf-8-sig")
    if args.stocks:
        stock_table(trades, changes, args.stocks).to_csv(
            out / f"stocks_{args.stocks}.csv", index=False, encoding="utf-8-sig")
    text = json.dumps(summary, ensure_ascii=False, indent=1)
    (out / "summary.json").write_text(text + "\n", encoding="utf-8")

    print(yearly.to_string(index=False))
    for name in ("past", "all"):
        s = summary["stats"][name]
        print(f"{name}: {s['reviews']}회 평균 {s['mean_pct']:+.2f}%, t {s['t']}, "
              f"이익 {s['wins']}회, 최악 {s['worst_pct']:+.2f}% ({s['worst_review']})")


if __name__ == "__main__":
    main()
