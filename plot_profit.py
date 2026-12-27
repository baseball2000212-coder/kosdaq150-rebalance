"""summary.json 을 읽어 누적 손익 그림(PNG) 한 장을 그린다."""
from __future__ import annotations

import argparse
import json
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

DPI = 160
LINE = 2 * 72 / DPI         # 2픽셀을 포인트로 바꾼 값
PAST_COLOR = "#257de0"
NEW_COLOR = "#f47230"
INDEX_NAMES = {"KOSDAQ150": "코스닥150", "KOSPI200": "코스피200"}
INK, SUB_INK, GRID = "#191919", "#666666", "#e7e7e7"


def cumulative(reviews: list[dict], budget: float) -> tuple[list[date], list[float]]:
    """회차마다 같은 금액을 넣었을 때 누적 손익(만 원). 첫 매수일의 0에서 시작한다."""
    days = [date.fromisoformat(reviews[0]["buy_day"])]
    profit = [0.0]
    for review in reviews:
        days.append(date.fromisoformat(review["sell_day"]))
        profit.append(profit[-1] + review["return_pct"] / 100 * budget / 10_000)
    return days, profit


def draw(summary: dict, out: Path) -> None:
    """선 하나, y축 하나. 규칙을 고정한 뒤의 회차는 색을 달리해 구분한다."""
    plt.rcParams["font.family"] = "Malgun Gothic"
    plt.rcParams["axes.unicode_minus"] = False
    reviews, budget = summary["reviews"], summary["budget_krw_per_review"]
    days, profit = cumulative(reviews, budget)
    past = sum(not review["after_rule"] for review in reviews)

    fig, ax = plt.subplots(figsize=(10, 5.2), dpi=DPI)
    label = {"textcoords": "offset points", "fontsize": 9.5, "color": INK,
             "bbox": {"facecolor": "white", "edgecolor": "none", "pad": 2}}
    ax.plot(days[:past + 1], profit[:past + 1], color=PAST_COLOR, linewidth=LINE)
    ax.plot(days[1:past + 1], profit[1:past + 1], color=PAST_COLOR, linestyle="none",
            marker="o", markersize=3)
    ax.annotate(f"과거 {past}회\n누적 {profit[past]:+,.0f}만 원", (days[past], profit[past]),
                xytext=(6, -14), ha="center", va="top", **label)
    if past < len(reviews):
        ax.plot(days[past:], profit[past:], color=NEW_COLOR, linewidth=LINE)
        ax.plot(days[past + 1:], profit[past + 1:], color=NEW_COLOR, linestyle="none",
                marker="o", markersize=5)
        ax.annotate(f"{reviews[-1]['review']} (규칙 확정 후)\n"
                    f"{profit[-1] - profit[past]:+,.0f}만 원, 누적 {profit[-1]:+,.0f}만 원",
                    (days[-1], profit[-1]), xytext=(-12, 0), ha="right", va="center", **label)

    ax.axhline(0, color=SUB_INK, linewidth=0.8)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.tick_params(colors=SUB_INK, length=0, labelsize=9)
    ax.yaxis.set_major_formatter(lambda value, _: f"{value:,.0f}")
    ax.set_ylabel("누적 손익 (만 원)", color=SUB_INK, fontsize=9.5)
    ax.set_xlim(date(days[0].year, 7, 1), date(days[-1].year + 1, 3, 31))

    cost = summary["cost_round_trip_pct"]
    name = INDEX_NAMES.get(summary["index"], summary["index"])
    fig.text(0.02, 0.955, f"{name} 정기변경 편입 종목 매매 누적 손익 (왕복 비용 {cost}% 제외)", fontsize=12.5, color=INK, weight="bold")
    fig.text(0.02, 0.912, f"{reviews[0]['review']} ~ {reviews[-1]['review']} 정기변경 {len(reviews)}회. "
             f"회차당 {budget / 10_000:,.0f}만 원 동일비중, 발표 다음 날 시가 매수, 만기일 종가 매도, 헤지 없음. 일봉 기준 백테스트",
             fontsize=9.5, color=SUB_INK)
    fig.subplots_adjust(left=0.075, right=0.985, top=0.87, bottom=0.07)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=DPI, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", default="results/summary.json")
    parser.add_argument("--out", default="figures/cumulative_profit.png")
    args = parser.parse_args()
    draw(json.loads(Path(args.summary).read_text(encoding="utf-8")), Path(args.out))


if __name__ == "__main__":
    main()
