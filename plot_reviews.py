"""회차별 수익률, 한 회차의 일별 수익률, 한 회차의 종목별 수익률 그림을 그린다.

  python plot_reviews.py reviews --out figures/review_returns.png
  python plot_reviews.py path --path results/path_2026-12.csv --out figures/path_2026-12.png
  python plot_reviews.py stocks --path results/stocks_2026-12.csv --out figures/stocks_2026-12.png
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#9c9c9c"
INK, SUB, GRID = "#191919", "#666666", "#e7e7e7"


def style(ax) -> None:
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axhline(0, color=SUB, linewidth=0.8)
    ax.tick_params(colors=SUB, length=0, labelsize=9)
    ax.yaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")


def save(fig, out: Path) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=140, facecolor="white")
    plt.close(fig)


def draw_reviews(summary: dict, out: Path) -> None:
    reviews = summary["reviews"]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    bars = ax.bar([r["review"][2:].replace("-", ".") for r in reviews], [r["return_pct"] for r in reviews],
                  width=0.66, color=[ORANGE if r["after_rule"] else BLUE for r in reviews])
    for bar, review in zip(bars, reviews):
        value = review["return_pct"]
        ax.annotate(f"{value:+.1f}", (bar.get_x() + bar.get_width() / 2, value),
                    xytext=(0, 3 if value >= 0 else -3), textcoords="offset points", ha="center",
                    va="bottom" if value >= 0 else "top", fontsize=8.5, color=INK)
    style(ax)
    ax.tick_params(axis="x", labelsize=8)
    ax.margins(x=0.01, y=0.1)
    ax.set_ylabel("수익률 (%)", color=SUB)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=BLUE, label="과거 회차"),
                       plt.Rectangle((0, 0), 1, 1, color=ORANGE, label="규칙 확정 후")],
              loc="upper left", facecolor="white", edgecolor="none", framealpha=1, fontsize=9.5, labelcolor=INK)
    fig.suptitle(f"회차별 수익률 (왕복 비용 {summary['cost_round_trip_pct']}% 제외)",
                 x=0.012, ha="left", fontsize=13.5, color=INK)
    fig.tight_layout()
    save(fig, out)


def draw_path(path: Path, out: Path) -> None:
    table = pd.read_csv(path)
    days = ["매수"] + [f"{int(d[5:7])}/{int(d[8:])}" for d in table["date"]]
    fig, ax = plt.subplots(figsize=(10.5, 4.4))
    for column, color, name in (("basket_pct", ORANGE, "편입 종목 평균"),
                                ("index_etf_pct", GRAY, "KODEX 코스닥150")):
        values = [0.0] + table[column].tolist()
        ax.plot(range(len(values)), values, color=color, linewidth=1.8, marker="o", markersize=4)
        ax.annotate(f"{name}\n{values[-1]:+.1f}%", (len(values) - 1, values[-1]), xytext=(10, 0),
                    textcoords="offset points", va="center", fontsize=10, color=INK)
    style(ax)
    ax.set_xticks(range(len(days)), days)
    ax.set_xlim(-0.4, len(days) + 1.6)
    ax.set_ylabel("매수가 대비 (%)", color=SUB)
    fig.suptitle(f"{path.stem[-7:]} 회차 일별 수익률 (발표 다음 날 시가 매수, 종가 기준, 비용 반영 전)",
                 x=0.012, ha="left", fontsize=13.5, color=INK)
    fig.tight_layout()
    save(fig, out)


def draw_stocks(path: Path, summary: dict, out: Path) -> None:
    table = pd.read_csv(path).iloc[::-1]
    review = path.stem[-7:]
    index_pct = next(r["index_pct"] for r in summary["reviews"] if r["review"] == review)
    fig, ax = plt.subplots(figsize=(10.5, 5.8))
    ax.barh(table["name"], table["return_pct"], height=0.62, color=ORANGE)
    for row, value in enumerate(table["return_pct"]):
        ax.annotate(f"{value:+.1f}", (value, row), xytext=(4 if value >= 0 else -4, 0),
                    textcoords="offset points", ha="left" if value >= 0 else "right", va="center",
                    fontsize=9.5, color=INK, zorder=5,
                    bbox={"facecolor": "white", "edgecolor": "none", "pad": 0.8})
    for side in ("top", "right", "left", "bottom"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="x", color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.axvline(0, color=SUB, linewidth=0.8)
    ax.axvline(index_pct, color=SUB, linewidth=1.2, linestyle=(0, (4, 3)))
    ax.annotate(f"KODEX 코스닥150 {index_pct:+.1f}%", (index_pct, 1), xycoords=("data", "axes fraction"),
                xytext=(0, 3), textcoords="offset points", ha="center", va="bottom", fontsize=9, color=SUB)
    ax.tick_params(axis="x", colors=SUB, length=0, labelsize=9)
    ax.tick_params(axis="y", colors=INK, length=0, labelsize=10)
    ax.xaxis.set_major_formatter(lambda v, _: f"{v:+.0f}" if v else "0")
    ax.margins(x=0.08, y=0.02)
    ax.set_xlabel("수익률 (%)", color=SUB)
    fig.suptitle(f"{review} 회차 종목별 수익률 (왕복 비용 {summary['cost_round_trip_pct']}% 제외)",
                 x=0.012, ha="left", fontsize=13.5, color=INK)
    fig.tight_layout()
    save(fig, out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawTextHelpFormatter)
    parser.add_argument("what", choices=("reviews", "path", "stocks"))
    parser.add_argument("--summary", default="results/summary.json")
    parser.add_argument("--path", help="path, stocks 그림에 쓸 results 폴더의 CSV")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    plt.rcParams.update({"font.family": "Malgun Gothic", "axes.unicode_minus": False})
    summary = json.loads(Path(args.summary).read_text(encoding="utf-8"))
    if args.what == "reviews":
        draw_reviews(summary, Path(args.out))
    elif args.what == "stocks":
        draw_stocks(Path(args.path), summary, Path(args.out))
    else:
        draw_path(Path(args.path), Path(args.out))


if __name__ == "__main__":
    main()
