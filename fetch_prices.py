"""편입 종목과 지수 ETF의 일봉을 FinanceDataReader로 받아 입력 CSV 형식으로 저장한다.

주의: 2026-09-14부터 FinanceDataReader의 종가는 거래소 정규장 종가(15:30)와 다른 종목이
많다. 그 뒤 회차는 증권사 API나 한국거래소 자료의 정규장 종가를 써야 한다.
"""
from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Callable

import pandas as pd

from rebalance import load_changes

CLOSE_CHANGED_ON = pd.Timestamp("2026-09-14")


def collect(codes: list[str], start: str, reader: Callable[[str, str], pd.DataFrame],
            pause: float = 0.0) -> pd.DataFrame:
    """종목마다 reader(code, start)를 불러 date, code, open, close 긴 표로 합친다."""
    tables = []
    for code in codes:
        try:
            daily = reader(code, start).rename(columns=str.lower)
        except Exception as error:  # 상장폐지 등으로 못 받는 종목은 알리고 넘어간다
            print(f"{code}: 받지 못함 ({type(error).__name__})", file=sys.stderr)
            continue
        daily = daily[daily["close"] > 0]
        tables.append(pd.DataFrame({
            "date": pd.DatetimeIndex(daily.index).strftime("%Y-%m-%d"),
            "code": code,
            "open": daily["open"].to_numpy(),
            "close": daily["close"].to_numpy(),
        }))
        time.sleep(pause)
    return pd.concat(tables, ignore_index=True)


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--changes", required=True, help="편입 목록 CSV")
    parser.add_argument("--index", default="KOSDAQ150")
    parser.add_argument("--benchmark", default="229200")
    parser.add_argument("--start", default="2014-01-01")
    parser.add_argument("--out", required=True, help="저장할 일봉 CSV")
    args = parser.parse_args()

    import FinanceDataReader

    codes = sorted(load_changes(args.changes, args.index)["code"].dropna().unique())
    prices = collect([*codes, args.benchmark], args.start, FinanceDataReader.DataReader, pause=0.2)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    prices.to_csv(args.out, index=False)
    print(f"{prices['code'].nunique()}종목, {len(prices):,}줄 저장")
    if pd.Timestamp(prices["date"].max()) >= CLOSE_CHANGED_ON:
        print("2026-09-14 이후 종가는 정규장 종가와 다를 수 있다. 매도일 종가를 따로 확인할 것.")


if __name__ == "__main__":
    main()
