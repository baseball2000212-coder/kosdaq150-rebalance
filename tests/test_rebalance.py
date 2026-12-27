"""가짜 데이터로 하는 계산 검사. 인터넷과 실제 시세가 필요 없다.

실행: python -m unittest discover -s tests
"""
import io
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import fetch_prices  # noqa: E402
import rebalance as rb  # noqa: E402
import run_backtest  # noqa: E402

CALENDAR = pd.bdate_range("2020-01-01", periods=120)
ANNOUNCE, EFFECTIVE = CALENDAR[60], CALENDAR[75]
BUY, SELL = CALENDAR[61], CALENDAR[74]
INDEX = "INDEX"


def fake_prices():
    """종목 A, B 와 지수. 시가와 종가를 일부러 다르게 만든다."""
    rng = np.random.default_rng(1)
    closes = pd.DataFrame(
        {code: 100 * np.cumprod(1 + rng.normal(0, 0.02, len(CALENDAR)))
         for code in ("A", "B", INDEX)}, index=CALENDAR)
    return closes * 1.01, closes


def fake_changes(codes=("A", "B"), announce=ANNOUNCE):
    return pd.DataFrame({
        "index": "KOSDAQ150", "review": "2020-06", "announce_date": announce,
        "effective_date": EFFECTIVE, "action": "in", "code": list(codes),
    })


class TestDates(unittest.TestCase):
    def test_buy_next_day_sell_day_before_effective(self):
        window = rb.find_window(CALENDAR, ANNOUNCE, EFFECTIVE)
        self.assertEqual((window.announce, window.buy, window.sell), (ANNOUNCE, BUY, SELL))

    def test_weekend_announcement_buys_monday(self):
        friday = CALENDAR[CALENDAR.dayofweek == 4][10]
        window = rb.find_window(CALENDAR, friday + pd.Timedelta(days=1), EFFECTIVE)
        self.assertEqual(window.announce, friday)
        self.assertEqual(window.buy, friday + pd.Timedelta(days=3))

    def test_holiday_expiry_moves_to_previous_trading_day(self):
        calendar = CALENDAR.drop(SELL)
        self.assertEqual(rb.find_window(calendar, ANNOUNCE, EFFECTIVE).sell, CALENDAR[73])


class TestNoLookAhead(unittest.TestCase):
    def setUp(self):
        self.opens, self.closes = fake_prices()
        self.base, _ = rb.build_trades(fake_changes(), self.opens, self.closes, CALENDAR)

    def rebuilt(self, opens, closes):
        trades, _ = rb.build_trades(fake_changes(), opens, closes, CALENDAR)
        return trades

    def test_buy_is_after_announcement(self):
        self.assertTrue((self.base["buy_day"] > self.base["announce"]).all())

    def test_buy_price_does_not_use_that_days_close(self):
        closes = self.closes.copy()
        closes.loc[BUY] *= 2
        pd.testing.assert_frame_equal(self.base, self.rebuilt(self.opens, closes))

    def test_prices_after_sell_day_do_not_matter(self):
        opens, closes = self.opens.copy(), self.closes.copy()
        opens.loc[CALENDAR[75]:] = np.nan
        closes.loc[CALENDAR[75]:] = np.nan
        pd.testing.assert_frame_equal(self.base, self.rebuilt(opens, closes))

    def test_new_listing_is_judged_by_past_prices_only(self):
        closes = self.closes.copy()
        closes.loc[:CALENDAR[59], "B"] = np.nan
        trades, dropped = rb.build_trades(fake_changes(), self.opens, closes, CALENDAR)
        self.assertEqual(list(trades["code"]), ["A"])
        self.assertEqual(dropped["과거 종가 없음"], 1)


class TestPricesAndCosts(unittest.TestCase):
    def setUp(self):
        self.opens, self.closes = fake_prices()

    def test_buys_at_open_and_sells_at_close(self):
        trades, _ = rb.build_trades(fake_changes(), self.opens, self.closes, CALENDAR)
        first = trades.iloc[0]
        self.assertEqual(first["buy_price"], self.opens.at[BUY, "A"])
        self.assertEqual(first["sell_price"], self.closes.at[SELL, "A"])
        expected = (first["sell_price"] / first["buy_price"] - 1) * 100 - 0.23
        self.assertAlmostEqual(first["return_pct"], expected, places=12)

    def test_flat_price_loses_exactly_the_cost(self):
        self.assertAlmostEqual(rb.net_return(100, 100, rb.cost_percent(2026)), -0.23)

    def test_cost_modes(self):
        self.assertAlmostEqual(rb.cost_percent(2026, "by_year"), 0.23)
        self.assertAlmostEqual(rb.cost_percent(2016, "by_year"), 0.33)
        self.assertAlmostEqual(rb.cost_percent(2026, "flat", slippage=0.1), 0.43)
        with self.assertRaises(ValueError):
            rb.cost_percent(2026, "none")

    def test_missing_sell_price_is_dropped_and_counted(self):
        self.closes.loc[SELL, "B"] = np.nan
        trades, dropped = rb.build_trades(fake_changes(), self.opens, self.closes, CALENDAR)
        self.assertEqual(list(trades["code"]), ["A"])
        self.assertEqual(dropped["시가·종가 없음"], 1)

    def test_shifted_sell_uses_next_open(self):
        trades, _ = rb.build_trades(fake_changes(["A"]), self.opens, self.closes, CALENDAR)
        shifted = rb.shifted_returns(trades, self.opens, self.closes, CALENDAR,
                                     (0, "open"), (1, "open"))
        expected = rb.net_return(self.opens.at[BUY, "A"], self.opens.at[CALENDAR[75], "A"], 0.23)
        self.assertAlmostEqual(shifted["2020-06"], expected, places=12)


class TestTables(unittest.TestCase):
    def test_basket_is_equal_weight_and_index_uses_same_window(self):
        opens, closes = fake_prices()
        trades, _ = rb.build_trades(fake_changes(), opens, closes, CALENDAR)
        table = rb.review_table(trades, opens, closes, INDEX)
        self.assertAlmostEqual(table.at["2020-06", "return_pct"], trades["return_pct"].mean())
        expected = (closes.at[SELL, INDEX] / opens.at[BUY, INDEX] - 1) * 100
        self.assertAlmostEqual(table.at["2020-06", "index_pct"], expected)

    def test_yearly_table_puts_index_next_to_each_review(self):
        reviews = pd.DataFrame({"stocks": [2, 2, 3], "winners": [1, 1, 3], "return_pct": [2.0, -1.0, 4.0],
                                "index_pct": [1.0, 0.5, -0.5]}, index=["2019-12", "2020-06", "2020-12"])
        table = run_backtest.yearly_table(reviews).set_index("year")
        columns = ["june_pct", "june_index_pct", "december_pct", "december_index_pct"]
        self.assertEqual(table.loc["2020", columns].tolist(), [-1.0, 0.5, 4.0, -0.5])
        self.assertTrue(pd.isna(table.at["2019", "june_pct"]))
        self.assertEqual(table.at["2019", "december_index_pct"], 1.0)

    def test_weakest_run(self):
        returns = pd.Series([5.0, -1.0, -2.0, 6.0], index=list("abcd"))
        self.assertEqual(run_backtest.weakest_run(returns, 2),
                         {"from": "b", "to": "c", "mean_pct": -1.5})

    def test_pause_rule_looks_only_at_earlier_reviews(self):
        returns = pd.Series([1.0, -1.0, -1.0, 5.0, -9.0], index=list("abcde"))
        self.assertEqual(run_backtest.paused_reviews(returns, 2), ["c", "d"])


class TestFetch(unittest.TestCase):
    def test_collect_shapes_rows_and_skips_failures(self):
        def reader(code, start):
            if code == "BAD":
                raise ValueError("없는 종목")
            index = pd.to_datetime(["2020-01-02", "2020-01-03"])
            return pd.DataFrame({"Open": [10, 11], "Close": [12, 0]}, index=index)

        with redirect_stderr(io.StringIO()):
            table = fetch_prices.collect(["GOOD", "BAD"], "2020-01-01", reader)
        self.assertEqual(table.to_dict("records"),
                         [{"date": "2020-01-02", "code": "GOOD", "open": 10, "close": 12}])


if __name__ == "__main__":
    unittest.main()
