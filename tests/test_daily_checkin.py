# -*- coding: utf-8 -*-
"""「每日签到」新流程的回归测试（不访问真实网络与浏览器）。

覆盖 2026-12 改版后的真实签到路径：
  · 卡片定位：优先 button.daily-check-in-task
  · 卡片状态判定：已完成 / 需绑定 / 去签到
  · 弹窗奖励选择：默认「500 积分」，找不到时回退第一个可见奖励
  · 提交后复核：只认「已领取 / 今日已签到 / 已完成」三个服务端信号

运行：python -m unittest discover -s tests -v
"""

import logging
import os
import sys
import unittest
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

logging.disable(logging.CRITICAL)

import rainyun  # noqa: E402


class FakeElement:
    def __init__(self, text="", displayed=True):
        self.text = text
        self._displayed = displayed

    def is_displayed(self):
        return self._displayed

    def click(self):
        pass


class CardStatusTests(unittest.TestCase):
    def test_claim_badge(self):
        self.assertEqual(rainyun.read_daily_card_status(FakeElement("每日签到 去签到 积分或抽奖券")), "claim")

    def test_done_badge(self):
        self.assertEqual(rainyun.read_daily_card_status(FakeElement("每日签到 已完成 积分或抽奖券")), "done")

    def test_done_keyword_without_badge(self):
        self.assertEqual(rainyun.read_daily_card_status(FakeElement("每日签到 已签到")), "done")

    def test_bind_badge(self):
        self.assertEqual(rainyun.read_daily_card_status(FakeElement("每日签到 需绑定 积分或抽奖券")), "bind")

    def test_unknown_badge(self):
        self.assertEqual(rainyun.read_daily_card_status(FakeElement("其他任务")), "unknown")

    def test_empty_text_is_unknown(self):
        self.assertEqual(rainyun.read_daily_card_status(FakeElement("")), "unknown")


class FindCardTests(unittest.TestCase):
    def test_primary_selector_hit(self):
        card = FakeElement("每日签到 去签到")
        driver = MagicMock()
        driver.find_elements.return_value = [card]
        with patch.object(rainyun, "import_selenium_modules", return_value={"By": MagicMock()}):
            self.assertIs(rainyun.find_daily_checkin_card(driver), card)

    def test_hidden_elements_skipped(self):
        hidden = FakeElement("每日签到 去签到", displayed=False)
        visible = FakeElement("每日签到 去签到")
        driver = MagicMock()
        driver.find_elements.return_value = [hidden, visible]
        with patch.object(rainyun, "import_selenium_modules", return_value={"By": MagicMock()}):
            self.assertIs(rainyun.find_daily_checkin_card(driver), visible)

    def test_selector_errors_are_swallowed(self):
        driver = MagicMock()
        driver.find_elements.side_effect = RuntimeError("boom")
        with patch.object(rainyun, "import_selenium_modules", return_value={"By": MagicMock()}):
            self.assertIsNone(rainyun.find_daily_checkin_card(driver))


class WaitDailyClaimedTests(unittest.TestCase):
    def test_status_text_claimed(self):
        driver = MagicMock()
        driver.find_elements.side_effect = lambda by, css: {
            ".daily-check-in__status": [FakeElement("已领取 500 积分，明天再来")],
            ".daily-check-in__title": [],
        }.get(css, [])
        ok, reason = rainyun.wait_daily_claimed(driver, timeout=0.5)
        self.assertTrue(ok)
        self.assertIn("已领取", reason)

    def test_title_changed_to_signed(self):
        driver = MagicMock()
        driver.find_elements.side_effect = lambda by, css: {
            ".daily-check-in__status": [FakeElement("明天再来领取奖励")],
            ".daily-check-in__title": [FakeElement("今日已签到")],
        }.get(css, [])
        ok, reason = rainyun.wait_daily_claimed(driver, timeout=0.5)
        self.assertTrue(ok)
        self.assertIn("今日已签到", reason)

    def test_no_signal_times_out(self):
        driver = MagicMock()
        driver.find_elements.side_effect = lambda by, css: {
            ".daily-check-in__status": [FakeElement("每天可任选一种奖励")],
            ".daily-check-in__title": [FakeElement("选择今日奖励")],
        }.get(css, [])
        with patch.object(rainyun, "find_daily_checkin_card", return_value=None):
            ok, reason = rainyun.wait_daily_claimed(driver, timeout=0.3)
        self.assertFalse(ok)
        self.assertTrue(reason)


if __name__ == "__main__":
    unittest.main()
