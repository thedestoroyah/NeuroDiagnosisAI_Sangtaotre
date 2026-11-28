"""Giờ in trên PDF phải là GMT+7: DB lưu giờ UTC không kèm múi giờ."""

import datetime
import os

os.environ.setdefault("DATABASE_URL", "sqlite+pysqlite:///:memory:")

from routers.analysis import format_vn_time, vn_date_for_filename


def test_naive_utc_is_converted_to_gmt7_and_labeled():
    # Ca thật đã gặp: DB 15:32 UTC, giao diện hiển thị 22:32.
    assert format_vn_time(datetime.datetime(2026, 11, 20, 15, 32, 20)) == "2026-11-20 22:32 (GMT+7)"


def test_conversion_crosses_midnight():
    assert format_vn_time(datetime.datetime(2026, 11, 27, 18, 31)) == "2026-11-28 01:31 (GMT+7)"


def test_aware_datetime_is_converted_not_double_shifted():
    aware = datetime.datetime(2026, 11, 20, 8, 0, tzinfo=datetime.timezone(datetime.timedelta(hours=7)))
    assert format_vn_time(aware) == "2026-11-20 08:00 (GMT+7)"


def test_missing_time_is_na():
    assert format_vn_time(None) == "N/A"


def test_filename_date_uses_vietnam_calendar_day():
    # 17:30 UTC ngày 27/11 đã là ngày 28/11 ở Việt Nam.
    assert vn_date_for_filename(datetime.datetime(2026, 11, 27, 17, 30)) == "28-11-2026"
