from __future__ import annotations

from datetime import datetime
from zoneinfo import ZoneInfo

IST = ZoneInfo("Asia/Kolkata")

STUDENT_BUG_NAMES: dict[str, str] = {
    "fraction_add": "Fraction Addition",
    "B1_FRAC_ADD": "Fraction Addition",
    "operator_precedence": "Order of Operations",
    "B2_ORDER_OPS": "Order of Operations",
    "binomial_expand": "Expanding Binomial Squares",
    "B3_BINOMIAL_EXPAND": "Expanding Binomial Squares",
    "unary_minus_distrib": "Distributing Negative Signs",
    "B4_UNARY_MINUS": "Distributing Negative Signs",
    "transposition_sign": "Sign Changes Across Equals",
    "B5_TRANSPOSITION_SIGN": "Sign Changes Across Equals",
}


def bug_label(key: str | None, *, show_code: bool = False) -> str:
    if not key:
        return "Unclassified step"
    name = STUDENT_BUG_NAMES.get(key, key.replace("_", " ").title())
    return f"{name} ({key})" if show_code and key in STUDENT_BUG_NAMES else name


def fmt_num(value: object, digits: int = 3) -> str:
    if value is None:
        return "—"
    if isinstance(value, bool):
        return "Yes" if value else "No"
    if isinstance(value, (int, float)):
        return f"{value:.{digits}f}"
    return str(value)


def fmt_ist(ts: datetime | str | None) -> str:
    if ts is None:
        return "—"
    dt = datetime.fromisoformat(str(ts)) if isinstance(ts, str) else ts
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=ZoneInfo("UTC"))
    return dt.astimezone(IST).strftime("%d %b %Y, %I:%M %p IST")
