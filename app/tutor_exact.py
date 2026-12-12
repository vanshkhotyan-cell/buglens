from __future__ import annotations

import re
import sympy as sp


def normalize_math_text(raw: str) -> str:
    txt = str(raw or "").strip()
    txt = re.sub(r"\\(?:d|t)?frac\s*\{([^{}]+)\}\s*\{([^{}]+)\}", r"\1/\2", txt)
    return txt.replace("^", "**").replace("×", "*").replace("÷", "/")


def solve_exact(question: str, attempt: str) -> dict:
    empty = {"correct_answer": None, "steps": [], "is_correct": False}
    q = normalize_math_text(question)
    a = normalize_math_text(attempt)
    if not q:
        return empty
    if "=" in q:
        try:
            lhs_s, rhs_s = q.split("=", 1)
            lhs, rhs = sp.sympify(lhs_s), sp.sympify(rhs_s)
            syms = sorted(lhs.free_symbols | rhs.free_symbols, key=lambda s: s.name)
            if not syms:
                return empty
            x = syms[0]
            sol = sp.solve(sp.Eq(lhs, rhs), x)
            if not sol:
                return empty
        except Exception:
            return empty
        val = sol[0]
        steps = [f"{lhs_s.strip()} = {rhs_s.strip()}", f"{x} = {val}"]
        is_ok = False
        try:
            rhs_a = a.split("=", 1)[1] if "=" in a else a
            is_ok = sp.simplify(sp.sympify(rhs_a) - val) == 0
        except Exception:
            is_ok = False
        return {"correct_answer": f"{x} = {val}", "steps": steps, "is_correct": is_ok}

    try:
        expr = sp.sympify(q, evaluate=False)
        expanded = sp.expand(expr)
        simplified = sp.simplify(expr)
    except Exception:
        return empty
    steps = [q]
    if str(expanded) != q:
        steps.append(str(expanded))
    if str(simplified) != steps[-1]:
        steps.append(str(simplified))
    is_ok = False
    try:
        is_ok = sp.simplify(sp.sympify(a) - simplified) == 0
    except Exception:
        is_ok = False
    return {"correct_answer": str(simplified), "steps": steps, "is_correct": is_ok}
