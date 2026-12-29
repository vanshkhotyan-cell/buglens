from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "app") not in sys.path:
    sys.path.insert(0, str(ROOT / "app"))

CANONICAL_FAMILIES = (
    "fraction_add",
    "binomial_expand",
    "operator_precedence",
    "unary_minus_distrib",
    "transposition_sign",
)

EEDI_KEYWORD_MAP: list[tuple[str, re.Pattern[str]]] = [
    (
        "fraction_add",
        re.compile(r"(add|subtract).*fraction|numerator.*denominator|common denominator", re.I),
    ),
    (
        "binomial_expand",
        re.compile(
            r"expand.*(bracket|double|binomial)|\)\s*\(|(a\s*\+\s*b)\^2|square.*binomial", re.I
        ),
    ),
    (
        "operator_precedence",
        re.compile(
            r"order of operation|bidmas|bodmas|pemdas|multiply before add|left to right", re.I
        ),
    ),
    (
        "unary_minus_distrib",
        re.compile(
            r"negative.*bracket|minus.*bracket|subtract.*bracket|unary minus|directed number.*expand",
            re.I,
        ),
    ),
    (
        "transposition_sign",
        re.compile(
            r"solve.*linear|rearrang|inverse operation|both sides.*equation|change side.*change sign|transpos",
            re.I,
        ),
    ),
]


@dataclass
class EediEvalItem:
    item_id: str
    expression: str
    student_answer: str
    correct_answer: str
    eedi_misconception_id: str
    eedi_misconception_name: str
    gold_label: str


def map_eedi_misconception(name: str) -> str:
    if not name or not name.strip():
        return "out_of_scope"
    for family, pattern in EEDI_KEYWORD_MAP:
        if pattern.search(name):
            return family
    return "out_of_scope"


def load_misconception_lookup(mapping_csv: Path | None) -> dict[str, str]:
    if not mapping_csv or not mapping_csv.exists():
        return {}
    lookup: dict[str, str] = {}
    with mapping_csv.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            mid = str(row.get("MisconceptionId", "")).strip()
            mname = str(row.get("MisconceptionName", "")).strip()
            if mid:
                lookup[mid] = mname
    return lookup


def clean_latex_math(raw: str) -> str:
    s = raw.strip()
    latex_spans = re.findall(r"\$([^$]+)\$|\\\((.+?)\\\)", s, flags=re.DOTALL)
    flat = [a or b for a, b in latex_spans if (a or b).strip()]
    if flat:
        s = max(flat, key=len)
    s = (
        s.replace("\\frac", "\frac")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\cdot", "*")
    )
    s = s.replace(r"\times", "*").replace(r"\div", "/").replace(r"\cdot", "*")
    s = (
        s.replace(r"\left", "")
        .replace(r"\right", "")
        .replace(r"\boldsymbol", "")
        .replace(r"\equiv", "=")
    )
    s = re.sub(r"\frac\{([^{}]+)\}\{([^{}]+)\}", r"(\1)/(\2)", s)
    s = re.sub(r"\^\{([^{}]+)\}", r"^\1", s)
    s = re.sub(r"(\d)\s+([a-zA-Z])", r"\1*\2", s)
    s = re.sub(r"\s+", " ", s).strip()
    # Normalize single non-x variable (e.g. d, n, t) to x for BugLens AST scope
    vars_found = set(re.findall(r"\b([a-zA-Z])\b", s))
    if len(vars_found) == 1:
        only_var = next(iter(vars_found))
        if only_var not in ("x", "y", "z"):
            s = re.sub(rf"\b{only_var}\b", "x", s)
    return s


def is_expression_level_item(expr: str, ans: str) -> bool:
    if not expr or not ans or len(expr) > 120 or len(ans) > 80:
        return False
    blocked = ("\\begin", "\\bigstar", "\\text", "\\color", "?")
    if any(b in expr or b in ans for b in blocked):
        return False
    return bool(re.search(r"[0-9x-zX-Z]", ans)) and bool(re.search(r"[+\-*/^=()]", expr))


def extract_math_expression(question_text: str) -> str:
    return clean_latex_math(question_text)


def load_eedi_items(
    data_path: Path, mapping_csv: Path | None = None, limit: int | None = None
) -> list[EediEvalItem]:
    items: list[EediEvalItem] = []
    if data_path.suffix.lower() == ".jsonl":
        with data_path.open("r", encoding="utf-8-sig") as f:
            for idx, line in enumerate(f):
                if not line.strip():
                    continue
                obj = json.loads(line)
                mname = str(obj.get("eedi_misconception_name", ""))
                gold = obj.get("gold_label") or map_eedi_misconception(mname)
                items.append(
                    EediEvalItem(
                        item_id=str(obj.get("item_id", f"eedi_{idx}")),
                        expression=str(obj["expression"]),
                        student_answer=str(obj["student_answer"]),
                        correct_answer=str(obj.get("correct_answer", "")),
                        eedi_misconception_id=str(obj.get("eedi_misconception_id", "")),
                        eedi_misconception_name=mname,
                        gold_label=gold,
                    )
                )
                if limit and len(items) >= limit:
                    break
        return items

    lookup = load_misconception_lookup(mapping_csv)
    with data_path.open("r", encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            qid = str(row.get("QuestionId", len(items))).strip()
            qtext = str(row.get("QuestionText", "")).strip()
            correct_opt = str(row.get("CorrectAnswer", "")).strip().upper()
            correct_text = str(row.get(f"Answer{correct_opt}Text", "")).strip()
            expr = extract_math_expression(qtext)
            for opt in ("A", "B", "C", "D"):
                if opt == correct_opt:
                    continue
                mid = str(row.get(f"Misconception{opt}Id", "")).strip()
                if not mid or mid.lower() in ("na", "nan", "none"):
                    continue
                if mid.endswith(".0"):
                    mid = mid[:-2]
                ans_text = clean_latex_math(str(row.get(f"Answer{opt}Text", "")))
                mname = lookup.get(mid, "")
                items.append(
                    EediEvalItem(
                        item_id=f"{qid}_{opt}",
                        expression=expr,
                        student_answer=ans_text,
                        correct_answer=correct_text,
                        eedi_misconception_id=mid,
                        eedi_misconception_name=mname,
                        gold_label=map_eedi_misconception(mname),
                    )
                )
                if limit and len(items) >= limit:
                    return items
    return items


def compute_metrics(records: list[dict[str, str | float]]) -> dict[str, object]:
    n = len(records)
    if n == 0:
        return {"n_total": 0}

    abstained = [r for r in records if r["action"] == "ABSTAIN"]
    taught = [r for r in records if r["action"] == "TEACH"]
    probed = [r for r in records if r["action"] == "PROBE"]

    top1_hits = sum(
        1 for r in records if r["action"] != "ABSTAIN" and r["pred_family"] == r["gold_label"]
    )
    teach_hits = sum(1 for r in taught if r["pred_family"] == r["gold_label"])
    selective_precision = (teach_hits / len(taught)) if taught else 0.0

    oos_items = [r for r in records if r["gold_label"] == "out_of_scope"]
    oos_rejected = sum(1 for r in oos_items if r["action"] == "ABSTAIN")
    oos_rejection_rate = (oos_rejected / len(oos_items)) if oos_items else 0.0

    in_scope = [r for r in records if r["gold_label"] in CANONICAL_FAMILIES]
    in_scope_taught = [r for r in in_scope if r["action"] == "TEACH"]
    in_scope_hits = sum(1 for r in in_scope_taught if r["pred_family"] == r["gold_label"])

    f1_by_family: dict[str, float] = {}
    for fam in CANONICAL_FAMILIES:
        tp = sum(
            1
            for r in records
            if r["action"] != "ABSTAIN" and r["pred_family"] == fam and r["gold_label"] == fam
        )
        fp = sum(
            1
            for r in records
            if r["action"] != "ABSTAIN" and r["pred_family"] == fam and r["gold_label"] != fam
        )
        fn = sum(
            1
            for r in records
            if r["gold_label"] == fam and (r["action"] == "ABSTAIN" or r["pred_family"] != fam)
        )
        denom = 2 * tp + fp + fn
        f1_by_family[fam] = round((2 * tp / denom), 4) if denom else 0.0

    macro_f1 = round(sum(f1_by_family.values()) / len(CANONICAL_FAMILIES), 4)

    return {
        "n_total": n,
        "n_in_scope": len(in_scope),
        "n_in_scope_expression_level": sum(
            1
            for r in in_scope
            if is_expression_level_item(str(r["expression"]), str(r["student_answer"]))
        ),
        "n_in_scope_expression_level": sum(
            1
            for r in in_scope
            if is_expression_level_item(str(r["expression"]), str(r["student_answer"]))
        ),
        "n_in_scope_non_abstained": sum(1 for r in in_scope if r["action"] != "ABSTAIN"),
        "n_out_of_scope": len(oos_items),
        "overall_top1": round(top1_hits / n, 4),
        "abstention_rate": round(len(abstained) / n, 4),
        "probe_rate": round(len(probed) / n, 4),
        "teach_coverage": round(len(taught) / n, 4),
        "selective_teach_precision": round(selective_precision, 4),
        "in_scope_teach_coverage": round(len(in_scope_taught) / len(in_scope), 4)
        if in_scope
        else 0.0,
        "in_scope_teach_precision": round(in_scope_hits / len(in_scope_taught), 4)
        if in_scope_taught
        else 0.0,
        "oos_abstention_rate": round(oos_rejection_rate, 4),
        "macro_f1": macro_f1,
        "f1_by_family": f1_by_family,
    }


def resolve_buglens_predictor() -> Callable[[str, str], tuple[str, str, float]]:
    from dataclasses import replace
    import numpy as np
    import sympy as sp_sym
    import buglens.symbolic.parser as sp_parse
    import buglens.symbolic.operators as op
    from buglens.modeling.fusion import (
        smoothed_symbolic_likelihood as symbolic_likelihood,
        selective_decision_policy as selective_decision_policy,
    )

    def _equiv(a: str | None, b: str) -> bool:
        if not a:
            return False
        sa = str(a).strip().replace("^", "**")
        sb = str(b).strip().replace("^", "**")
        if sa == sb:
            return True
        try:
            ea = sp_sym.sympify(sa)
            eb = sp_sym.sympify(sb)
            return sp_sym.simplify(ea - eb) == 0
        except Exception:
            return False

    def _predict(expr: str, ans: str) -> tuple[str, str, float]:
        try:
            ast_node = sp_parse.parse(expr)
            raw_outputs = list(op.run_all_operators(ast_node))
        except Exception:
            return "ABSTAIN", "unknown", 0.0

        matched_outputs = [
            ro.model_copy(update={"matches_student": _equiv(ro.predicted_expression, ans)})
            for ro in raw_outputs
        ]
        if not any(ro.matches_student for ro in matched_outputs):
            return "ABSTAIN", "unknown", 0.0

        lik = symbolic_likelihood(matched_outputs)
        prior = np.ones_like(lik, dtype=float) / len(lik)
        post = prior * lik
        if post.sum() <= 0:
            return "ABSTAIN", "unknown", 0.0
        post = post / post.sum()

        dec = selective_decision_policy(post, matched_outputs)
        action = str(dec.action).upper()
        top_family = str(dec.target_bug or "unknown")
        top_prob = float(dec.confidence)
        return action, top_family, top_prob

    return _predict


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BugLens on Eedi misconception data.")
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--mapping", type=Path, default=None)
    parser.add_argument("--limit", type=int, default=500)
    parser.add_argument("--out", type=Path, default=Path("reports/eedi_eval.json"))
    args = parser.parse_args()

    items = load_eedi_items(args.data, args.mapping, limit=args.limit)
    dist = Counter(it.gold_label for it in items)
    print(f"Loaded {len(items)} Eedi distractor items | Label distribution: {dict(dist)}")

    predict = resolve_buglens_predictor()
    records: list[dict[str, str | float]] = []
    for it in items:
        action, pred_family, top_prob = predict(it.expression, it.student_answer)
        records.append(
            {
                **asdict(it),
                "action": action,
                "pred_family": pred_family,
                "top_prob": round(top_prob, 4),
            }
        )

    summary = compute_metrics(records)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps({"summary": summary, "records": records}, indent=2), encoding="utf-8-sig"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
