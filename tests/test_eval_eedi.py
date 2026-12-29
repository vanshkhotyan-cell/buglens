from __future__ import annotations

from pathlib import Path

from scripts.eval_eedi import (
    clean_latex_math,
    compute_metrics,
    is_expression_level_item,
    load_eedi_items,
    map_eedi_misconception,
)


def test_map_eedi_misconception_canonical_and_oos() -> None:
    assert (
        map_eedi_misconception("Adds numerators and denominators when adding fractions")
        == "fraction_add"
    )
    assert (
        map_eedi_misconception("Believes (a + b)^2 = a^2 + b^2 when expanding binomials")
        == "binomial_expand"
    )
    assert (
        map_eedi_misconception("Ignores order of operations and evaluates left to right")
        == "operator_precedence"
    )
    assert (
        map_eedi_misconception("Fails to distribute negative sign across bracket")
        == "unary_minus_distrib"
    )
    assert (
        map_eedi_misconception("Fails to change sign when transposing term across equation")
        == "transposition_sign"
    )
    assert map_eedi_misconception("Confuses area and perimeter of a rectangle") == "out_of_scope"
    assert map_eedi_misconception("") == "out_of_scope"


def test_clean_latex_math_strips_delimiters_and_normalizes_var() -> None:
    assert clean_latex_math(r"\( \frac{3}{10} + \frac{5}{10} \)") == "(3)/(10) + (5)/(10)"
    assert clean_latex_math(r"$2 + 3 \times 4$") == "2 + 3 * 4"
    assert clean_latex_math(r"\( 3 t + 5 = 11 \)") == "3*x + 5 = 11"


def test_is_expression_level_item_filters_non_expressions() -> None:
    assert is_expression_level_item("(3)/(10) + (5)/(10)", "(4)/(10)") is True
    assert is_expression_level_item("13", "Does not need brackets") is False
    assert is_expression_level_item(r"\begin{array}{c}1\end{array}", "2") is False


def test_load_eedi_smoke_jsonl() -> None:
    smoke_path = Path("data/eedi_smoke.jsonl")
    items = load_eedi_items(smoke_path)
    assert len(items) == 12
    assert items[0].gold_label == "fraction_add"
    assert items[-1].gold_label == "out_of_scope"


def test_compute_metrics_selective_and_oos() -> None:
    records = [
        {
            "expression": "1/2 + 1/3",
            "student_answer": "2/5",
            "action": "TEACH",
            "pred_family": "fraction_add",
            "gold_label": "fraction_add",
            "top_prob": 0.92,
        },
        {
            "expression": "sqrt(16+9)",
            "student_answer": "7",
            "action": "ABSTAIN",
            "pred_family": "unknown",
            "gold_label": "out_of_scope",
            "top_prob": 0.0,
        },
    ]
    summary = compute_metrics(records)
    assert summary["selective_teach_precision"] == 1.0
    assert summary["oos_abstention_rate"] == 1.0
