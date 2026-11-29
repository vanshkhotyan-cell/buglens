from fractions import Fraction

from .ast import Num, Var, Neg, BinOp, Frac, EqNode
from .render import render_ast_latex

from ..schemas import BugID, ReplayOutput, CompositeReplayOutput


# ==========================================
# HELPER FUNCTIONS
# ==========================================

def display(node):
    return render_ast_latex(node)


# ==========================================
# NUMERIC EVALUATION
# ==========================================

def evaluate_numeric(node):

    if isinstance(node, Num):

        if isinstance(node.value, int):
            return Fraction(node.value)

        return Fraction(str(node.value))

    elif isinstance(node, Neg):

        return -evaluate_numeric(node.child)

    elif isinstance(node, Frac):

        numerator = evaluate_numeric(node.num)
        denominator = evaluate_numeric(node.den)

        return numerator / denominator

    elif isinstance(node, BinOp):

        left = evaluate_numeric(node.left)
        right = evaluate_numeric(node.right)

        if node.op == "+":
            return left + right

        elif node.op == "-":
            return left - right

        elif node.op == "*":
            return left * right

        elif node.op == "/":
            return left / right

        elif node.op == "**":

            if right.denominator != 1:
                raise ValueError("Only integer powers are supported")

            return left ** right.numerator

    raise ValueError("Expression contains unsupported nodes")


def predicted_value(node):

    try:
        return str(evaluate_numeric(node))

    except (ValueError, ZeroDivisionError, TypeError, OverflowError):
        return display(node)


# ==========================================
# B1: FRACTION ADDITION ERROR
# ==========================================

def apply_frac_add(node):

    bug_id = BugID.B1_FRAC_ADD

    if not (
        isinstance(node, BinOp)
        and node.op == "+"
        and isinstance(node.left, Frac)
    ):

        return ReplayOutput(bug_id, False, None, ())

    left = node.left
    right = node.right

    traces = []

    # Handle composite fraction multiplication
    if (
        isinstance(right, BinOp)
        and right.op == "*"
        and isinstance(right.left, Frac)
        and isinstance(right.right, Frac)
    ):

        original_right = right

        try:

            product = evaluate_numeric(right)

            right = Frac(
                Num(product.numerator),
                Num(product.denominator)
            )

            traces.append(
                f"Evaluated multiplication first: {display(original_right)}"
            )

        except (ValueError, ZeroDivisionError):

            right = Frac(
                BinOp(
                    "*",
                    right.left.num,
                    right.right.num
                ),
                BinOp(
                    "*",
                    right.left.den,
                    right.right.den
                )
            )

            traces.append(
                f"Combined fraction multiplication: {display(right)}"
            )

    if not isinstance(right, Frac):

        return ReplayOutput(bug_id, False, None, ())

    a = left.num
    b = left.den

    c = right.num
    d = right.den

    # Faulty rule:
    # (a/b) + (c/d) = (a+c)/(b+d)

    faulty_result = Frac(
        BinOp("+", a, c),
        BinOp("+", b, d)
    )

    result = predicted_value(faulty_result)

    traces.extend([
        f"Detected fraction addition: {display(left)} + {display(right)}",
        f"Added numerators: {display(a)} + {display(c)}",
        f"Added denominators: {display(b)} + {display(d)}",
        f"Predicted faulty answer: {result}"
    ])

    return ReplayOutput(
        bug_id,
        True,
        result,
        tuple(traces)
    )


# ==========================================
# B2: BINOMIAL SQUARE ERROR
# ==========================================

def apply_binom_sq(node):

    bug_id = BugID.B2_BINOM_SQ

    if not (
        isinstance(node, BinOp)
        and node.op == "**"
        and isinstance(node.left, BinOp)
        and node.left.op == "+"
        and isinstance(node.right, Num)
        and node.right.value == 2
    ):

        return ReplayOutput(bug_id, False, None, ())

    a = node.left.left
    b = node.left.right

    # Faulty rule:
    # (a+b)^2 = a^2 + b^2

    faulty_result = BinOp(
        "+",
        BinOp("**", a, Num(2)),
        BinOp("**", b, Num(2))
    )

    result = predicted_value(faulty_result)

    traces = (
        f"Detected binomial square: {display(node.left)} squared",
        f"Squared first term: {display(a)}",
        f"Squared second term: {display(b)}",
        f"Predicted faulty answer: {result}"
    )

    return ReplayOutput(
        bug_id,
        True,
        result,
        traces
    )


# ==========================================
# B3: OPERATOR PRECEDENCE ERROR
# ==========================================

def flatten_left_to_right(node):

    # Fractions must remain individual operands
    if isinstance(node, Frac):
        return [node]

    # Flatten arithmetic expressions
    if isinstance(node, BinOp) and node.op in ("+", "-", "*", "/"):

        return (
            flatten_left_to_right(node.left)
            + [node.op]
            + flatten_left_to_right(node.right)
        )

    return [node]


def combine(left, operator, right):

    if operator == "/":
        return Frac(left, right)

    return BinOp(
        operator,
        left,
        right
    )


def apply_no_prec(node):

    bug_id = BugID.B3_NO_PREC

    if isinstance(node, EqNode):

        return ReplayOutput(
            bug_id, False, None, ()
        )

    if not isinstance(node, (BinOp, Frac)):

        return ReplayOutput(
            bug_id, False, None, ()
        )

    # Skip simple fraction addition
    if (
        isinstance(node, BinOp)
        and node.op == "+"
        and isinstance(node.left, Frac)
        and isinstance(node.right, Frac)
    ):

        return ReplayOutput(
            bug_id, False, None, ()
        )

    parts = flatten_left_to_right(node)

    operators = [
        parts[i]
        for i in range(1, len(parts), 2)
    ]

    has_low_priority = any(
        op in ("+", "-")
        for op in operators
    )

    low_seen = False
    has_high_priority_after = False

    for op in operators:

        if op in ("+", "-"):
            low_seen = True

        elif op in ("*", "/") and low_seen:
            has_high_priority_after = True

    if not (
        has_low_priority
        and has_high_priority_after
    ):

        return ReplayOutput(
            bug_id, False, None, ()
        )

    result_node = parts[0]

    traces = [
        f"Detected mixed operations: {display(node)}",
        "Applied operations strictly from left to right."
    ]

    # Perform operations one by one
    for i in range(1, len(parts), 2):

        operator = parts[i]
        right = parts[i + 1]

        previous = result_node

        result_node = combine(
            result_node,
            operator,
            right
        )

        intermediate = predicted_value(result_node)

        traces.append(
            f"Step {i // 2 + 1}: "
            f"({display(previous)}) {operator} "
            f"({display(right)}) = {intermediate}"
        )

    result = predicted_value(result_node)

    traces.append(
        f"Predicted faulty answer: {result}"
    )

    return ReplayOutput(
        bug_id,
        True,
        result,
        tuple(traces)
    )


# ==========================================
# B4: NEGATIVE BRACKET ERROR
# ==========================================

def apply_neg_bracket(node):

    bug_id = BugID.B4_NEG_BRACKET
    faulty_result = None
    traces = []

    # Existing case: -(a-b)
    if (
        isinstance(node, Neg)
        and isinstance(node.child, BinOp)
        and node.child.op in ("+", "-")
    ):

        inside = node.child
        a = inside.left
        b = inside.right

        faulty_result = BinOp(
            inside.op,
            Neg(a),
            b
        )

        traces.extend([
            f"Detected negative bracket: -({display(inside)})",
            f"Applied minus to first term: -{display(a)}",
            f"Kept second term unchanged: {display(b)}"
        ])

    # Existing case: 10-(4-1)
    elif (
        isinstance(node, BinOp)
        and node.op == "-"
        and isinstance(node.right, BinOp)
        and node.right.op in ("+", "-")
    ):

        a = node.right.left
        b = node.right.right

        first_step = BinOp("-", node.left, a)

        faulty_result = BinOp(
            node.right.op,
            first_step,
            b
        )

        traces.extend([
            f"Detected negative bracket: {display(node)}",
            f"Applied minus to first bracket term: {display(node.left)} - {display(a)}",
            f"Kept second term sign unchanged: {display(b)}"
        ])

    # Composite case: a-(b-x)=c
    elif (
        isinstance(node, EqNode)
        and isinstance(node.lhs, BinOp)
        and node.lhs.op == "-"
        and isinstance(node.lhs.right, BinOp)
        and node.lhs.right.op == "-"
        and isinstance(node.lhs.right.right, Var)
    ):

        a = evaluate_numeric(node.lhs.left)
        b = evaluate_numeric(node.lhs.right.left)
        c = evaluate_numeric(node.rhs)

        # Faulty equation: a-b-x=c
        # Therefore faulty x = a-b-c
        result = a - b - c

        traces.extend([
            f"Detected composite negative bracket: {display(node)}",
            "Incorrectly kept the inner variable sign negative.",
            f"Faulty predicted value: {result}"
        ])

        return ReplayOutput(
            bug_id,
            True,
            str(result),
            tuple(traces)
        )

    if faulty_result is None:
        return ReplayOutput(bug_id, False, None, ())

    result = predicted_value(faulty_result)

    traces.append(f"Predicted faulty answer: {result}")

    return ReplayOutput(
        bug_id,
        True,
        result,
        tuple(traces))
# ==========================================
# B5: TRANSPOSITION SIGN ERROR
# ==========================================

def apply_transp_sign(node):

    bug_id = BugID.B5_TRANSP_SIGN

    if not isinstance(node, EqNode):
        return ReplayOutput(bug_id, False, None, ())

    left = node.lhs
    right = node.rhs

    # Composite case: a-(b-x)=c
    if (
        isinstance(left, BinOp)
        and left.op == "-"
        and isinstance(left.right, BinOp)
        and left.right.op == "-"
        and isinstance(left.right.right, Var)
    ):

        try:
            a = evaluate_numeric(left.left)
            b = evaluate_numeric(left.right.left)
            c = evaluate_numeric(right)

        except (ValueError, ZeroDivisionError, TypeError):
            return ReplayOutput(bug_id, False, None, ())

        # Correct simplification: x + (a-b) = c
        # Faulty transposition: x = c + (a-b)
        result = c + a - b

        traces = (
            f"Detected composite equation: {display(node)}",
            "Simplified the bracket correctly.",
            "Moved the constant without changing its sign.",
            f"Faulty predicted value: {result}"
        )

        return ReplayOutput(
            bug_id,
            True,
            str(result),
            traces
        )

    # Existing normal transposition case
    if not isinstance(left, BinOp) or left.op not in ("+", "-"):
        return ReplayOutput(bug_id, False, None, ())

    if not isinstance(left.left, Var):
        return ReplayOutput(bug_id, False, None, ())

    try:
        evaluate_numeric(left.right)
        evaluate_numeric(right)

    except (ValueError, ZeroDivisionError, TypeError):
        return ReplayOutput(bug_id, False, None, ())

    variable = left.left
    constant = left.right

    faulty_result = BinOp(
        left.op,
        right,
        constant
    )

    result = predicted_value(faulty_result)

    traces = (
        f"Detected equation: {display(node)}",
        f"Moved constant without changing sign: {display(right)} {left.op} {display(constant)}",
        f"Predicted faulty value for {variable.name}: {result}"
    )

    return ReplayOutput(
        bug_id,
        True,
        result,
        traces)
# ==========================================
# OPERATOR REGISTRY
# ==========================================

OPERATORS = {

    BugID.B1_FRAC_ADD: apply_frac_add,

    BugID.B2_BINOM_SQ: apply_binom_sq,

    BugID.B3_NO_PREC: apply_no_prec,

    BugID.B4_NEG_BRACKET: apply_neg_bracket,

    BugID.B5_TRANSP_SIGN: apply_transp_sign

}


# ==========================================
# RUN ALL OPERATORS
# ==========================================

def run_all_operators(node):

    return tuple(
        operator(node)
        for operator in OPERATORS.values()
    )
def apply_composite_b1_b3(node):

    bug_ids = (
        BugID.B1_FRAC_ADD,
        BugID.B3_NO_PREC
    )

    # Required expression structure:
    # a/b + (c/d * e/f)

    if not (
        isinstance(node, BinOp)
        and node.op == "+"
        and isinstance(node.left, Frac)
        and isinstance(node.right, BinOp)
        and node.right.op == "*"
        and isinstance(node.right.left, Frac)
        and isinstance(node.right.right, Frac)
    ):

        return CompositeReplayOutput(
            bug_ids, False, None, ()
        )

    left = node.left
    middle = node.right.left
    last = node.right.right

    traces = []

    # B3: Apply operations left to right
    traces.append(
        "B3: Applied addition before multiplication."
    )

    # B1: Incorrect fraction addition
    faulty_sum = Frac(
        BinOp("+", left.num, middle.num),
        BinOp("+", left.den, middle.den)
    )

    try:

        intermediate = evaluate_numeric(faulty_sum)

        traces.append(
            f"B1: Added numerators and denominators incorrectly: "
            f"{display(faulty_sum)} = {intermediate}"
        )

        # Multiply the faulty fraction by remaining fraction
        final_expression = BinOp(
            "*",
            faulty_sum,
            last
        )

        final_result = evaluate_numeric(final_expression)

    except (
        ValueError,
        ZeroDivisionError,
        TypeError,
        OverflowError
    ):

        return CompositeReplayOutput(
            bug_ids, False, None, ()
        )

    traces.append(
        f"B3: Multiplied {intermediate} by {display(last)}"
    )

    traces.append(
        f"Final combined faulty answer: {final_result}"
    )

    return CompositeReplayOutput(
        bug_ids,
        True,
        str(final_result),
        tuple(traces)
    )