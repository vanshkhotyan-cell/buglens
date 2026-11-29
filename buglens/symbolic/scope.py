from .ast import Num, Var, Neg, BinOp, Frac, EqNode

from ..schemas import BugID, ScopeResult


def walk(node):
    """Visit every node in the AST."""

    yield node

    if isinstance(node, BinOp):
        yield from walk(node.left)
        yield from walk(node.right)

    elif isinstance(node, Neg):
        yield from walk(node.child)

    elif isinstance(node, Frac):
        yield from walk(node.num)
        yield from walk(node.den)

    elif isinstance(node, EqNode):
        yield from walk(node.lhs)
        yield from walk(node.rhs)


def check_fraction_add(node):

    if not (
        isinstance(node, BinOp)
        and node.op == "+"
        and isinstance(node.left, Frac)
    ):
        return False

    # Normal fraction addition
    if isinstance(node.right, Frac):
        return True

    # Composite: fraction + fraction * fraction
    return (
        isinstance(node.right, BinOp)
        and node.right.op == "*"
        and isinstance(node.right.left, Frac)
        and isinstance(node.right.right, Frac)
    )


def check_binomial_square(node):

    return (
        isinstance(node, BinOp)
        and node.op == "**"
        and isinstance(node.right, Num)
        and node.right.value == 2
        and isinstance(node.left, BinOp)
        and node.left.op in ("+", "-")
    )


def flatten_precedence_chain(node):

    # Fractions remain individual operands
    if isinstance(node, Frac):
        return [node]

    # Flatten arithmetic expressions
    if isinstance(node, BinOp) and node.op in ("+", "-", "*", "/"):

        return (
            flatten_precedence_chain(node.left)
            + [node.op]
            + flatten_precedence_chain(node.right)
        )

    return [node]


def check_precedence(nodes):

    for node in nodes:

        if not isinstance(node, BinOp):
            continue

        if node.op not in ("+", "-", "*", "/"):
            continue

        parts = flatten_precedence_chain(node)

        operators = [
            parts[i]
            for i in range(1, len(parts), 2)
        ]

        low_seen = False

        for op in operators:

            if op in ("+", "-"):
                low_seen = True

            elif op in ("*", "/") and low_seen:
                return True

    return False


def check_negative_distribution(nodes):

    for node in nodes:
        # Example: -(a-b)
        if isinstance(node, Neg):
            if isinstance(node.child, BinOp) and node.child.op in ("+", "-"):
                return True

        # Example: 10-(4-1)
        if (
            isinstance(node, BinOp)
            and node.op == "-"
            and isinstance(node.right, BinOp)
            and node.right.op in ("+", "-")
        ):
            return True

    return False


def is_constant(node):

    if isinstance(node, Num):
        return True

    if isinstance(node, Frac):
        return isinstance(node.num, Num) and isinstance(node.den, Num)

    return False


def check_transposition(node):

    if not isinstance(node, EqNode):
        return False

    # Normal transposition pattern
    for side, other_side in ((node.lhs, node.rhs), (node.rhs, node.lhs)):

        if isinstance(side, BinOp) and side.op in ("+", "-") and is_constant(other_side):

            variable_constant = (
                isinstance(side.left, Var)
                and is_constant(side.right)
            )

            constant_variable = (
                is_constant(side.left)
                and isinstance(side.right, Var)
            )

            if variable_constant or constant_variable:
                return True

    # Composite B4 + B5 pattern: a - (b - x) = c
    lhs = node.lhs

    if (
        isinstance(lhs, BinOp)
        and lhs.op == "-"
        and is_constant(lhs.left)
        and isinstance(lhs.right, BinOp)
        and lhs.right.op == "-"
        and is_constant(lhs.right.left)
        and isinstance(lhs.right.right, Var)
        and is_constant(node.rhs)
    ):
        return True

    return False


def scope_gate(expression):

    nodes = list(walk(expression))

    eligible = []

    # B1: Fraction Addition
    if any(check_fraction_add(n) for n in nodes):
        eligible.append(BugID.B1_FRAC_ADD)

    # B2: Binomial Square
    if any(check_binomial_square(n) for n in nodes):
        eligible.append(BugID.B2_BINOM_SQ)

    # B3: Operator Precedence
    if check_precedence(nodes):
        eligible.append(BugID.B3_NO_PREC)

    # B4: Negative Distribution
    if check_negative_distribution(nodes):
        eligible.append(BugID.B4_NEG_BRACKET)

    # B5: Transposition
    if any(check_transposition(n) for n in nodes):
        eligible.append(BugID.B5_TRANSP_SIGN)

    if eligible:
        return ScopeResult(
            in_scope=True,
            eligible_families=tuple(eligible),
            reason="Supported misconception pattern detected.",
        )

    return ScopeResult(
        in_scope=False, eligible_families=(), reason="No supported misconception pattern detected."
    )


if __name__ == "__main__":
    from intake.parse import parse

    examples = [r"\frac{1}{2}+\frac{1}{3}", "(a+b)^2", "2+3*4", "10-(4-1)", "x+3=7", "x+5"]

    for example in examples:
        result = scope_gate(parse(example))

        print("Input:", example)
        print("In Scope:", result.in_scope)
        print("Eligible:", [bug.value for bug in result.eligible_families])
        print("Reason:", result.reason)
        print()
