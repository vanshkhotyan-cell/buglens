
import multiprocessing as mp
import random

import sympy as sp

from .ast import Num, Var, Neg, BinOp, Frac, EqNode
from .parser import parse
from .scope import scope_gate
from .operators import OPERATORS
from .render import render_ast_latex
from ..schemas import (
    BugID,
    EquivalenceStatus,
    VerificationResult,
    VerifiedCandidate
)


NUMERIC_TOLERANCE = 1e-9
NUMERIC_TEST_POINTS = 8
SIMPLIFY_TIMEOUT = 2.0


# 1. Custom AST to SymPy


def ast_to_sympy(node):

    if isinstance(node, Num):

        if isinstance(node.value, int):
            return sp.Integer(node.value)

        return sp.Rational(str(node.value))

    if isinstance(node, Var):
        return sp.Symbol(node.name)

    if isinstance(node, Neg):
        return -ast_to_sympy(node.child)

    if isinstance(node, Frac):

        numerator = ast_to_sympy(node.num)
        denominator = ast_to_sympy(node.den)

        if denominator == 0:
            raise ZeroDivisionError("Zero denominator")

        return numerator / denominator

    if isinstance(node, BinOp):

        left = ast_to_sympy(node.left)
        right = ast_to_sympy(node.right)

        if node.op == "+":
            return left + right

        if node.op == "-":
            return left - right

        if node.op == "*":
            return left * right

        if node.op == "/":
            return left / right

        if node.op == "**":
            return left ** right

    raise ValueError("Unsupported AST node")


# 2. Convert input


def convert_expression(value):

    if isinstance(value, str):
        return parse(value)

    return value


# 3. Equation solution comparison


def solve_equation(node, target):

    difference = sp.together(
        ast_to_sympy(node.lhs)
        - ast_to_sympy(node.rhs)
    )

    numerator, denominator = sp.fraction(difference)

    if numerator == 0:
        return ("all", ())

    if target not in numerator.free_symbols:

        if numerator.free_symbols:
            return None

        return ("empty", ())

    roots = sp.solve(numerator, target, dict=False)

    if not isinstance(roots, (list, tuple)):
        return None

    valid_roots = []

    for root in roots:

        denominator_value = sp.simplify(
            denominator.subs(target, root)
        )

        if denominator_value == 0:
            continue

        valid_roots.append(sp.simplify(root))

    return ("roots", tuple(valid_roots))


def compare_solution_sets(first, second):

    if first is None or second is None:
        return None

    if first[0] != second[0]:
        return False

    if first[0] != "roots":
        return True

    if len(first[1]) != len(second[1]):
        return False

    unmatched = list(second[1])

    for root_a in first[1]:

        match = None

        for index, root_b in enumerate(unmatched):

            if sp.simplify(root_a - root_b) == 0:
                match = index
                break

        if match is None:
            return False

        unmatched.pop(match)

    return True


# 4. Tier 1: Canonical expansion


def tier1(first, second):

    difference = first - second
    combined = sp.together(difference)

    if sp.denom(combined) != 1:

        if combined == 0:
            return True

        numerator, _ = sp.fraction(combined)

        return sp.expand(numerator) == 0

    return sp.expand(difference) == 0


# 5. Tier 2: Random numerical verification


def tier2(difference):

    symbols = sorted(
        difference.free_symbols,
        key=lambda item: item.name
    )

    if not symbols:

        try:
            return (
                abs(complex(sp.N(difference, 30)))
                <= NUMERIC_TOLERANCE
            )

        except (TypeError, ValueError, OverflowError):
            return None

    denominator = sp.denom(sp.together(difference))

    rng = random.Random()

    valid_points = 0
    attempts = 0

    while valid_points < NUMERIC_TEST_POINTS and attempts < 200:

        substitutions = {}

        for symbol in symbols:

            if valid_points % 2 == 0:

                substitutions[symbol] = sp.Rational(
                    rng.randint(-9, 9),
                    rng.randint(1, 9)
                )

            else:

                value = rng.uniform(-7, 7)

                substitutions[symbol] = sp.Float(
                    f"{value:.8f}"
                )

        attempts += 1

        try:

            denominator_value = sp.N(
                denominator.subs(substitutions),
                30
            )

            # Avoid singularity roots
            if denominator_value == 0:
                continue

            if denominator_value.is_finite is False:
                continue

            residual = sp.N(
                difference.subs(substitutions),
                30
            )

            if residual.is_finite is False:
                continue

            residual = abs(complex(residual))

        except (
            TypeError,
            ValueError,
            ZeroDivisionError,
            OverflowError
        ):
            continue

        if residual > NUMERIC_TOLERANCE:
            return False

        valid_points += 1

    if valid_points == NUMERIC_TEST_POINTS:
        return True

    return None


# 6. Tier 3: Timeout guarded simplify


def simplify_worker(connection, difference):

    try:

        result = sp.simplify(difference) == 0

        connection.send(("ok", bool(result)))

    except BaseException as error:

        connection.send(("error", repr(error)))

    finally:

        connection.close()


def tier3(difference):

    context = mp.get_context("spawn")

    receive_conn, send_conn = context.Pipe(
        duplex=False
    )

    process = context.Process(
        target=simplify_worker,
        args=(send_conn, difference)
    )

    try:

        process.start()
        send_conn.close()

        if receive_conn.poll(SIMPLIFY_TIMEOUT):

            message, result = receive_conn.recv()

            process.join(0.1)

            if process.is_alive():

                process.terminate()
                process.join()

            if message == "ok":
                return result

            return None

        process.terminate()
        process.join()

        return None

    except (OSError, RuntimeError, EOFError):

        if process.is_alive():

            process.terminate()
            process.join()

        return None

    finally:

        receive_conn.close()

        try:
            send_conn.close()
        except OSError:
            pass


# 7. Main equivalence function


def are_equivalent(expr1, expr2):

    try:

        first_ast = convert_expression(expr1)
        second_ast = convert_expression(expr2)

        first_equation = isinstance(first_ast, EqNode)
        second_equation = isinstance(second_ast, EqNode)

        if first_equation != second_equation:

            return VerificationResult(
                EquivalenceStatus.NOT_EQUIVALENT,
                1,
                "Equation and expression are different."
            )

        # Equations: solve and compare solution sets
        if first_equation:

            target = sp.Symbol("x")

            first_solutions = solve_equation(
                first_ast, target
            )

            second_solutions = solve_equation(
                second_ast, target
            )

            result = compare_solution_sets(
                first_solutions,
                second_solutions
            )

            if result is None:

                return VerificationResult(
                    EquivalenceStatus.INCONCLUSIVE,
                    1,
                    "Equation solution sets could not be determined."
                )

            status = (
                EquivalenceStatus.EQUIVALENT
                if result
                else EquivalenceStatus.NOT_EQUIVALENT
            )

            return VerificationResult(
                status,
                1,
                "Equation solution sets compared."
            )

        first = ast_to_sympy(first_ast)
        second = ast_to_sympy(second_ast)

        difference = first - second

        # Tier 1
        if tier1(first, second):

            return VerificationResult(
                EquivalenceStatus.EQUIVALENT,
                1,
                "Canonical expansion/together verified equality."
            )

        if not difference.free_symbols:

            return VerificationResult(
                EquivalenceStatus.NOT_EQUIVALENT,
                1,
                "Exact constant difference is non-zero."
            )

        # Tier 2
        numeric_result = tier2(difference)

        if numeric_result is False:

            return VerificationResult(
                EquivalenceStatus.NOT_EQUIVALENT,
                2,
                "Numerical residual exceeded 1e-9."
            )

        # Tier 3
        simplify_result = tier3(difference)

        if simplify_result is True:

            return VerificationResult(
                EquivalenceStatus.EQUIVALENT,
                3,
                "Timeout-guarded simplify verified equality."
            )

        if simplify_result is False:

            return VerificationResult(
                EquivalenceStatus.NOT_EQUIVALENT,
                3,
                "Simplified difference is non-zero."
            )

        return VerificationResult(
            EquivalenceStatus.INCONCLUSIVE,
            3,
            "Simplification timed out or remained unresolved."
        )

    except (
        TypeError,
        ValueError,
        ZeroDivisionError,
        RecursionError
    ) as error:

        return VerificationResult(
            EquivalenceStatus.INCONCLUSIVE,
            None,
            f"Verification error: {error}"
        )
def verify_candidate(
    candidate_ast,
    template_id="manual",
    family_split_id="manual"
):
    """
    Accept a candidate only when its correct answer
    and applicable bug answers are mathematically distinct.
    """

    try:
        node = convert_expression(candidate_ast)

        scope = scope_gate(node)

        if not scope.in_scope:
            return None

        # Calculate correct answer
        if isinstance(node, EqNode):

            target = sp.Symbol("x")
            solutions = solve_equation(node, target)

            if (
                solutions is None
                or solutions[0] != "roots"
                or len(solutions[1]) != 1
            ):
                return None

            correct_answer = sp.sstr(solutions[1][0])

        else:

            correct_expr = ast_to_sympy(node)

            if correct_expr.has(sp.zoo, sp.nan, sp.oo, -sp.oo):
                return None

            correct_answer = sp.sstr(correct_expr)

        bug_answers = []

        # Run applicable bug operators
        for bug_id in scope.eligible_families:

            result = OPERATORS[bug_id](node)

            if not result.applicable:
                return None

            faulty_answer = result.predicted_expression

            if not faulty_answer:
                return None

            # Compare with correct answer
            comparison = are_equivalent(
                correct_answer,
                faulty_answer
            )

            if comparison.status != EquivalenceStatus.NOT_EQUIVALENT:
                return None

            # Compare with previous bug answers
            for previous_bug, previous_answer in bug_answers:

                comparison = are_equivalent(
                    previous_answer,
                    faulty_answer
                )

                if comparison.status != EquivalenceStatus.NOT_EQUIVALENT:
                    return None

            bug_answers.append(
                (bug_id, faulty_answer)
            )

        return VerifiedCandidate(
            template_id=template_id,
            family_split_id=family_split_id,
            question=render_ast_latex(node),
            correct_answer=correct_answer,
            bug_answers=tuple(bug_answers),
            applicable_families=tuple(scope.eligible_families)
        )

    except (
        TypeError,
        ValueError,
        ZeroDivisionError,
        RecursionError
    ):
        return None