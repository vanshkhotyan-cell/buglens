"""Structural identifiers for bounded mathematical questions."""

from hashlib import sha256

from buglens.symbolic.ast import BinOp, EqNode, Frac, Neg, Num, Var
from buglens.symbolic.parser import parse

HISTORY_WINDOW = 24


def _structure(node):
    if isinstance(node, Num):
        return ("number", str(node.value))
    if isinstance(node, Var):
        return ("variable", node.name)
    if isinstance(node, Neg):
        return ("negative", _structure(node.child))
    if isinstance(node, Frac):
        return ("/", _structure(node.num), _structure(node.den))
    if isinstance(node, EqNode):
        return ("=", _structure(node.lhs), _structure(node.rhs))
    if isinstance(node, BinOp):
        operands = (_structure(node.left), _structure(node.right))
        if node.op in ("+", "*"):
            operands = sorted(operands)
        return (node.op, *operands)
    raise ValueError("Unknown mathematical node")


def fingerprint(raw):
    """Keep pedagogical structure and normalize commutative operands and notation."""
    structure = _structure(parse(raw))
    return sha256(repr(structure).encode("ascii")).hexdigest()


def remember_question(conn, learner, family, key):
    """Refresh display or completion recency in the caller's SQLite write transaction."""
    conn.execute(
        "INSERT OR REPLACE INTO practice_history(learner,family,fingerprint) VALUES (?,?,?)",
        (learner, family, key),
    )
    conn.execute(
        """DELETE FROM practice_history WHERE learner=? AND family=? AND rowid NOT IN
           (SELECT rowid FROM practice_history WHERE learner=? AND family=?
            ORDER BY rowid DESC LIMIT ?)""",
        (learner, family, learner, family, HISTORY_WINDOW),
    )
