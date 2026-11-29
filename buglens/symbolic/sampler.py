import random

from ..schemas import BugID, ProbeTemplate
from .verifier import verify_candidate


# ==========================================
# 18 PARAMETERIZED TEMPLATES
# ==========================================

TEMPLATES = (

    # B1: Fraction Addition (3 templates)

    ProbeTemplate(
        template_id="B1_001",
        family_split_id="frac_add_core",
        expression_template=r"\frac{{{a}}}{{{b}}}+\frac{{{c}}}{{{d}}}",
        applicable_families=(BugID.B1_FRAC_ADD,),
        parameter_names=("a", "b", "c", "d")
    ),

    ProbeTemplate(
        template_id="B1_002",
        family_split_id="frac_add_core",
        expression_template=r"\frac{{{a}}}{{{b}}}+\frac{{{c}*{e}}}{{{d}}}",
        applicable_families=(BugID.B1_FRAC_ADD,),
        parameter_names=("a", "b", "c", "d", "e")
    ),

    ProbeTemplate(
        template_id="B1_003",
        family_split_id="frac_add_core",
        expression_template=r"\frac{{{a}+{c}}}{{{b}}}+\frac{{{d}}}{{{e}}}",
        applicable_families=(BugID.B1_FRAC_ADD,),
        parameter_names=("a", "b", "c", "d", "e")
    ),

    # B2: Binomial Square (3 templates)

    ProbeTemplate(
        template_id="B2_001",
        family_split_id="binom_square_core",
        expression_template="({a}+{b})^2",
        applicable_families=(BugID.B2_BINOM_SQ,),
        parameter_names=("a", "b")
    ),

    ProbeTemplate(
        template_id="B2_002",
        family_split_id="binom_square_core",
        expression_template="({a}+({b}+{c}))^2",
        applicable_families=(BugID.B2_BINOM_SQ,),
        parameter_names=("a", "b", "c")
    ),

    ProbeTemplate(
        template_id="B2_003",
        family_split_id="binom_square_core",
        expression_template="(({a}*{b})+{c})^2",
        applicable_families=(BugID.B2_BINOM_SQ,),
        parameter_names=("a", "b", "c")
    ),

    # B3: Operator Precedence (3 templates)

    ProbeTemplate(
        template_id="B3_001",
        family_split_id="precedence_core",
        expression_template="{a}+{b}*{c}",
        applicable_families=(BugID.B3_NO_PREC,),
        parameter_names=("a", "b", "c")
    ),

    ProbeTemplate(
        template_id="B3_002",
        family_split_id="precedence_core",
        expression_template="{a}-{b}*{c}",
        applicable_families=(BugID.B3_NO_PREC,),
        parameter_names=("a", "b", "c")
    ),

    ProbeTemplate(
        template_id="B3_003",
        family_split_id="precedence_core",
        expression_template="{a}+{b}*{c}+{d}",
        applicable_families=(BugID.B3_NO_PREC,),
        parameter_names=("a", "b", "c", "d")
    ),

    # B4: Negative Bracket (3 templates)

    ProbeTemplate(
        template_id="B4_001",
        family_split_id="neg_bracket_core",
        expression_template="{a}-({b}-{c})",
        applicable_families=(BugID.B4_NEG_BRACKET,),
        parameter_names=("a", "b", "c")
    ),

    ProbeTemplate(
        template_id="B4_002",
        family_split_id="neg_bracket_core",
        expression_template="{a}-({b}+{c})",
        applicable_families=(BugID.B4_NEG_BRACKET,),
        parameter_names=("a", "b", "c")
    ),

    ProbeTemplate(
        template_id="B4_003",
        family_split_id="neg_bracket_core",
        expression_template="-({a}+{b})",
        applicable_families=(BugID.B4_NEG_BRACKET,),
        parameter_names=("a", "b")
    ),

    # B5: Transposition Sign (3 templates)

    ProbeTemplate(
        template_id="B5_001",
        family_split_id="transposition_core",
        expression_template="x+{a}={b}",
        applicable_families=(BugID.B5_TRANSP_SIGN,),
        parameter_names=("a", "b")
    ),

    ProbeTemplate(
        template_id="B5_002",
        family_split_id="transposition_core",
        expression_template="x-{a}={b}",
        applicable_families=(BugID.B5_TRANSP_SIGN,),
        parameter_names=("a", "b")
    ),

    ProbeTemplate(
        template_id="B5_003",
        family_split_id="transposition_core",
        expression_template=r"x+{a}=\frac{{{b}}}{{{c}}}",
        applicable_families=(BugID.B5_TRANSP_SIGN,),
        parameter_names=("a", "b", "c")
    ),

    # Composite B1 + B3 (2 templates)

    ProbeTemplate(
        template_id="CB13_001",
        family_split_id="composite_frac_precedence",
        expression_template=r"\frac{{{a}}}{{{b}}}+\frac{{{c}}}{{{d}}}*\frac{{{e}}}{{{f}}}",
        applicable_families=(
            BugID.B1_FRAC_ADD,
            BugID.B3_NO_PREC
        ),
        parameter_names=("a", "b", "c", "d", "e", "f"),
        is_composite=True
    ),

    ProbeTemplate(
        template_id="CB13_002",
        family_split_id="composite_frac_precedence",
        expression_template=r"\frac{{{a}}}{{{b}}}+\frac{{{c}}}{{{d}}}*\frac{{{e}+{g}}}{{{f}}}",
        applicable_families=(
            BugID.B1_FRAC_ADD,
            BugID.B3_NO_PREC
        ),
        parameter_names=("a", "b", "c", "d", "e", "f", "g"),
        is_composite=True
    ),

    # Composite B4 + B5 (1 template)

    ProbeTemplate(
        template_id="CB45_001",
        family_split_id="composite_bracket_transposition",
        expression_template="{a}-({b}-x)={c}",
        applicable_families=(
            BugID.B4_NEG_BRACKET,
            BugID.B5_TRANSP_SIGN
        ),
        parameter_names=("a", "b", "c"),
        is_composite=True
    )
)


# ==========================================
# GET ALL TEMPLATES
# ==========================================

def get_templates():

    return TEMPLATES


# ==========================================
# RENDER PARAMETERIZED TEMPLATE
# ==========================================
# ==========================================
# RENDER PARAMETERIZED TEMPLATE
# ==========================================

def render_template(template, parameters):

    missing = set(template.parameter_names) - set(parameters)

    if missing:
        raise ValueError(
            f"Missing parameters: {missing}"
        )

    return template.expression_template.format_map(parameters)


# ==========================================
# GENERATE RANDOM PARAMETERS
# ==========================================

def generate_parameters(template, rng):

    return {
        name: rng.randint(1, 8)
        for name in template.parameter_names
    }
def generate_verified_candidates(
    target_count=40,
    seed=2026,
    max_attempts=1200
):

    if target_count < 1:
        raise ValueError("target_count must be positive")

    rng = random.Random(seed)

    candidates = []
    seen = set()

    attempts = 0

    while len(candidates) < target_count and attempts < max_attempts:

        template = TEMPLATES[attempts % len(TEMPLATES)]
        attempts += 1

        parameters = generate_parameters(template, rng)

        try:
            expression = render_template(template, parameters)

            key = (template.template_id, expression)

            if key in seen:
                continue

            seen.add(key)

            candidate = verify_candidate(
                expression,
                template_id=template.template_id,
                family_split_id=template.family_split_id
            )

            if candidate is None:
                continue

            # Check declared and detected bug families
            expected_families = set(template.applicable_families)
            actual_families = set(candidate.applicable_families)

            if actual_families != expected_families:
                continue

            # Accept verified candidate
            candidates.append(candidate)

        except (
            ValueError,
            TypeError,
            ZeroDivisionError
        ):
            continue

    return tuple(candidates)
# ==========================================
# GENERATE RANDOM PARAMETERS
# ==========================================

def generate_parameters(template, rng):

    return {
        name: rng.randint(1, 8)
        for name in template.parameter_names
    }


# ==========================================
# GENERATE VERIFIED CANDIDATES
# ==========================================

def generate_verified_candidates(
    target_count=40,
    seed=2026,
    max_attempts=1200
):

    if target_count < 1:
        raise ValueError("target_count must be positive")

    rng = random.Random(seed)

    candidates = []
    seen = set()

    attempts = 0

    while len(candidates) < target_count and attempts < max_attempts:

        template = TEMPLATES[attempts % len(TEMPLATES)]

        attempts += 1

        parameters = generate_parameters(
            template,
            rng
        )

        try:

            expression = render_template(
                template,
                parameters
            )

            # Avoid duplicate candidates
            key = (
                template.template_id,
                expression
            )

            if key in seen:
                continue

            seen.add(key)

            # Every candidate passes through SymPy verification
            candidate = verify_candidate(
                expression,
                template_id=template.template_id,
                family_split_id=template.family_split_id
            )

            if candidate is None:
                continue

                # Check that all declared bug families are actually supported
            expected_families = set(template.applicable_families)

            actual_families = set(candidate.applicable_families)

            if actual_families != expected_families:
                continue

            candidates.append(candidate)

        except (
            ValueError,
            TypeError,
            ZeroDivisionError
        ):
            continue

    return tuple(candidates)