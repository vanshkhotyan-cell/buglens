import math

from dataclasses import dataclass
from typing import Mapping

from ..schemas import BugID


# ==========================================
# CONFIGURATION
# ==========================================

EPSILON_SLIP = 0.08

CORRECT_CLASS = "CORRECT"

BUG_CLASSES = (
    BugID.B1_FRAC_ADD.value,
    BugID.B2_BINOM_SQ.value,
    BugID.B3_NO_PREC.value,
    BugID.B4_NEG_BRACKET.value,
    BugID.B5_TRANSP_SIGN.value,
)

ALL_CLASSES = (
    CORRECT_CLASS,
    *BUG_CLASSES
)


# ==========================================
# DEFAULT 6-CLASS POSTERIOR
# ==========================================

DEFAULT_POSTERIOR = {
    class_name: 1 / 6
    for class_name in ALL_CLASSES
}


# ==========================================
# RESULT STRUCTURE
# ==========================================

@dataclass(frozen=True)
class CandidateScore:

    candidate: object

    eig_bits: float

    prior_entropy_bits: float

    expected_posterior_entropy_bits: float

    response_probabilities: dict

    response_classes: tuple


# ==========================================
# POSTERIOR NORMALIZATION
# ==========================================

def normalize_posterior(posterior=None):

    if posterior is None:
        posterior = DEFAULT_POSTERIOR

    normalized_input = {}

    for key, value in posterior.items():

        name = getattr(key, "value", key)

        normalized_input[name] = float(value)

    probabilities = []

    for class_name in ALL_CLASSES:

        if class_name not in normalized_input:

            raise ValueError(
                f"Missing posterior class: {class_name}"
            )

        value = normalized_input[class_name]

        if not math.isfinite(value) or value < 0:

            raise ValueError(
                f"Invalid probability for {class_name}"
            )

        probabilities.append(value)

    total = sum(probabilities)

    if total <= 0:

        raise ValueError(
            "Posterior probability sum must be positive"
        )

    return {
        class_name: probability / total
        for class_name, probability
        in zip(ALL_CLASSES, probabilities)
    }


# ==========================================
# SHANNON ENTROPY
# ==========================================

def entropy(probabilities):

    return -sum(
        probability * math.log2(probability)
        for probability in probabilities
        if probability > 0
    )


# ==========================================
# BUILD RESPONSE LIKELIHOOD MATRIX
# ==========================================

def build_likelihood_matrix(candidate, epsilon_slip=EPSILON_SLIP):

    if not 0 <= epsilon_slip < 1:

        raise ValueError(
            "epsilon_slip must be between 0 and 1"
        )

    applicable = {
        getattr(bug_id, "value", bug_id)
        for bug_id in candidate.applicable_families
    }

    bug_answers = {
        getattr(bug_id, "value", bug_id): answer
        for bug_id, answer in candidate.bug_answers
    }

    # Every applicable bug must have an answer
    missing = applicable - set(bug_answers)

    if missing:

        raise ValueError(
            f"Missing bug answers: {missing}"
        )

    # Response equivalence classes
    response_classes = [
        "a_corr",
        "a_other"
    ]

    for bug_id in BUG_CLASSES:

        if bug_id in applicable:

            response_classes.append(
                f"a_{bug_id}"
            )

    # Build 6 x number-of-responses matrix
    likelihood_matrix = {}

    for concept in ALL_CLASSES:

        row = {
            response: 0.0
            for response in response_classes
        }

        # Determine expected answer
        if (
            concept in BUG_CLASSES
            and concept in applicable
        ):

            expected_response = f"a_{concept}"

        else:

            expected_response = "a_corr"

        # Correct/bug answer probability
        row[expected_response] = 1 - epsilon_slip

        # Slip probability
        row["a_other"] += epsilon_slip

        likelihood_matrix[concept] = row

    return response_classes, likelihood_matrix


# ==========================================
# EXPECTED INFORMATION GAIN
# ==========================================

def score_candidate(
    candidate,
    posterior=None,
    epsilon_slip=EPSILON_SLIP
):

    posterior = normalize_posterior(posterior)

    response_classes, likelihood_matrix = (
        build_likelihood_matrix(
            candidate,
            epsilon_slip
        )
    )

    # Entropy before asking the question
    prior_entropy = entropy(
        posterior.values()
    )

    response_probabilities = {}

    expected_posterior_entropy = 0.0

    # Calculate each possible response
    for response in response_classes:

        # P(a | q, pi)
        response_probability = sum(
            posterior[concept]
            * likelihood_matrix[concept][response]
            for concept in ALL_CLASSES
        )

        response_probabilities[response] = (
            response_probability
        )

        if response_probability == 0:
            continue

        # Bayes posterior after response
        updated_posterior = {}

        for concept in ALL_CLASSES:

            numerator = (
                posterior[concept]
                * likelihood_matrix[concept][response]
            )

            updated_posterior[concept] = (
                numerator / response_probability
            )

        # H(pi | a, q)
        posterior_entropy = entropy(
            updated_posterior.values()
        )

        expected_posterior_entropy += (
            response_probability
            * posterior_entropy
        )

    # EIG = Prior entropy - Expected posterior entropy
    eig = (
        prior_entropy
        - expected_posterior_entropy
    )

    eig = max(0.0, eig)

    return CandidateScore(
        candidate=candidate,
        eig_bits=eig,
        prior_entropy_bits=prior_entropy,
        expected_posterior_entropy_bits=(
            expected_posterior_entropy
        ),
        response_probabilities=response_probabilities,
        response_classes=tuple(response_classes)
    )


# ==========================================
# SCORE ALL CANDIDATES
# ==========================================

def score_candidates(
    candidates,
    posterior=None,
    epsilon_slip=EPSILON_SLIP
):

    results = []

    for candidate in candidates:

        result = score_candidate(
            candidate,
            posterior,
            epsilon_slip
        )

        results.append(result)

    return tuple(
        sorted(
            results,
            key=lambda item: item.eig_bits,
            reverse=True
        )
    )


# ==========================================
# SELECT MAX-EIG QUESTION
# ==========================================

def select_max_eig(
    candidates,
    posterior=None,
    epsilon_slip=EPSILON_SLIP
):

    scored = score_candidates(
        candidates,
        posterior,
        epsilon_slip
    )

    if not scored:
        return None

    return scored[0]