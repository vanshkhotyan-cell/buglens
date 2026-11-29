from buglens.symbolic.sampler import (
    generate_verified_candidates
)

from buglens.symbolic.scorer import (
    score_candidates,
    select_max_eig,
    DEFAULT_POSTERIOR,
    EPSILON_SLIP
)


print("MAX-EIG SCORER TESTING\n")


# Generate 30 verified candidates
candidates = generate_verified_candidates(
    target_count=30,
    seed=2026
)

print("Candidates:", len(candidates))


# Score all candidates
scored = score_candidates(
    candidates,
    posterior=DEFAULT_POSTERIOR,
    epsilon_slip=EPSILON_SLIP
)

print("Scored Candidates:", len(scored))


if len(scored) == len(candidates):

    print("PASS: All candidates scored")

else:

    print("FAIL: Candidate scoring mismatch")


# Select best candidate
best = select_max_eig(
    candidates,
    posterior=DEFAULT_POSTERIOR
)

if best is not None:

    print("\nBest Question:")
    print(best.candidate.question)

    print("Template ID:", best.candidate.template_id)

    print("EIG Score:", best.eig_bits)

    print(
        "Prior Entropy:",
        best.prior_entropy_bits
    )

    print(
        "Expected Posterior Entropy:",
        best.expected_posterior_entropy_bits
    )

    print(
        "Response Classes:",
        best.response_classes
    )

    print("\nPASS: Maximum EIG candidate selected")

else:

    print("FAIL: No candidate selected")


print("\nTesting Complete!")