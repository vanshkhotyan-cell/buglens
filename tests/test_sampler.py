from collections import Counter

from buglens.symbolic.sampler import (
    get_templates,
    generate_verified_candidates
)


print("SAMPLER TESTING\n")

templates = get_templates()

print("Total Templates:", len(templates))

assert len(templates) == 18

assert len({
    template.template_id
    for template in templates
}) == 18

print("PASS: All 18 templates registered")

candidates = generate_verified_candidates(
    target_count=30,
    seed=2026,
    max_attempts=3000
)

print("\nGenerated Candidates:", len(candidates))

if len(candidates) == 30:

    print("PASS: 30 verified candidates generated")

else:

    print("WARNING: Only", len(candidates), "candidates generated")


print("\nTemplate Distribution:")

distribution = Counter(
    candidate.template_id
    for candidate in candidates
)

for template_id, count in sorted(distribution.items()):

    print(template_id, ":", count)


print("\nFamily Distribution:")

family_distribution = Counter(
    family.value
    for candidate in candidates
    for family in candidate.applicable_families
)

for family, count in sorted(family_distribution.items()):

    print(family, ":", count)