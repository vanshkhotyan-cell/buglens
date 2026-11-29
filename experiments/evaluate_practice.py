"""Reproducible full-prefix exclusion stress test of the provisional provider."""

from random import Random

from buglens.pedagogy.practice_provider import select_item
from buglens.pedagogy.remediation import FAMILIES


def main():
    print(
        "family requests dynamic invalid duplicate_candidates unique issued_duplicates fallback unavailable"
    )
    for index, family in enumerate(FAMILIES):
        rng = Random(8100 + index)
        seen = set()
        dynamic = invalid = duplicates = repeats = fallback = unavailable = 0
        for _ in range(100):
            result = select_item(family, seen, rng)
            invalid += result.rejected
            duplicates += result.duplicates
            item = result.item
            if item is None:
                unavailable += 1
                continue
            repeats += item.fingerprint in seen
            seen.add(item.fingerprint)
            if item.source == "Verified authored fallback":
                fallback += 1
            else:
                dynamic += 1
        print(
            family.id, 100, dynamic, invalid, duplicates, len(seen), repeats, fallback, unavailable
        )


if __name__ == "__main__":
    main()
