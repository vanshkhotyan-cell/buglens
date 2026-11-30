from random import Random

import pytest

from buglens.pedagogy.adaptive_policy import BANDS, IDS, band_for, recommend
from buglens.pedagogy.practice_provider import issue_item
from buglens.pedagogy.remediation import FAMILIES


def observation(evidence):
    return {"kind": "practice", "family": IDS[1], "evidence": evidence}


def test_difficulty_replays_only_verified_evidence():
    correct, error, other = map(observation, ("correct", "bug", "other"))
    assert band_for([correct, other, correct], IDS[1]) == "foundation"
    assert band_for([correct, other, correct, correct], IDS[1]) == "intermediate"
    assert band_for([correct] * 6, IDS[1]) == "advanced"
    assert band_for([error, other, error] + [correct] * 6, IDS[1]) == "intermediate"


def test_review_reinforcement_and_rotation():
    events = [observation("other"), observation("bug")]
    served = []
    assert recommend(events, {}, [IDS[2]]).activity == "review"
    assert recommend(events, {}).family == IDS[1]
    for _ in range(30):
        served.insert(0, recommend(events, {}, served=served).family)
    assert all(set(served[i : i + 13]) == set(IDS) for i in range(18))


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("band", BANDS)
def test_each_band_generates_distinct_verified_items(family, band):
    rng, history = Random(19), {}
    items = [issue_item(family, set(), rng, guest_history=history, band=band) for _ in range(3)]
    assert len({item.fingerprint for item in items}) == 3
    assert all(item.example.value != item.example.wrong_value for item in items)
