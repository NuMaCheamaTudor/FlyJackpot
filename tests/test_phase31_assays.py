"""Frozen odor inputs are reproducible and paired controls differ only as planned."""

import json

from src.circuits import sha
from src.phase31.assay_plan import AUDIT, END, PLAN, START, event_hash, pulses_for


def test_odor_fixture_and_identity_shuffle_preserve_timing_and_side():
    plan = json.loads(PLAN.read_text())
    fixture = json.loads((AUDIT / "odor_replay.json").read_text())
    cases = {case["name"]: case for case in plan["cases"]}
    seed = fixture["seed"]
    base = pulses_for(plan, cases[fixture["case"]], seed)
    shuffle = pulses_for(plan, cases[fixture["case"] + "_identity_shuffle"], seed)
    assert fixture["protocol_sha256"] == sha(PLAN)
    assert fixture["pulse_hash"] == event_hash(base)
    assert [[t, str(root)] for t, root in base] == fixture["pulses"]
    assert [t for t, _ in base] == [t for t, _ in shuffle]
    assert len(set(base)) == len(set(shuffle)) == len(base)
    assert set(root for _, root in base).isdisjoint(root for _, root in shuffle)
    assert all(START <= t < END for t, _ in base)
    catalog = plan["target_catalogue"]
    assert all(catalog[str(source)]["side"] == catalog[str(decoy)]["side"]
               for source, decoy in plan["shuffle_id_map"].items())


def test_unilateral_and_apl_controls_reuse_intact_pulses():
    plan = json.loads(PLAN.read_text())
    cases = {case["name"]: case for case in plan["cases"]}
    for seed in plan["splits"]["heldout"]:
        left = pulses_for(plan, cases["DM1_left_50"], seed)
        right = pulses_for(plan, cases["DM1_right_50"], seed)
        bilateral = pulses_for(plan, cases["DM1_bilateral_50"], seed)
        assert left and right
        assert sorted(left + right) == bilateral
        for odor in ("ethyl_propionate", "2_3_butanedione"):
            assert pulses_for(plan, cases[odor], seed) == pulses_for(plan, cases[odor + "_APL_off"], seed)
    assert set(plan["splits"]["calibration"]).isdisjoint(plan["splits"]["heldout"])
