import numpy as np

from eo2events import Cube, analyze, compile_log
from eo2events.study.codes import LAND_COVER
from eo2events.study.quality import analyze_quality, case_history


def test_quality_admission_preserves_accepted_traces_and_uses_eligible_entries():
    states = np.array(
        [
            [17, 11, 17, 17, 17, 17, 17, 17],
            [17, 11, 17, 17, 17, 17, 17, 17],
            [17, 17, 17, 17, 17, 17, 17, 17],
            [17, 11, 11, 12, 12, 12, 12, 12],
            [17, 17, 17, 17, 17, 17, 11, 17],
            [17, 11, 11, 11, 11, 11, 11, 11],
            [17, 13, 13, 13, 13, 13, 13, 13],
            [13, 13, 13, 13, 13, 13, 13, 13],
        ],
        dtype=np.uint8,
    )
    quality = np.zeros_like(states)
    quality[0, 6] = 5
    quality[2, 0] = 3
    quality[4, :] = 2
    quality[5, 0] = 5
    quality[6, 1] = 9
    cube = Cube(
        [f"modis_r{i:05d}_c00000" for i in range(len(states))], np.arange(2001, 2009), states
    )
    summary, entries = analyze_quality(cube, quality, analyze(compile_log(cube, labels=LAND_COVER)))
    baseline = summary["policies"]["all_observed"]
    uncertain = summary["policies"]["exclude_uncertain_backfilled"]
    direct = summary["policies"]["direct_classification_only"]
    assert (baseline["cases"], baseline["events"], baseline["changing_variants"]) == (8, 18, 4)
    assert (uncertain["cases"], uncertain["events"], uncertain["changing_variants"]) == (7, 17, 4)
    assert (direct["cases"], direct["events"], direct["changing_variants"]) == (4, 10, 2)
    assert (baseline["shape_121_cases"], direct["shape_121_cases"]) == (3, 2)
    assert baseline["shape_121_variants"] == direct["shape_121_variants"] == 1
    assert (baseline["recurrent_cases"], direct["recurrent_cases"]) == (3, 2)
    assert baseline["continuation"]["eligible_episodes"] == 7
    assert direct["continuation"]["eligible_episodes"] == 3
    assert baseline["endpoints"]["urban"]["endpoint_cases"] == 1
    assert direct["endpoints"]["urban"]["changing_containing_cases"] == 0
    assert direct["endpoints"]["urban"]["endpoint_share"] is None
    assert summary["qc9_observations_by_state"] == {"Urban and Built-up Lands": 1}

    lost = summary["direct_only_exclusions"]
    assert lost["constant_cases"] == 1
    assert lost["lost_changing_variants_with_water"] == 2
    water = lost["water_to_wetlands"]
    assert (
        water["eligible_episodes"],
        water["returns"],
        water["onward"],
        water["no_next_within_horizon"],
    ) == (2, 1, 0, 1)
    assert entries["outcome"].tolist() == [
        "return",
        "return",
        "onward",
        "no next change within horizon",
    ]
    assert entries["direct_classification_only"].tolist() == [False, True, True, False]
    assert set(entries["entry_year"]) == {2002}

    history = case_history(cube, quality, "modis_r00000_c00000")
    assert history.loc[history["year"] == 2002, "qc"].item() == 0
    assert history.loc[history["year"] == 2007, "qc"].item() == 5
