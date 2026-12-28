"""Compare study results with independently specified manuscript values."""

from ..patterns import FAMILY_NAMES
from .results import DEFINITIONS, WITNESS_IDS


def completed_return_counts(result, horizon):
    durations = result["completed_return_durations"]
    return sum(n for gap, n in durations.items() if int(gap) <= horizon), sum(durations.values())


def verify(result):
    mismatches = []

    def check(label, actual, expected):
        if actual != expected:
            mismatches.append(f"{label}: expected {expected!r}, got {actual!r}")

    def percentages(counts, denominator, digits=2):
        return tuple(round(100 * n / denominator, digits) for n in counts)

    def series(row, keys):
        return tuple(row[key] for key in keys)

    construction = result["construction"]
    check("cube size", series(construction, ("cases", "observations")), (1667988, 40031712))
    check(
        "observed classes",
        construction["observed_state_codes"],
        [i for i in range(1, 18) if i != 2],
    )
    check("study years", construction["years"], list(range(2001, 2025)))
    check("spell state-year pairs", result["spells"]["matching_state_year_pairs"], 4456464)

    for name, expected in zip(
        DEFINITIONS,
        (
            (4456464, 736689, 59898, 75.38),
            (3110445, 651404, 12493, 54.61),
            (3060918, 421780, 4798, 75.29),
            (2392060, 354070, 1103, 55.43),
        ),
        strict=True,
    ):
        row = result["definitions"][name]
        check(
            name,
            (
                *series(row, ("events", "changing_cases", "changing_variants")),
                round(100 * row["recurrent_share"], 2),
            ),
            expected,
        )

    structure = result["structure"]
    for key, counts in {
        "D1": (931299, 159913, 21480, 546203, 9093),
        "D2": (1016584, 254890, 40803, 342967, 12744),
        "G1": (1246208, 99021, 5200, 316736, 823),
        "G2": (1313918, 150630, 7195, 195391, 854),
    }.items():
        check(f"{key} case counts", series(structure["cases_by_family"][key], FAMILY_NAMES), counts)
    check("D1 immediate to D2 delayed-only", structure["immediate_to_delayed_only"], 10444)
    check("Delayed-only under both D1 and D2", structure["remained_delayed_only"], 2300)

    maps = result["maps"]
    changes = maps["annual_changes"]
    for name in ("detailed_p1", "family_p1"):
        key = DEFINITIONS[name][0]
        events = result["definitions"][name]["events"]
        check(
            f"{key} changes plus initial entries", sum(changes[key]) + construction["cases"], events
        )
    detailed = changes["D1"]
    check("Annual D1 change range", (min(detailed), max(detailed)), (90489, 272065))
    check("First two intervals", sorted(detailed, reverse=True)[:2], detailed[:2])
    check("Grouped changes", all(g < d for d, g in zip(detailed, changes["G1"], strict=True)), True)
    check(
        "Grid coverage",
        series(maps, ("squares", "shown_squares", "shown_cells")),
        (3862, 3706, 1661807),
    )
    for name, (key, *_) in DEFINITIONS.items():
        check(
            f"{key} recurrent cells across all squares",
            maps["recurrent_cells"][key],
            result["definitions"][name]["recurrent_cases"],
        )
    check(
        "Squares with lower recurrence after grouping",
        maps["lower_share_after_grouping"],
        {"p1": 3664, "p2": 3640},
    )
    check("Detailed-only to constant", maps["detailed_only_to_constant"], 211513)
    check(
        "Local D1-only shares",
        [round(x, 1) for x in maps["detailed_only_percentiles_10_90"]],
        [3.9, 24.4],
    )

    d1 = result["definitions"]["detailed_p1"]
    check(
        "D1 constant cases and singleton variants",
        series(d1, ("constant_cases", "singleton_variants")),
        (931299, 42348),
    )
    check("D1 top 10 coverage", round(100 * d1["top10_share"], 2), 17.79)
    check("most frequent D1 variant", d1["top_variants"][0], {"trace": [10, 12], "cases": 30279})

    compression = result["transition_compression"]
    check(
        "transition count summaries",
        series(compression, ("summaries", "ambiguous_summaries", "ambiguous_cases")),
        (44372, 8659, 103405),
    )
    check(
        "transition summaries' witnesses",
        [r["cases"] for r in compression["witnesses"]],
        [304, 162],
    )
    check(
        "annual pixel counts",
        result["pixel_counts"],
        {
            "recurrent": 555296,
            "three_incidents_three_states": 32975,
            "immediate": 28191,
            "delayed": 4784,
        },
    )

    check(
        "D1 structural families",
        structure["families"],
        {
            "constant": 931299,
            "single_change": 159913,
            "nonrecurrent_multi_change": 21480,
            "immediate_return": 546203,
            "delayed_only": 9093,
        },
    )
    check("shape 1-2-1", structure["shapes"]["1-2-1"], {"cases": 113982, "variants": 73})
    check("shape 1-2-1-2", structure["shapes"]["1-2-1-2"], {"cases": 66346, "variants": 68})
    for code, expected in {
        "5": (365715, 197800, 53.04, 13.17),
        "9": (479216, 401684, 24.76, 10.24),
        "10": (351627, 327264, 14.15, 7.76),
        "12": (702095, 271665, 69.40, 20.92),
        "13": (121463, 878, 100.00, 100.00),
        "17": (13490, 423, 98.08, 38.77),
    }.items():
        role = structure["state_roles"][code]
        n, changing = series(role, ("containing", "changing_containing"))
        check(
            f"state role {code}",
            (
                n,
                changing,
                *percentages([role["endpoint"]], n),
                *percentages([role["changing_endpoint"]], changing),
            ),
            expected,
        )

    within, completed = completed_return_counts(result, 5)
    check("completed returns", completed, 1560015)
    if completed:
        cumulative = [completed_return_counts(result, h)[0] for h in (1, 2, 3, 5)]
        check(
            "section 5.4 completed returns through three intervals",
            percentages(cumulative[:3], completed),
            (42.46, 61.48, 72.21),
        )
        check(
            "Figure 4 completed returns",
            percentages(cumulative, completed, 1),
            (42.5, 61.5, 72.2, 83.9),
        )
        check("completed returns within five intervals", within, 1309364)
        check(
            "five-interval completed return percentage", round(100 * within / completed, 2), 83.93
        )
    figure_returns = []
    for h, expected in {
        "1": (2681721, 728861, 24.70, 6.75, 68.55),
        "2": (2563977, 718708, 36.35, 10.08, 53.57),
        "3": (2436711, 703123, 42.88, 12.30, 44.81),
        "5": (2224392, 682381, 50.57, 15.19, 34.23),
    }.items():
        counts = result["next_change_horizons"][h]
        n, cases = series(counts, ("eligible", "contributing_cases"))
        check(
            f"entry continuation at {h}",
            (
                n,
                cases,
                *percentages(
                    series(counts, ("return", "onward", "no_next")),
                    n,
                ),
            ),
            expected,
        )
        figure_returns.append(round(100 * counts["return"] / n, 1))
    check("Figure 4 eligible entries", figure_returns, [24.7, 36.3, 42.9, 50.6])
    pairs = result["top_six_pairs_h5"]
    check("Figure 5 pair count", len(pairs), 6)
    for row, expected in zip(
        pairs,
        (
            (9, 10, 174975, 59, 12, 28),
            (10, 9, 186077, 51, 10, 38),
            (10, 12, 199255, 51, None, 41),
            (12, 10, 152683, 53, 16, 31),
            (14, 12, 134080, 50, 9, 41),
            (8, 9, 124503, 52, 13, 35),
        ),
    ):
        outcomes = [row.get(k, 0) for k in ("return", "onward", "no_next")]
        eligible = sum(outcomes)
        pair = row["from"], row["to"]
        check("Figure 5 pair and eligible entries", (*pair, eligible), expected[:3])
        if eligible:
            for key, actual, printed in zip(
                ("return", "onward", "no next"), percentages(outcomes, eligible, 0), expected[3:]
            ):
                if printed is not None:
                    check(f"Figure 5 {pair} {key}", actual, printed)
            if pair in {(9, 10), (10, 9)}:
                check(
                    f"section 5.4 {pair}",
                    round(100 * outcomes[0] / eligible, 2),
                    59.33 if pair == (9, 10) else 51.47,
                )

    overlap = result["recurrence_membership"]["family_p1"]
    for name, expected in zip(list(DEFINITIONS)[1:], (0.641, 0.563, 0.350), strict=True):
        check(
            f"Figure 6 D1 vs {name}",
            round(result["recurrence_membership"][name]["jaccard"], 3),
            expected,
        )
    check(
        "D1 and G1 recurrent overlap",
        series(overlap, ("both", "detailed_p1_only", "alternative_only")),
        (314273, 241023, 3286),
    )
    check(
        "D1 delayed-only cases with an immediate return under D2",
        result["recurrence_membership"]["detailed_p2"].get("delayed_only_to_immediate"),
        3832,
    )
    split = result["residual_split"]
    check("residual split", split["restored_events"], 63)
    restored = {(r["from"], r["to"]): r["entries"] for r in split["directed_changes"]}
    check("Barren and Snow/Ice changes", restored.get((15, 16), 0) + restored.get((16, 15), 0), 61)
    check("Barren to Urban changes", restored.get((16, 13), 0), 2)
    check("Urban and Snow/Ice changes", restored.get((13, 15), 0) + restored.get((15, 13), 0), 0)

    witnesses = result["witnesses"]
    check(
        "running example D1 trace",
        witnesses[WITNESS_IDS[0]]["definitions"]["detailed_p1"],
        [[2001, 12], [2002, 10], [2008, 11], [2018, 17], [2019, 11], [2023, 17]],
    )
    for index, name, expected in (
        (0, "detailed_p2", [12, 10, 11, 17]),
        (1, "detailed_p1", [5, 9, 1]),
        (1, "family_p1", [1, 2, 1]),
        (2, "detailed_p1", [9, 10, 11, 9]),
        (2, "detailed_p2", [9, 10, 9]),
    ):
        trace = witnesses[WITNESS_IDS[index]]["definitions"][name]
        check(f"witness {WITNESS_IDS[index]} {name}", [state for _, state in trace], expected)
    return mismatches
