"""Reproduce the counts, case examples and sensitivities in Sections 3 and 5."""

from collections import Counter, defaultdict
from itertools import pairwise
from pathlib import Path

import numpy as np
import pandas as pd

from .. import analyze, compile_log
from .codes import FAMILY_BY_CODE, FAMILY_LABELS, LAND_COVER
from .comparisons import family_tables
from .quality import PAPER_CASE, analyze_quality, case_history, pattern_support, quality_table

DEFINITIONS = {
    "detailed_p1": ("D1", None, LAND_COVER, 1),
    "detailed_p2": ("D2", None, LAND_COVER, 2),
    "family_p1": ("G1", FAMILY_BY_CODE, FAMILY_LABELS, 1),
    "family_p2": ("G2", FAMILY_BY_CODE, FAMILY_LABELS, 2),
}
WITNESS_IDS = (PAPER_CASE, "modis_r08436_c44436", "modis_r08394_c44353")


def summarize(analysis):
    variants = analysis.variants
    changing = variants[variants.events > 1].sort_values("cases", ascending=False, kind="stable")
    cases = len(analysis.log.cube.states)
    n = int(changing.cases.sum())
    recurrent = int(analysis.recurrent.sum())
    return {
        "cases": cases,
        "events": analysis.log.n_events,
        "changing_cases": n,
        "constant_cases": cases - n,
        "changing_variants": len(changing),
        "recurrent_cases": recurrent,
        "recurrent_share": recurrent / n,
        "singleton_variants": int((changing.cases == 1).sum()),
        "top10_share": int(changing.cases.head(10).sum()) / n,
        "top_variants": [
            {"trace": list(map(int, r.codes.split("-"))), "cases": r.cases}
            for r in changing.head(10).itertuples()
        ],
        "variant_concentration": (changing.cases.cumsum() / n).tolist(),
    }


def transition_compression(variants):
    """Collapse each ordered variant to its endpoints and directed edge counts."""
    signatures = defaultdict(list)
    cases = {}
    for row in variants.itertuples():
        trace = tuple(map(int, row.codes.split("-")))
        if len(trace) > 1:
            signature = (trace[0], trace[-1], tuple(sorted(Counter(pairwise(trace)).items())))
            signatures[signature].append(row.cases)
            cases[trace] = row.cases
    ambiguous = [sum(counts) for counts in signatures.values() if len(counts) > 1]
    examples = [(9, 10, 12, 10, 9, 10), (9, 10, 9, 10, 12, 10)]
    return {
        "summaries": len(signatures),
        "ambiguous_summaries": len(ambiguous),
        "ambiguous_cases": sum(ambiguous),
        "witnesses": [{"trace": list(t), "cases": cases.get(t, 0)} for t in examples],
    }


def pixel_counts(states, baseline):
    """Recover recurrence from independently counted annual incidents and states."""
    changes = np.count_nonzero(states[:, 1:] != states[:, :-1], axis=1)
    ordered = np.sort(states, axis=1)
    distinct = 1 + np.count_nonzero(ordered[:, 1:] != ordered[:, :-1], axis=1)
    recurrent = (changes + 1) > distinct
    if not np.array_equal(recurrent, baseline.recurrent):
        raise ValueError("Incidents/States and event recurrence differ")
    subset = (changes == 3) & (distinct == 3)
    families = baseline.index.case_family
    return {
        "recurrent": int(recurrent.sum()),
        "three_incidents_three_states": int(subset.sum()),
        "immediate": int((subset & (families == 3)).sum()),
        "delayed": int((subset & (families == 4)).sum()),
    }


def structural_views(baseline, tables):
    families = baseline.families()
    families.to_csv(tables / "05_families.csv", index=False)
    roles = baseline.roles()
    roles.to_csv(tables / "06_state_roles.csv", index=False)
    shapes = baseline.variants.groupby("shape").agg(
        cases=("cases", "sum"), variants=("cases", "size")
    )
    shapes.to_csv(tables / "shapes.csv")
    keys = [
        "constant",
        "single_change",
        "nonrecurrent_multi_change",
        "immediate_return",
        "delayed_only",
    ]
    return {
        "families": dict(zip(keys, families.cases.tolist(), strict=True)),
        "shapes": shapes.to_dict("index"),
        "state_roles": {
            str(r.code): {
                "containing": r.containing_cases,
                "changing_containing": r.changing_containing_cases,
                "endpoint": r.single_endpoint_all,
                "changing_endpoint": r.single_endpoint_changing,
            }
            for r in roles.itertuples()
        },
    }


def next_change(baseline, tables):
    rows = [baseline.horizon(h) for h in (1, 2, 3, 5)]
    pd.DataFrame(rows).to_csv(tables / "07_next_change.csv", index=False)
    dist = baseline.completed_returns()
    dist.to_csv(tables / "completed_returns.csv", index=False)
    ep = baseline.episodes
    pairs, counts = np.unique(
        ep["from_code"].astype("int32") * 256 + ep["to_code"], return_counts=True
    )
    top = []
    for i in np.argsort(-counts)[:6]:
        a, b = divmod(int(pairs[i]), 256)
        row = baseline.horizon(5, (a, b))
        top.append(
            {
                "from": a,
                "to": b,
                "all_entries": int(counts[i]),
                "return": row["returns"],
                "onward": row["onward"],
                "no_next": row["no_next_within_horizon"],
            }
        )
    pd.DataFrame(top).to_csv(tables / "pair_continuation.csv", index=False)
    return {
        "completed_return_durations": {
            str(r.duration): r.completed_returns for r in dist.itertuples()
        },
        "next_change_horizons": {
            str(r["horizon"]): {
                "eligible": r["eligible_episodes"],
                "contributing_cases": r["contributing_cases"],
                "return": r["returns"],
                "onward": r["onward"],
                "no_next": r["no_next_within_horizon"],
            }
            for r in rows
        },
        "top_six_pairs_h5": top,
    }


def membership(left, right):
    shared = int((left & right).sum())
    union = int((left | right).sum())
    return {
        "both": shared,
        "detailed_p1_only": int(left.sum()) - shared,
        "alternative_only": int(right.sum()) - shared,
        "neither": len(left) - union,
        "jaccard": shared / union if union else None,
    }


def residual_split(states):
    """The transitions suppressed only by grouping the three residual classes."""
    a, b = states[:, :-1], states[:, 1:]
    residual = np.isin(states, [13, 15, 16])
    changed = residual[:, :-1] & residual[:, 1:] & (a != b)
    pairs = Counter(zip(a[changed].tolist(), b[changed].tolist()))
    return {
        "restored_events": pairs.total(),
        "directed_changes": [
            {"from": i, "to": j, "entries": n} for (i, j), n in sorted(pairs.items())
        ],
    }


def examples(cube):
    """Use grid coordinates and years to recover the 7 by 7 map in Figure 1."""
    ids = pd.Index(cube.case_ids)
    neighbors = [f"modis_r{r:05d}_c{c:05d}" for r in range(8674, 8681) for c in range(45018, 45025)]
    indices = ids.get_indexer(neighbors)
    if -1 in indices or not set(WITNESS_IDS).issubset(ids):
        raise ValueError("The study example cells are missing. Check area boundaries and grid.")
    result = {
        k: {"annual_states": cube.states[ids.get_loc(k)].tolist(), "definitions": {}}
        for k in WITNESS_IDS
    }
    mask = (cube.years >= 2017) & (cube.years <= 2020)
    result[PAPER_CASE]["neighborhood_2017_2020"] = (
        cube.states[indices][:, mask].reshape(7, 7, 4).tolist()
    )
    return result


def save_log(log, index, path):
    """Store all events in row order, indexed by counts, and link each case to its variant."""
    mask = log.event_years > 0
    np.savez_compressed(
        path,
        case_ids=log.cube.case_ids.astype("S19"),
        counts=log.event_counts,
        event_states=log.event_states[mask],
        event_years=log.event_years[mask],
        variant_ids=index.inverse,
        recurrent=index.case_family >= 3,
    )


def compute(cube, quality, output: Path, *, csv_logs=False):
    """Write all analytical tables. Table 3 in the paper is a conceptual framework."""
    tables, logs = output / "tables", output / "logs"
    for folder in (tables, logs):
        folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(
        [
            {
                "code": c,
                "state": s,
                "group_code": FAMILY_BY_CODE[c],
                "group": FAMILY_LABELS[FAMILY_BY_CODE[c]],
            }
            for c, s in LAND_COVER.items()
        ]
    ).to_csv(tables / "01_mapping.csv", index=False)
    result = {
        "construction": {
            "cases": len(cube.states),
            "years": cube.years.tolist(),
            "observations": cube.states.size,
            "observed_state_codes": np.unique(cube.states).tolist(),
        },
        "definitions": {},
        "witnesses": examples(cube),
        "recurrence_membership": {},
        "validated_events": {},
    }
    summary_rows = []
    families = {}
    for name, (short, mapping, labels, persistence) in DEFINITIONS.items():
        print(f"Compiling and validating {short}", flush=True)
        log = compile_log(cube, persistence=persistence, mapping=mapping, labels=labels)
        result["validated_events"][short] = log.validate()
        report = analyze(log)
        families[short] = report.index.case_family
        save_log(log, report.index, logs / f"{short}.npz")
        if csv_logs:
            log.to_csv(logs / f"{short}.csv")
        report.variants.to_csv(tables / f"variants_{short}.csv", index=False)
        row = result["definitions"][name] = summarize(report)
        summary_rows.append(
            dict(definition=short, **{k: v for k, v in row.items() if not isinstance(v, list)})
        )
        for key in WITNESS_IDS:
            result["witnesses"][key]["definitions"][name] = [list(t) for t in log.trace(key)]
        if short == "D1":
            base = report.recurrent
            result["spells"] = {"matching_state_year_pairs": result["validated_events"]["D1"]}
            result["pixel_counts"] = pixel_counts(cube.states, report)
            result["transition_compression"] = transition_compression(report.variants)
            result["structure"] = structural_views(report, tables)
            result.update(next_change(report, tables))
            result["residual_split"] = residual_split(cube.states)
            print("Measuring whole-case quality sensitivity", flush=True)
            quality_result, entries = analyze_quality(cube, quality, report)
            history = case_history(cube, quality)
            annual = history.copy()
            annual["entry_year"] = (
                annual.year.where(annual.state_code.ne(annual.state_code.shift()))
                .ffill()
                .astype(int)
            )
            annual.groupby("entry_year", as_index=False).agg(
                end_year=("year", "last"),
                case_id=("case_id", "first"),
                code=("state_code", "first"),
                activity=("state", "first"),
            ).to_csv(tables / "02_example.csv", index=False)
            history.to_csv(tables / "quality_case.csv", index=False)
            quality_table(quality_result).to_csv(tables / "08_quality.csv", index=False)
            entries.to_csv(tables / "water_wetlands_entries.csv", index=False)
            pattern_support(quality_result).to_csv(tables / "quality_support.csv", index=False)
        else:
            result["recurrence_membership"][name] = membership(base, report.recurrent)
        del report, log
    comparison = family_tables(families, tables)
    result["recurrence_membership"]["detailed_p2"]["delayed_only_to_immediate"] = comparison.pop(
        "delayed_only_to_immediate"
    )
    result["structure"].update(comparison)
    pd.DataFrame(summary_rows).to_csv(tables / "04_definitions.csv", index=False)
    overlaps = pd.DataFrame.from_dict(result["recurrence_membership"], orient="index")
    overlaps.astype({"delayed_only_to_immediate": "Int64"}).to_csv(
        tables / "membership.csv", index_label="alternative"
    )
    return result, quality_result, history, families
