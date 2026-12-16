"""Whole-case quality sensitivity analysis and verification for the study."""

from pathlib import Path

import numpy as np
import pandas as pd

from ..patterns import state_roles
from ..timing import fixed_horizon
from .codes import LAND_COVER
from .contracts import QualityPolicy

ALL_OBSERVED_QUALITY = QualityPolicy("all_observed", tuple(range(10)))
DIRECT_CLASSIFICATION_ONLY = QualityPolicy("direct_classification_only", (0, 2))
EXCLUDE_UNCERTAIN_BACKFILLED = QualityPolicy("exclude_uncertain_backfilled", (0, 2, 4, 5, 6, 7, 9))

URBAN, WATER, WETLANDS = 13, 17, 11
HORIZON = 5
PAPER_CASE = "modis_r08677_c45021"
EXCLUDE_UNCERTAIN_AND_QC5 = QualityPolicy(
    name="exclude_uncertain_backfilled_and_qc5",
    accepted_codes=tuple(code for code in EXCLUDE_UNCERTAIN_BACKFILLED.accepted_codes if code != 5),
    description="Exclude QC 5 in addition to the unclassified and backfilled codes.",
)
TABLE_POLICIES = (
    ALL_OBSERVED_QUALITY,
    EXCLUDE_UNCERTAIN_BACKFILLED,
    DIRECT_CLASSIFICATION_ONLY,
)
POLICY_LABELS = {
    ALL_OBSERVED_QUALITY.name: "All observed",
    EXCLUDE_UNCERTAIN_BACKFILLED.name: "Exclude 1, 3, 8",
    DIRECT_CLASSIFICATION_ONLY.name: "Admit 0, 2",
    EXCLUDE_UNCERTAIN_AND_QC5.name: "Exclude 1, 3, 5, 8",
}
OUTCOME_LABELS = np.array(["no next change within horizon", "return", "onward"])


def fraction(numerator: int, denominator: int) -> float | None:
    return numerator / denominator if denominator else None


def serializable_horizon(episodes: dict, mask: np.ndarray) -> dict:
    summary = fixed_horizon(episodes, HORIZON, mask)
    for key in ("return_share", "onward_share", "no_next_share"):
        if not summary["eligible_episodes"]:
            summary[key] = None
    return summary


def analyze_quality(cube, quality, baseline) -> tuple[dict, pd.DataFrame]:
    """Reuse the validated detailed log, retaining each case's original episodes."""
    log = baseline.log
    variant_index = baseline.index
    variants = variant_index.table
    episodes = baseline.episodes
    episode_cases = episodes["case_index"]
    water_to_wetlands = (episodes["from_code"] == WATER) & (episodes["to_code"] == WETLANDS)
    eligible_pair = water_to_wetlands & (episodes["followup"] >= HORIZON)
    changing_variant = variants["events"] > 1
    shape_121 = variants["shape"] == "1-2-1"
    masks = {}
    supports = {}
    summaries = {}

    for policy in (*TABLE_POLICIES, EXCLUDE_UNCERTAIN_AND_QC5):
        keep = policy.case_mask(quality)
        masks[policy.name] = keep
        episode_keep = keep[episode_cases]
        support = np.bincount(variant_index.inverse[keep], minlength=len(variants))
        supports[policy.name] = support
        active = variants.assign(cases=support).loc[support > 0]
        roles = state_roles(active, LAND_COVER).set_index("code")
        changing = int(support[changing_variant].sum())
        recurrent = int(support[variants["family_id"] >= 3].sum())
        summaries[policy.name] = {
            "accepted_qc_codes": list(policy.accepted_codes),
            "cases": int(keep.sum()),
            "changing_cases": changing,
            "events": int(log.event_counts[keep].sum(dtype=np.int64)),
            "changing_variants": int(np.count_nonzero(support[changing_variant])),
            "shape_121_cases": int(support[shape_121].sum()),
            "shape_121_variants": int(np.count_nonzero(support[shape_121])),
            "recurrent_cases": recurrent,
            "recurrent_share_changing": fraction(recurrent, changing),
            "continuation": serializable_horizon(episodes, episode_keep),
            "water_to_wetlands": serializable_horizon(episodes, episode_keep & water_to_wetlands),
            "endpoints": {
                key: {
                    "changing_containing_cases": int(roles.at[code, "changing_containing_cases"]),
                    "endpoint_cases": int(roles.at[code, "single_endpoint_changing"]),
                    "endpoint_share": fraction(
                        int(roles.at[code, "single_endpoint_changing"]),
                        int(roles.at[code, "changing_containing_cases"]),
                    ),
                }
                for key, code in (("urban", URBAN), ("water", WATER))
            },
        }

    all_observed = summaries[ALL_OBSERVED_QUALITY.name]
    direct = summaries[DIRECT_CLASSIFICATION_ONLY.name]
    qc5 = summaries[EXCLUDE_UNCERTAIN_AND_QC5.name]
    lost_variants = variants.loc[
        changing_variant & (supports[DIRECT_CLASSIFICATION_ONLY.name] == 0)
    ]
    lost_cases = ~masks[DIRECT_CLASSIFICATION_ONLY.name]
    removed_water_entries = serializable_horizon(
        episodes, lost_cases[episode_cases] & water_to_wetlands
    )
    qc9_states, qc9_counts = np.unique(cube.states[quality == 9], return_counts=True)
    summary = {
        "definition": "detailed_p1",
        "years": cube.years.astype(int).tolist(),
        "policies": summaries,
        "direct_only_exclusions": {
            "cases": int(lost_cases.sum()),
            "constant_cases": int(np.count_nonzero(lost_cases & (log.event_counts == 1))),
            "share_of_all_cases": fraction(int(lost_cases.sum()), all_observed["cases"]),
            "lost_changing_variants": len(lost_variants),
            "lost_changing_variants_with_water": int(
                np.count_nonzero(np.any(variant_index.states[lost_variants.index] == WATER, axis=1))
            ),
            "cases_supporting_lost_changing_variants": int(lost_variants["cases"].sum()),
            "water_to_wetlands": removed_water_entries,
            "water_endpoint_cases": (
                all_observed["endpoints"]["water"]["endpoint_cases"]
                - direct["endpoints"]["water"]["endpoint_cases"]
            ),
            "changing_water_cases": (
                all_observed["endpoints"]["water"]["changing_containing_cases"]
                - direct["endpoints"]["water"]["changing_containing_cases"]
            ),
        },
        "exclude_uncertain_backfilled_losses": [
            {
                "variant": row.sequence,
                "cases": int(count),
            }
            for row, count in zip(
                variants.itertuples(),
                supports[ALL_OBSERVED_QUALITY.name] - supports[EXCLUDE_UNCERTAIN_BACKFILLED.name],
            )
            if count
        ],
        "qc5_sensitivity": {
            "water_endpoint_share_matches_direct": (
                qc5["endpoints"]["water"]["endpoint_share"]
                == direct["endpoints"]["water"]["endpoint_share"]
            ),
            "water_return_share_matches_direct": (
                qc5["water_to_wetlands"]["return_share"]
                == direct["water_to_wetlands"]["return_share"]
            ),
        },
        "qc9_observations_by_state": {
            LAND_COVER[int(state)]: int(count) for state, count in zip(qc9_states, qc9_counts)
        },
    }
    pair_cases = episode_cases[eligible_pair]
    outcomes = np.where(
        episodes["duration"][eligible_pair] <= HORIZON,
        episodes["outcome"][eligible_pair],
        0,
    )
    pair_entries = pd.DataFrame(
        {
            "case_id": cube.case_ids[pair_cases],
            "entry_year": episodes["entry_year"][eligible_pair],
            "outcome": OUTCOME_LABELS[outcomes],
            **{name: keep[pair_cases] for name, keep in masks.items()},
        }
    )
    return summary, pair_entries


def quality_differences(summary: dict, history: pd.DataFrame) -> list[str]:
    """Report differences from the numerical values reported in the study."""
    differences = []

    def check(label, actual, expected):
        if actual != expected:
            differences.append(f"{label}: expected {expected!r}, obtained {actual!r}")

    def check_values(label, actual, expected):
        for key, value in expected.items():
            check(f"{label} / {key}", actual[key], value)

    def percent(value):
        return None if value is None else round(value * 100, 2)

    all_observed = summary["policies"][ALL_OBSERVED_QUALITY.name]
    exclusion = summary["policies"][EXCLUDE_UNCERTAIN_BACKFILLED.name]
    direct = summary["policies"][DIRECT_CLASSIFICATION_ONLY.name]
    check("study years", summary["years"], list(range(2001, 2025)))
    for result, label, expected, eligible, return_pct, recurrence_pct in (
        (
            all_observed,
            "all observed",
            (1667988, 736689, 4456464, 59898, 113982, 555296),
            2224392,
            50.57,
            75.38,
        ),
        (
            exclusion,
            "exclude 1, 3, 8",
            (1667981, 736688, 4456456, 59898, 113982, 555296),
            2224391,
            50.57,
            75.38,
        ),
        (
            direct,
            "admit 0, 2",
            (1571162, 735861, 4357444, 59737, 113970, 555018),
            2222480,
            50.59,
            75.42,
        ),
    ):
        fields = (
            "cases",
            "changing_cases",
            "events",
            "changing_variants",
            "shape_121_cases",
            "recurrent_cases",
        )
        check_values(label, result, dict(zip(fields, expected)))
        check(f"{label} / eligible entries", result["continuation"]["eligible_episodes"], eligible)
        check(
            f"{label} / return share (%)",
            percent(result["continuation"]["return_share"]),
            return_pct,
        )
        check(
            f"{label} / recurrent share (%)",
            percent(result["recurrent_share_changing"]),
            recurrence_pct,
        )

    check_values(
        "direct-only exclusions",
        summary["direct_only_exclusions"],
        {
            "cases": 96826,
            "constant_cases": 95998,
            "lost_changing_variants": 161,
            "lost_changing_variants_with_water": 76,
            "cases_supporting_lost_changing_variants": 187,
            "water_endpoint_cases": 74,
            "changing_water_cases": 155,
        },
    )
    check_values(
        "excluded Water to Wetlands entries",
        summary["direct_only_exclusions"]["water_to_wetlands"],
        {
            "eligible_episodes": 65,
            "contributing_cases": 45,
            "returns": 55,
            "onward": 1,
            "no_next_within_horizon": 9,
        },
    )
    excluded = {
        item["variant"]: item["cases"] for item in summary["exclude_uncertain_backfilled_losses"]
    }
    check(
        "excluded variants under QC 1, 3, 8",
        excluded,
        {LAND_COVER[WATER]: 6, f"{LAND_COVER[16]} > {LAND_COVER[WETLANDS]}": 1},
    )
    check("QC 9 states", sorted(summary["qc9_observations_by_state"]), [LAND_COVER[URBAN]])

    for result, label, urban, water_cases, water_endpoints, pair_entries, pair_returns in (
        (all_observed, "all observed", 878, 423, 164, 207, 109),
        (direct, "admit 0, 2", 291, 268, 90, 142, 54),
    ):
        check(f"{label} / variants with shape 1-2-1", result["shape_121_variants"], 73)
        check_values(
            f"{label} / Urban endpoint",
            result["endpoints"]["urban"],
            {
                "changing_containing_cases": urban,
                "endpoint_cases": urban,
            },
        )
        check_values(
            f"{label} / Water endpoint",
            result["endpoints"]["water"],
            {
                "changing_containing_cases": water_cases,
                "endpoint_cases": water_endpoints,
            },
        )
        check_values(
            f"{label} / Water to Wetlands entries",
            result["water_to_wetlands"],
            {
                "eligible_episodes": pair_entries,
                "returns": pair_returns,
            },
        )
    check_values(
        "QC 5 sensitivity",
        summary["qc5_sensitivity"],
        {
            "water_endpoint_share_matches_direct": True,
            "water_return_share_matches_direct": True,
        },
    )
    check("figure case ID", history["case_id"].unique().tolist(), [PAPER_CASE])
    check(
        "figure case state history",
        history["state_code"].tolist(),
        [12] + [10] * 6 + [11] * 10 + [17] + [11] * 4 + [17] * 2,
    )
    check(
        "figure case quality history",
        history["qc"].tolist(),
        [5 if year in {2015, 2016, 2017, 2020, 2021, 2022} else 0 for year in range(2001, 2025)],
    )
    return differences


def quality_table(summary: dict) -> pd.DataFrame:
    rows = []
    for policy in TABLE_POLICIES:
        result = summary["policies"][policy.name]
        rows.append(
            {
                "policy": POLICY_LABELS[policy.name],
                **{
                    key: result[key]
                    for key in (
                        "cases",
                        "changing_cases",
                        "events",
                        "changing_variants",
                        "shape_121_cases",
                        "recurrent_cases",
                        "recurrent_share_changing",
                    )
                },
                "eligible_entries_h5": result["continuation"]["eligible_episodes"],
                "return_share_h5": result["continuation"]["return_share"],
            }
        )
    return pd.DataFrame(rows)


def pattern_support(summary: dict) -> pd.DataFrame:
    rows = []
    for policy in (ALL_OBSERVED_QUALITY, DIRECT_CLASSIFICATION_ONLY):
        result = summary["policies"][policy.name]
        metrics = [
            ("Recurrence", result["recurrent_cases"], result["changing_cases"]),
            (
                "Urban endpoint",
                result["endpoints"]["urban"]["endpoint_cases"],
                result["endpoints"]["urban"]["changing_containing_cases"],
            ),
            (
                "Water endpoint",
                result["endpoints"]["water"]["endpoint_cases"],
                result["endpoints"]["water"]["changing_containing_cases"],
            ),
            (
                "Water to Wetlands return",
                result["water_to_wetlands"]["returns"],
                result["water_to_wetlands"]["eligible_episodes"],
            ),
        ]
        for pattern, numerator, denominator in metrics:
            rows.append(
                {
                    "pattern": pattern,
                    "policy": POLICY_LABELS[policy.name],
                    "numerator": numerator,
                    "denominator": denominator,
                    "share": fraction(numerator, denominator),
                }
            )
    return pd.DataFrame(rows)


def case_history(cube, quality, case_id=PAPER_CASE):
    i = cube.position(case_id)
    return pd.DataFrame(
        {
            "case_id": case_id,
            "year": cube.years,
            "state_code": cube.states[i],
            "state": [LAND_COVER[int(code)] for code in cube.states[i]],
            "qc": quality[i],
        }
    )


def plot_quality_case(history: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    fig, axis = plt.subplots(figsize=(6.3, 2.45), layout="constrained")
    ordered_codes = history["state_code"].unique().tolist()
    levels = {code: i for i, code in enumerate(ordered_codes)}
    positions = history["state_code"].map(levels)
    years = history["year"]
    axis.step(years, positions, where="post", linewidth=1.1, color="#526175")
    for code in sorted(history["qc"].unique()):
        matches = history["qc"] == code
        color, marker = {0: ("#2563aa", "o"), 5: ("#d97729", "s")}.get(code, ("#555555", "D"))
        axis.scatter(
            years[matches],
            positions[matches],
            label=f"QC {code}",
            color=color,
            marker=marker,
            s=22,
            zorder=3,
        )
    transition = (history["state_code"].shift() == WATER) & (history["state_code"] == WETLANDS)
    if transition.any():
        start = int(years[transition].iloc[0]) - 1
        lower = min(levels[WATER], levels[WETLANDS]) - 0.25
        height = abs(levels[WATER] - levels[WETLANDS]) + 0.5
        axis.add_patch(
            Rectangle(
                (start - 0.2, lower),
                1.4,
                height,
                facecolor="#e8eef5",
                edgecolor="#60758c",
                linestyle="--",
                linewidth=0.8,
                zorder=0,
            )
        )
        axis.annotate(
            "Water to Wetlands",
            xy=(start + 0.5, lower),
            xytext=(-32, -15),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=8,
            arrowprops={"arrowstyle": "->", "color": "#60758c", "lw": 0.8},
        )
    labels = {WATER: "Water", WETLANDS: "Wetlands"}
    axis.set(
        yticks=list(levels.values()),
        yticklabels=[labels.get(code, LAND_COVER[code]) for code in ordered_codes],
        xlabel="Product year",
        ylim=(-0.45, len(levels) - 0.2),
    )
    axis.set_xlim(years.iloc[0] - 0.5, years.iloc[-1] + 0.5)
    tick_step = max(1, (len(years) - 1) // 6)
    ticks = sorted({*years.iloc[::tick_step], years.iloc[-1]})
    axis.set_xticks(ticks)
    axis.grid(axis="x", color="#e0e5ea", linewidth=0.7)
    axis.spines[["top", "right"]].set_visible(False)
    axis.legend(loc="upper left", frameon=False, ncol=2, fontsize=8)
    fig.savefig(output)
    plt.close(fig)


def plot_quality_admission(support: pd.DataFrame, output: Path) -> None:
    import matplotlib.pyplot as plt
    from matplotlib.ticker import PercentFormatter

    baseline = support.loc[support["policy"] == "All observed"].set_index("pattern")
    direct = support.loc[support["policy"] == "Admit 0, 2"].set_index("pattern")
    retained = direct["denominator"].divide(baseline["denominator"].replace(0, np.nan))
    labels = [
        "Recurrence",
        "Water endpoint",
        "Urban endpoint",
        "Five-year return after\nWater to Wetlands",
    ]
    patterns = ["Recurrence", "Water endpoint", "Urban endpoint", "Water to Wetlands return"]
    y = np.arange(len(patterns))
    baseline_color, direct_color = "#2563aa", "#d97729"
    fig, axes = plt.subplots(1, 2, sharey=True, figsize=(7.1, 2.9), layout="constrained")

    def annotate(axis, positions, values, precision):
        for pos, value in zip(positions, values):
            if pd.notna(value):
                axis.text(value + 0.017, pos, f"{value:.{precision}%}", va="center", fontsize=7)

    retained_values = retained.loc[patterns].to_numpy(dtype=float)
    axes[0].barh(y, retained_values, height=0.48, color=direct_color)
    annotate(axes[0], y, retained_values, 1)
    axes[0].set(xlabel="Eligible population retained", yticks=y, yticklabels=labels)
    for result, offset, color, label in (
        (baseline, -0.17, baseline_color, "Baseline"),
        (direct, 0.17, direct_color, "Direct only"),
    ):
        values = result.loc[patterns, "share"].to_numpy(dtype=float)
        axes[1].barh(y + offset, values, height=0.3, color=color, label=label)
        annotate(axes[1], y + offset, values, 2)
    axes[1].set(xlabel="Pattern share")
    axes[1].legend(
        loc="lower center", bbox_to_anchor=(0.5, 1.02), frameon=False, ncol=2, fontsize=8
    )
    for axis in axes:
        axis.set(xlim=(0, 1.25), xticks=[0, 0.5, 1])
        axis.xaxis.set_major_formatter(PercentFormatter(1))
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#e0e5ea", linewidth=0.7)
        axis.spines[["top", "right"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.savefig(output)
    plt.close(fig)
