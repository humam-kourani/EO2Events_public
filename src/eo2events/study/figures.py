"""Draw the empirical panels from the numerical results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from .codes import LAND_COVER, MODIS_RESOLUTION, MODIS_ULX, MODIS_ULY
from .results import DEFINITIONS, WITNESS_IDS

SHORT_CODES = {
    1: "Needleleaf",
    4: "Broadleaf",
    5: "Mixed forest",
    8: "Woody savanna",
    9: "Savanna",
    10: "Grassland",
    12: "Cropland",
    14: "Mosaic",
}


def state_name(code):
    return SHORT_CODES.get(code, LAND_COVER[code])


def save(fig, path, title, fmt):
    fig.savefig(path / f"{title}.{fmt}", bbox_inches="tight")
    plt.close(fig)


def observation_maps(result, path, fmt):
    key = WITNESS_IDS[0]
    neighborhood = result["witnesses"][key]["neighborhood_2017_2020"]
    from pyproj import Transformer

    r, c = int(key[7:12]), int(key[14:])
    lon, lat = Transformer.from_crs(
        "+proj=sinu +R=6371007.181 +units=m", "EPSG:4326", always_xy=True
    ).transform(MODIS_ULX + (c + 0.5) * MODIS_RESOLUTION, MODIS_ULY - (r + 0.5) * MODIS_RESOLUTION)
    events = dict(result["witnesses"][key]["definitions"]["detailed_p1"])
    palette = {11: "#7cc2ac", 17: "#2275af", 0: "#dedede"}
    names = {11: "Wetlands", 17: "Water", 0: "Other"}
    fig, axes = plt.subplots(1, 4, figsize=(7.1, 3.55))
    fig.subplots_adjust(left=0.18, right=0.985, bottom=0.36, top=0.765, wspace=0.15)
    for i, ax in enumerate(axes):
        year = 2017 + i
        for y, row in enumerate(neighborhood):
            for x, cell in enumerate(row):
                color = palette.get(cell[i], palette[0])
                ax.add_patch(Rectangle((x, y), 1, 1, facecolor=color, edgecolor="white", lw=0.4))
        ax.add_patch(Rectangle((3, 3), 1, 1, fill=False, edgecolor="#141414", lw=1.5))
        ax.set(xlim=(0, 7), ylim=(7, 0), aspect="equal")
        ax.set_axis_off()
        ax.set_title(str(year), fontsize=10, pad=5)
        entry = names[events[year]] if year in events else "—"
        for y, label in ((-0.17, names[neighborhood[3][3][i]]), (-0.39, entry)):
            ax.text(0.5, y, label, transform=ax.transAxes, ha="center", va="center", fontsize=9)
    for y, label in ((-0.17, "Centre cell"), (-0.39, "D1 entry")):
        axes[0].text(
            -0.09, y, label, transform=axes[0].transAxes, ha="right", va="center", fontsize=9
        )
    scale = fig.add_axes([0.012, 0.38, 0.164, 0.34])
    scale.set(xlim=(0, 7), ylim=(0, 7), aspect="equal")
    scale.set_axis_off()
    scale.annotate(
        "", xy=(3.5, 6.85), xytext=(3.5, 5), arrowprops={"arrowstyle": "-|>", "color": "black"}
    )
    scale.text(3.5, 4.4, "Grid north", fontsize=8, ha="center")
    half_km = 500 / MODIS_RESOLUTION
    scale.plot([3.5 - half_km, 3.5 + half_km], [2.5, 2.5], color="black", marker="|", lw=1)
    scale.text(3.5, 1.3, "1 km", fontsize=8, ha="center")
    fig.text(
        0.56,
        0.93,
        f"Germany  ·  {lat:.3f}° N, {lon:.3f}° E  ·  MODIS sinusoidal grid",
        ha="center",
        fontsize=10,
    )
    fig.legend(
        handles=[Patch(color=c, label=names[k]) for k, c in palette.items()],
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
    )
    save(fig, path, "observation_to_trace", fmt)


def variant_figures(result, path, fmt):
    fig, ax = plt.subplots(figsize=(3.8, 2.8), layout="constrained")
    for name, label, style in zip(
        DEFINITIONS, ("D1", "D2", "G1", "G2"), ("-", "--", "-.", ":"), strict=True
    ):
        coverage = result["definitions"][name]["variant_concentration"]
        ax.plot(range(1, len(coverage) + 1), coverage, label=label, linestyle=style)
    ax.set(
        xscale="log",
        xlabel="Most frequent changing variants",
        ylabel="Changing-case coverage",
        ylim=(0, 1),
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower right", frameon=False)
    save(fig, path, "variant_concentration", fmt)

    baseline = result["definitions"]["detailed_p1"]
    top = baseline["top_variants"][:8][::-1]
    fig, ax = plt.subplots(figsize=(4.8, 2.8), layout="constrained")
    ax.barh(
        [" → ".join(map(state_name, item["trace"])) for item in top],
        [item["cases"] / baseline["changing_cases"] for item in top],
    )
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.set_xlabel("Changing-case share (D1)")
    save(fig, path, "top_variants", fmt)


def temporal_figures(result, path, fmt):
    horizons = result["next_change_horizons"]
    durations = {int(gap): n for gap, n in result["completed_return_durations"].items()}
    completed_count = sum(durations.values())
    hs = list(map(int, horizons))
    completed = [sum(n for gap, n in durations.items() if gap <= h) / completed_count for h in hs]
    eligible = [row["return"] / row["eligible"] for row in horizons.values()]
    positions = range(len(hs))
    fig, ax = plt.subplots(figsize=(6.3, 2.8), layout="constrained")
    for offset, values, label in (
        (-0.18, completed, f"Among completed returns (N={completed_count:,})".replace(",", " ")),
        (0.18, eligible, "Among eligible entries (N varies by horizon)"),
    ):
        bars = ax.bar([i + offset for i in positions], values, width=0.36, label=label)
        ax.bar_label(bars, labels=[f"{v:.1%}" for v in values], padding=2, fontsize=8)
    ax.set(
        xlabel="Within h annual-product intervals (D1)",
        ylabel="Return share",
        ylim=(0, 1),
        xticks=list(positions),
        xticklabels=hs,
    )
    ax.yaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    save(fig, path, "return_denominators", fmt)

    pairs = result["top_six_pairs_h5"][::-1]
    outcomes = {"return": "Returns", "onward": "Moves onward", "no_next": "No next change"}
    totals = [sum(row.get(outcome, 0) for outcome in outcomes) for row in pairs]
    labels = [
        f"{state_name(row['from'])} → {state_name(row['to'])} (n={n:,})".replace(",", " ")
        for row, n in zip(pairs, totals, strict=True)
    ]
    left = [0.0] * len(pairs)
    fig, ax = plt.subplots(figsize=(7, 3.2), layout="constrained")
    for outcome, label in outcomes.items():
        shares = [row.get(outcome, 0) / n for row, n in zip(pairs, totals, strict=True)]
        bars = ax.barh(labels, shares, left=left, label=label)
        ax.bar_label(
            bars,
            labels=[f"{v:.0%}" if v > 0.08 else "" for v in shares],
            label_type="center",
            fontsize=8,
        )
        left = [start + share for start, share in zip(left, shares, strict=True)]
    ax.set(xlim=(0, 1), xlabel="Eligible entry episodes with five intervals of follow-up (D1)")
    ax.xaxis.set_major_formatter(PercentFormatter(1))
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    save(fig, path, "pair_continuation", fmt)


def membership_figure(result, path, fmt):
    rows = result["recurrence_membership"]
    names = ("family_p2", "family_p1", "detailed_p2")
    labels = ["D1 vs G2", "D1 vs G1", "D1 vs D2"]
    fig, ax = plt.subplots(figsize=(6.3, 2.6), layout="constrained")
    left = [0.0] * len(names)
    for field, label in (
        ("both", "Shared"),
        ("detailed_p1_only", "D1 only"),
        ("alternative_only", "Alternative only"),
    ):
        values = [rows[name][field] / 1000 for name in names]
        ax.barh(labels, values, left=left, label=label)
        left = [a + b for a, b in zip(left, values, strict=True)]
    for i, name in enumerate(names):
        ax.text(max(left) + 12, i, f"J={rows[name]['jaccard']:.3f}", va="center")
    ax.set(xlim=(0, max(left) + 110), xlabel="Recurrent cases (thousands)")
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.01), ncol=3, frameon=False)
    save(fig, path, "membership_overlap", fmt)


def draw(result, output):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    for render in (observation_maps, variant_figures, temporal_figures, membership_figure):
        render(result, output, "pdf")
