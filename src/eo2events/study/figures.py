"""Draw the empirical panels from the numerical results."""

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap, ListedColormap, Normalize
from matplotlib.patches import Patch, Rectangle
from matplotlib.ticker import PercentFormatter

from .codes import LAND_COVER, MODIS_RESOLUTION, MODIS_ULX, MODIS_ULY
from .comparisons import GRID_DEFINITIONS, GRID_M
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


def save(fig, path, title, fmt, **kwargs):
    fig.savefig(path / f"{title}.{fmt}", bbox_inches="tight", **kwargs)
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


def annual_figure(classes, changes, path, fmt="pdf"):
    """Show the annual distribution for each class and changes on consecutive maps."""
    total = classes.iloc[0].sum()
    ordered = classes[classes.mean().sort_values(ascending=False).index]
    ink, blue, teal = "#1a344a", "#235a98", "#007669"
    fig = plt.figure(figsize=(7.1, 6.05))
    ax = fig.add_axes([0.392, 0.422, 0.367, 0.495])
    fig.text(0.018, 0.963, "(a)   Share of cells by land-cover class", weight="bold", color=ink)
    ax.text(0.0, 1.03, "Annual share (%)", transform=ax.transAxes, fontsize=9, color=ink)
    ax.text(
        1.59,
        1.03,
        "Cells per year (min–max)",
        transform=ax.transAxes,
        fontsize=9,
        ha="right",
        color=ink,
    )
    for i, label in enumerate(ordered):
        if i % 2 == 0:
            ax.add_patch(
                Rectangle(
                    (-1.02, i - 0.5),
                    2.64,
                    1,
                    transform=ax.get_yaxis_transform(),
                    facecolor="#f2f6f7",
                    clip_on=False,
                    zorder=-1,
                )
            )
        counts = ordered[label]
        shares = 100 * counts / total
        ax.text(
            -0.02,
            i,
            label,
            transform=ax.get_yaxis_transform(),
            ha="right",
            va="center",
            color=ink,
            fontsize=8.5,
        )
        ax.plot(shares, [i] * len(shares), "o", ms=3.5, mec="none", color=teal, alpha=0.48)
        ax.text(
            1.59,
            i,
            f"{counts.min():,}–{counts.max():,}",
            ha="right",
            va="center",
            transform=ax.get_yaxis_transform(),
            fontsize=8.5,
            color=ink,
        )
    ax.set(
        ylim=(len(ordered.columns) - 0.5, -0.5),
        xlim=(-0.8, 40.8),
        yticks=[],
        xticks=range(0, 41, 10),
    )
    ax.grid(axis="x", color="#ccd7dd", linewidth=0.55)
    ax.set_axisbelow(True)
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0, labelsize=8, colors=ink)
    fig.text(
        0.018,
        0.326,
        "(b)   Cells changing label since the preceding year",
        weight="bold",
        color=ink,
    )
    ax = fig.add_axes([0.092, 0.067, 0.874, 0.206])
    for key, name, marker, color in [
        ("D1", "Detailed ($D_1$)", "o", blue),
        ("G1", "Grouped ($G_1$)", "s", teal),
    ]:
        ax.plot(
            changes.end,
            changes[key] * 100 / total,
            marker=marker,
            color=color,
            markeredgecolor="white",
            markeredgewidth=0.5,
            markersize=4.8,
            lw=1.6,
            label=name,
        )
    ax.set_xticks(changes.end.iloc[::2])
    ax.set_xlim(changes.end.min() - 0.3, changes.end.max() + 0.3)
    ax.set_ylim(0, 18)
    ax.set_yticks([0, 5, 10, 15])
    ax.yaxis.set_major_formatter(PercentFormatter(100, decimals=0))
    ax.tick_params(colors=ink, labelsize=8.5, length=0, pad=5)
    ax.legend(
        loc="lower right",
        bbox_to_anchor=(1, 0.94),
        frameon=False,
        ncol=2,
        fontsize=9,
        labelcolor=ink,
    )
    ax.grid(axis="y", color="#ccd7dd", linewidth=0.6)
    ax.spines[:].set_visible(False)
    save(fig, path, "annual_labels", fmt)


def recurrence_share_figure(grid, path, fmt="pdf"):
    """Use the same squares, denominators and color scale for the four definitions."""
    shown = grid[grid.shown]
    x = (shown.easting_m // GRID_M).to_numpy()
    y = (shown.northing_m // GRID_M).to_numpy()
    ink = "#172c45"
    cmap = LinearSegmentedColormap.from_list(
        "recurrence",
        [
            "#fff0b2",
            "#b1e2c6",
            "#68c9c1",
            "#2ba6b0",
            "#1a82a5",
            "#22629b",
            "#234b8c",
            "#233675",
            "#202255",
            "#151436",
            "#0b091c",
        ],
    )
    norm = Normalize(0, 1)
    fig, axes = plt.subplots(1, 4, figsize=(7.7, 3.55))
    fig.subplots_adjust(left=0.01, right=0.99, bottom=0.274, top=0.81, wspace=0.065)
    for ax, key in zip(axes, GRID_DEFINITIONS, strict=True):
        image = np.full((np.ptp(y) + 1, np.ptp(x) + 1), np.nan)
        image[y - y.min(), x - x.min()] = shown[key] / shown.cells
        ax.imshow(image, origin="lower", interpolation="nearest", cmap=cmap, norm=norm)
        ax.set_axis_off()
        mapping = "Detailed" if key[0] == "D" else "Grouped"
        ax.set_title(
            rf"$\mathbf{{{key[0]}_{key[1]}}}$   {mapping}, $p={key[1]}$",
            fontsize=9.8,
            color=ink,
            pad=20,
        )
        overall = grid[key].sum() / grid.cells.sum()
        ax.text(
            0.5,
            1.04,
            f"{overall:.2%} overall",
            ha="center",
            transform=ax.transAxes,
            fontsize=9.4,
            color=ink,
        )
    axes[0].annotate("", xy=(4, 77), xytext=(4, 68), arrowprops={"arrowstyle": "-|>", "color": ink})
    axes[0].text(4, 78, "N", fontsize=8, ha="center", va="bottom", color=ink)
    width = 100_000 / GRID_M
    axes[1].plot([2, 2 + width], [74, 74], lw=1.6, color=ink, solid_capstyle="butt")
    axes[1].text(2 + width / 2, 76, "100 km", ha="center", va="bottom", color=ink, fontsize=8)

    legend = fig.add_axes([0.13, 0.114, 0.74, 0.054])
    bar = fig.colorbar(
        axes[0].images[0],
        cax=legend,
        orientation="horizontal",
        ticks=np.linspace(0, 1, 11),
        format=PercentFormatter(1, decimals=0),
    )
    bar.outline.set_visible(False)
    legend.tick_params(labelsize=9, colors=ink, length=3, width=0.6)
    legend.set_title(
        "Share of recurrent cells in each 10 × 10 km square", color=ink, fontsize=9.5, pad=8
    )
    save(fig, path, "recurrence_shares", fmt, dpi=400)


def map_figure(grid, path, fmt="pdf"):
    """Map percentages of all cells in each displayed square, using common breaks."""
    shown = grid[grid.shown]
    x = (shown.easting_m // GRID_M).to_numpy()
    y = (shown.northing_m // GRID_M).to_numpy()
    colors = ["#e1e4e6", "#ffe4a0", "#a4dbca", "#57b8b0", "#218398", "#295485", "#211e4f"]
    breaks = [1, 5, 10, 20, 40]
    labels = ["0", ">0–1", ">1–5", ">5–10", ">10–20", ">20–40", ">40"]
    fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.9))
    fig.subplots_adjust(left=0.065, right=0.987, wspace=0.10, top=0.90, bottom=0.235)
    panels = [
        ("both", "(a)  Both definitions"),
        ("detailed_only", "(b)  Detailed only ($D_1$)"),
        ("grouped_only", "(c)  Grouped only ($G_1$)"),
    ]
    for ax, (key, title) in zip(axes, panels, strict=True):
        image = np.full((np.ptp(y) + 1, np.ptp(x) + 1), np.nan)
        share = (100 * shown[key] / shown.cells).to_numpy()
        band = np.where(share == 0, 0, 1 + np.searchsorted(breaks, share))
        image[y - y.min(), x - x.min()] = band
        ax.imshow(
            image,
            origin="lower",
            interpolation="nearest",
            cmap=ListedColormap(colors),
            vmin=-0.5,
            vmax=len(colors) - 0.5,
        )
        ax.set_title(title, fontsize=9, color="#1a344a", weight="bold", pad=6)
        ax.set_xticks(np.array([420, 440, 460]) - x.min() - 0.5, ["4200", "4400", "4600"])
        ax.set_yticks(
            np.array([280, 300, 320, 340]) - y.min() - 0.5, ["2800", "3000", "3200", "3400"]
        )
        for edge in ax.spines.values():
            edge.set(visible=True, linewidth=0.5, color="#a8b7c1")
        ax.tick_params(length=2, labelsize=8, labelleft=ax is axes[0], colors="#1a344a")
    axes[0].annotate(
        "", xy=(6, 78), xytext=(6, 71), arrowprops={"arrowstyle": "-|>", "color": "#1a344a"}
    )
    axes[0].text(6, 79, "Grid N", ha="center", va="bottom", fontsize=8)
    axes[1].plot(
        [2, 2 + 100_000 / GRID_M], [75, 75], lw=1.6, color="#1a344a", solid_capstyle="butt"
    )
    axes[1].text(7, 77, "100 km", ha="center", fontsize=8)
    fig.text(
        0.52,
        0.117,
        "Share of study cells in each 10 km square (%)",
        ha="center",
        color="#1a344a",
        fontsize=9,
    )
    fig.legend(
        handles=[Patch(facecolor=c, label=s) for c, s in zip(colors, labels, strict=True)],
        loc="lower center",
        ncol=7,
        frameon=False,
        handlelength=1.25,
        handletextpad=0.55,
        columnspacing=1.5,
        fontsize=8.5,
    )
    save(fig, path, "recurrence_grid", fmt, dpi=400)


def draw(result, output):
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42})
    for render in (observation_maps, variant_figures, temporal_figures, membership_figure):
        render(result, output, "pdf")
