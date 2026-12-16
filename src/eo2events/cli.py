"""Small command-line interface for general data and the worked example."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

from . import Cube, analyze, compile_log


def example():
    return Cube(
        ["north", "east", "south"],
        range(2018, 2024),
        [[1, 2, 2, 1, 1, 1], [1, 1, 2, 3, 3, 3], [3, 3, 3, 3, 3, 3]],
    )


def run_series(cube, output, persistence, horizon):
    log = compile_log(cube, persistence=persistence)
    log.validate()
    result = analyze(log)
    print(
        f"{len(cube.states):,} cases, {log.n_events:,} events, {len(result.variants):,} exact variants"
    )
    if output is None:
        print(log.frame().to_string(index=False))
        print(result.variants[["sequence", "cases", "family", "shape"]].to_string(index=False))
        print(result.horizon(horizon))
        return
    if output.exists() and any(output.iterdir()):
        raise ValueError(f"Choose an empty directory for results ({output} already contains files)")
    output.mkdir(parents=True, exist_ok=True)
    log.to_csv(output / "events.csv")
    result.variants.to_csv(output / "variants.csv", index=False)
    result.families().to_csv(output / "families.csv", index=False)
    result.roles().to_csv(output / "roles.csv", index=False)
    result.completed_returns().to_csv(output / "completed_returns.csv", index=False)
    pd.DataFrame([result.horizon(horizon)]).to_csv(output / "outcomes.csv", index=False)
    pd.DataFrame(
        {
            "case_id": cube.case_ids,
            "variant_id": result.index.inverse,
            "recurrent": result.recurrent,
        }
    ).to_csv(output / "membership.csv", index=False)
    print(f"Results written to {output}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    demo = commands.add_parser("demo", help="run three synthetic histories without downloads")
    demo.add_argument("--out", type=Path, help="write CSVs instead of printing traces")
    series = commands.add_parser("analyze", help="analyze a case_id by year CSV")
    series.add_argument("input", type=Path)
    series.add_argument("--out", type=Path, default=Path("results"))
    for cmd in (demo, series):
        cmd.add_argument("--persistence", type=int, default=1, help="minimum confirmed run length")
        cmd.add_argument(
            "--horizon", type=int, default=2, help="observable annual intervals after entry"
        )
    prep = commands.add_parser(
        "prepare", help="prepare the example AppEEARS task without submitting it"
    )
    prep.add_argument(
        "--boundary", type=Path, help="local SimpleMaps de.json (default downloads it)"
    )
    prep.add_argument("--out", type=Path, default=Path("work/request"))
    study = commands.add_parser(
        "reproduce", help="rebuild and check the paper's tables, logs and figures"
    )
    sources = study.add_mutually_exclusive_group(required=True)
    sources.add_argument("--raw", type=Path, help="directory of extracted study rasters")
    sources.add_argument("--cube", type=Path, help="canonical study NPZ with states and quality")
    study.add_argument("--out", type=Path, default=Path("results"))
    study.add_argument("--csv-logs", action="store_true", help="also export annual and event CSVs")
    study.add_argument(
        "--strict", action="store_true", help="require byte-identical source rasters"
    )
    args = parser.parse_args(argv)
    try:
        if args.command in ("analyze", "demo"):
            if args.horizon < 1:
                raise ValueError("Horizon must be a positive number of years")
            cube = example() if args.command == "demo" else Cube.from_csv(args.input)
            run_series(cube, args.out, args.persistence, args.horizon)
        elif args.command == "prepare":
            from .study.sources import prepare

            print(f"Wrote {prepare(args.out, args.boundary)}. Submit through AppEEARS when ready.")
        else:
            from .study.run import reproduce

            reproduce(
                raw=args.raw,
                cube=args.cube,
                output=args.out,
                csv_logs=args.csv_logs,
                strict=args.strict,
            )
            print(f"Study checks passed. See {args.out / 'verification.json'}")
    except ModuleNotFoundError as e:
        print(
            f"Missing dependency {e.name}. Install the study extra with python -m pip install '.[study]'.",
            file=sys.stderr,
        )
        return 2
    except (OSError, ValueError, KeyError) as e:
        print(f"eo2events: {e}", file=sys.stderr)
        return 1
    return 0
