# EO2Events

Turn annual categorical observations into dated events. Follow a site from its annual records to its sequence of states, find every site with that sequence, and count what happens after a change.

A case can be a sampling station, parcel, lake or grid cell. Supply a stable identifier and one category per year. The core library needs Python, NumPy and pandas. The [Germany land-cover study](docs/study.md) adds an optional adapter for satellite rasters.

## Try it in a minute

From the repository root, use Python 3.11 or newer. Python 3.12 is the tested version for the paper.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install .
eo2events demo
```

On Windows PowerShell, activate with `.venv\Scripts\Activate.ps1`. The example uses three synthetic sites and runs offline after installation. Expect **3 cases, 7 events and 3 exact variants**. Add `--out demo-results` to save CSVs.

For the paper, follow the [study instructions](docs/study.md) for the extra packages and source data. If you already have the study GeoTIFFs, the entire run takes two commands in the activated environment.

```sh
python -m pip install -c requirements-study.txt ".[study]"
eo2events reproduce --raw work/raw --out results
```

## Understand one history

At the north site, category 2 lasts for two years before category 1 returns. The event log keeps the year each run begins. The east site next moves to a third category. The south site stays in its initial category.

```python
from eo2events import Cube, compile_log, analyze

cube = Cube(
    ["north", "east", "south"],
    range(2018, 2024),
    [[1, 2, 2, 1, 1, 1],
     [1, 1, 2, 3, 3, 3],
     [3, 3, 3, 3, 3, 3]],
)
log = compile_log(cube, labels={1: "Dry", 2: "Damp", 3: "Wet"})
assert log.validate() == 7
assert log.trace("north") == [(2018, 1), (2019, 2), (2021, 1)]

report = analyze(log)
print(report.variants[["variant_id", "sequence", "shape", "cases"]])
print(cube.case_ids[report.recurrent])  # ['north']
variant = report.variants.loc[report.variants.codes == "1-2-1", "variant_id"].item()
assert report.cases(variant).tolist() == ["north"]

outcomes = report.horizon(2, pair=(1, 2))
assert outcomes["eligible_episodes"] == 2
assert outcomes["returns"] == 1 and outcomes["onward"] == 1
```

To ask a different question of the same observations, combine categories 2 and 3. Require a new state to last two consecutive years. Mapping happens first, so the two different source labels at east in 2020 and 2021 jointly confirm entry in 2020.

```python
grouped = compile_log(cube, mapping={1: 1, 2: 2, 3: 2},
                      labels={1: "Dry", 2: "Moist"}, persistence=2)
grouped.validate()
assert grouped.trace("east") == [(2018, 1), (2020, 2)]
print(grouped.frame(start=0, stop=2))
```

The first observation always produces an event. Later entries are dated at the start of the first qualifying run. A short excursion leaves the accepted state unchanged. A candidate near the final year needs the full confirmation period too.

## Use your own data

**Wide CSV.** Save the following as `observations.csv`. The first column holds unique, nonempty string identifiers. The remaining column names are consecutive years in ascending order. Use integer state codes from 1 to 255. Zero is reserved for padding. Resolve missing values and recode any source-specific fill values before loading.

```csv
case_id,2018,2019,2020,2021,2022,2023
north,1,2,2,1,1,1
east,1,1,2,3,3,3
south,3,3,3,3,3,3
```

```sh
eo2events analyze observations.csv --out my-results --persistence 1 --horizon 2
```

This uses the original categories. The output directory must be new or empty. Read the same file with `Cube.from_csv("observations.csv")` in Python to apply a custom mapping or names.

**Long observations.** If the same site occurs in overlapping extracts, supply a row per observation. Give the complete year range explicitly so a year missing everywhere is visible. Here, duplicate observations at site A agree. Site B lacks acceptable evidence in 2020.

```python
import pandas as pd
from eo2events import Cube

observations = pd.DataFrame(
    [("A", 2019, 1, "ok"), ("A", 2019, 1, "ok"), ("A", 2020, 2, "ok"),
     ("B", 2019, 1, "ok"), ("B", 2020, 2, "cloud")],
    columns=["case_id", "year", "state", "quality"],
)
admitted = Cube.from_observations(observations, years=[2019, 2020],
                                  accepted_quality=["ok"])
assert admitted.case_ids.tolist() == ["A"]
```

Use NA for missing observations. The loader skips rows with missing states, merges agreeing duplicates and rejects conflicting state values. Supplying `accepted_quality` enables the same conflict check on quality codes. It keeps a case only if all requested years have a state and pass the chosen quality rule. Without `accepted_quality`, the loader ignores quality. It never fills gaps by interpolating.

## Read the results

| Question | Python | CLI file |
| --- | --- | --- |
| What state began when? | `log.frame()` or `log.to_csv(path)` | `events.csv` |
| Which exact sequences occur? | `report.variants` | `variants.csv` |
| Which sites support a sequence? | `report.cases(variant_id)` | `membership.csv` |
| How frequent are the five pattern families? | `report.families()` | `families.csv` |
| Where does each state occur in a history? | `report.roles()` | `roles.csv` |
| How long did completed returns take? | `report.completed_returns()` | `completed_returns.csv` |
| What followed an entry within h years? | `report.horizon(h)` | `outcomes.csv` |

- **Events** include `case_id`, onset `year`, original `source_state`, mapped `state` and its `activity` label. Slice `log.frame(start, stop)` by case row for large datasets. Use `cube.to_csv(path)` to retain the complete annual histories.
- **Variants** group identical ordered state codes regardless of dates. A shape replaces codes in order of first appearance, so 7 → 4 → 7 has shape 1-2-1. Compare cases across definitions by `case_id`. Variant IDs are local to each log.
- **Families** separate constant, single-change and nonrecurrent multi-change histories from those with an immediate return (A → B → A anywhere) or only delayed returns. Immediate return takes precedence. `report.recurrent` is a Boolean array in cube order.
- **Follow-up** counts noninitial entries, so a site may contribute more than once. For `horizon(h, pair=(a, b))`, an eligible entry into b from a can next return to a, move onward or have no next change within h intervals. Eligibility requires h observable intervals after entry. The final confirmable onset year is the last year minus persistence plus one. Empty denominators give missing shares. The duration distribution uses only completed returns.
- **Validation** checks the mapped onsets and padding independently with a backward run-length scan. It raises an error on disagreement. It does not assess the accuracy of the source classifications.

## Reproduce or test

[Reproduce the German land-cover analysis](docs/study.md) from source rasters through four validated logs, empirical tables and figures. The guide includes expected counts, hardware, dependencies and remedies for common input differences. Study inputs stay on your machine.

```sh
python -m pip install -c requirements-study.txt ".[study,test]"
python -m pytest -q
```

Tests run without a network connection or external data. The source-independent implementation is in [core.py](src/eo2events/core.py), [analysis.py](src/eo2events/analysis.py), [patterns.py](src/eo2events/patterns.py) and [timing.py](src/eo2events/timing.py). The [study package](src/eo2events/study/) contains the product reader, quality rules, numerical checks and plotting code.

## Associated manuscript

Humam Kourani, Minsu Cho, Zeyd Boukhers and Gyunam Park. *From Pixels to Trajectory Patterns: Constructing and Analyzing Event Data from Earth-Observation Time Series*. When reporting a run, record the software version or commit, the input version, the admission rule, the state mapping and the persistence threshold. Cite each data provider separately.
