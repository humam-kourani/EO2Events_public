"""Public examples and regressions, using only small synthetic observations."""

import itertools
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from eo2events import Cube, analyze, compile_log
from eo2events.cli import example, main


def test_readme():
    cube = example()
    log = compile_log(cube)
    assert log.validate() == 7
    assert log.trace("north") == [(2018, 1), (2019, 2), (2021, 1)]
    analysis = analyze(log)
    assert analysis.recurrent.tolist() == [True, False, False]
    vid = analysis.variants.query("codes == '1-2-1'").variant_id.item()
    assert analysis.cases(vid).tolist() == ["north"]
    assert analysis.horizon(2, pair=(1, 2))["eligible_episodes"] == 2
    assert analysis.horizon(2, pair=(1, 2))["returns"] == 1
    assert analysis.horizon(2, pair=(1, 2))["onward"] == 1
    with pytest.raises(KeyError):
        log.trace("absent")
    with pytest.raises(KeyError):
        analysis.cases(-1)


def test_remapping_before_confirmation():
    cube = Cube(["a"], range(2018, 2024), [[1, 2, 3, 1, 1, 2]])
    detail = compile_log(cube, persistence=2)
    assert detail.trace("a") == [(2018, 1)]
    log = compile_log(cube, mapping={1: 1, 2: 2, 3: 2}, labels={1: "a", 2: "b"}, persistence=2)
    assert log.trace("a") == [(2018, 1), (2019, 2), (2021, 1)]
    assert log.validate() == 3
    assert log.frame().activity.tolist() == ["a", "b", "a"]
    assert analyze(log).horizon(3)["returns"] == 1
    assert analyze(log).horizon(4)["eligible_episodes"] == 0


def test_csv_identifiers(tmp_path):
    cube = Cube(["0001", "NA", "a,b", "Lübben"], [2001, 2002], [[1, 1], [1, 2], [2, 1], [2, 2]])
    cube.to_csv(tmp_path / "data.csv")
    read = Cube.from_csv(tmp_path / "data.csv")
    np.testing.assert_array_equal(read.case_ids, cube.case_ids)
    np.testing.assert_array_equal(read.states, cube.states)
    compile_log(read).to_csv(tmp_path / "events.csv")
    table = pd.read_csv(tmp_path / "events.csv", keep_default_na=False)
    assert table.case_id.tolist() == ["0001", "NA", "NA", "a,b", "a,b", "Lübben"]


def test_admissible_histories():
    data = pd.DataFrame(
        [
            ("a", 1, 1, 1),
            ("a", 1, 1, 1),
            ("a", 2, 3, 0),
            ("b", 1, 1, 1),
            ("c", 1, 2, 2),
            ("c", 2, 2, 0),
            ("d", 1, 2, 0),
            ("d", 2, None, 0),
        ],
        columns=["case_id", "year", "state", "quality"],
    )
    cube = Cube.from_observations(data, years=[1, 2], accepted_quality=[0, 1])
    assert cube.case_ids.tolist() == ["a"]
    assert cube.states.tolist() == [[1, 3]]
    assert sorted(Cube.from_observations(data, years=[1, 2]).case_ids) == ["a", "c"]
    for column in ["state", "quality"]:
        conflict = data.copy()
        conflict.loc[0, column] = 2
        with pytest.raises(ValueError, match="Conflicting"):
            Cube.from_observations(conflict, years=[1, 2], accepted_quality=[0, 1])
    with pytest.raises(ValueError, match="No complete"):
        Cube.from_observations(data, years=[1, 2], accepted_quality=[0])


@pytest.mark.parametrize("p", [1, 2, 3, 6, 7])
def test_exhaustive_short_histories(p):
    rows = list(itertools.product([1, 2, 3], repeat=6))
    cube = Cube([str(i) for i in range(len(rows))], range(1, 7), rows)
    log = compile_log(cube, persistence=p)
    assert log.validate() == log.n_events
    for i, series in enumerate(rows):
        expected = [(1, series[0])]
        year = 1
        for state, segment in itertools.groupby(series):
            length = len(list(segment))
            if length >= p and state != expected[-1][1]:
                expected.append((year, state))
            year += length
        assert log.trace(str(i)) == expected


def test_more_than_255_events():
    cube = Cube(["site"], range(1, 301), [[255, 3] * 150])
    log = compile_log(cube)
    assert log.validate() == 300
    assert log.trace("site")[-1] == (300, 3)


@pytest.mark.parametrize("value", [0, 256, -1, 1.5, np.nan, "x"])
def test_value_limits(value):
    with pytest.raises(ValueError):
        Cube(["a"], [2020], [[value]])


@pytest.mark.parametrize(
    "arguments",
    [
        {"persistence": 0},
        {"persistence": True},
        {"mapping": {1: 1}},
        {"mapping": {1: 1, 2: 256, 3: 2}},
        {"labels": {1: "yes", 2: "", 3: "no"}},
    ],
)
def test_bad_definition(arguments):
    with pytest.raises(ValueError):
        compile_log(example(), **arguments)


def test_ids_and_axis():
    with pytest.raises(ValueError):
        Cube(["a", "a"], [1], [[1], [1]])
    with pytest.raises(ValueError):
        Cube(["a"], [1, 3], [[1, 2]])
    with pytest.raises(ValueError):
        Cube(["a"], [66000], [[1]])


def test_reject_modified_events():
    log = compile_log(example())
    years = log.event_years.copy()
    years[0, 1] += 1
    with pytest.raises(ValueError, match="Trace mismatch"):
        replace(log, event_years=years).validate()
    with pytest.raises(ValueError, match="dimensions"):
        replace(log, event_years=years[:1], event_states=log.event_states[:1]).validate()


def test_cli(tmp_path, capsys):
    assert main(["demo"]) == 0
    assert "3 cases, 7 events, 3 exact variants" in capsys.readouterr().out
    source = tmp_path / "annual.csv"
    example().to_csv(source)
    command = ["analyze", str(source), "--out", str(tmp_path / "out")]
    assert main(command) == 0
    assert len(pd.read_csv(tmp_path / "out" / "events.csv")) == 7
    assert main(command) == 1
    assert "empty directory" in capsys.readouterr().err
