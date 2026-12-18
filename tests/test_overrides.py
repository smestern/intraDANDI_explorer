"""Per-dandiset overrides (dandi_scraper/overrides.py). Run: python -m pytest tests"""
import os
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from dandi_scraper import config, overrides  # noqa: E402

A = "/cache/000337/sub-1/sub-1_ses-1_icephys.nwb"
B = "/cache/000337/sub-2/sub-2_ses-1_icephys.nwb"


@pytest.fixture
def write(tmp_path, monkeypatch):
    path = tmp_path / "overrides.toml"
    monkeypatch.setattr(config.CONFIG, "overrides_path", str(path))

    def _write(text):
        path.write_text(text)
        return overrides.load_rules()
    return _write


def rule(body, dandiset="000337"):
    return f'[[override]]\ndandiset = "{dandiset}"\nreason = "why"\n{body}\n'


def data_set(*names):
    return SimpleNamespace(sweepMetadata=[{"stim_dict": {"stimulus_description": n}} for n in names])


def skipped(f, ds, ids):
    traces = [(k, "t", "v", "i", None) for k in ids]
    return [s for s, *_, why in f.filter_traces(iter(traces), ds) if why == overrides.SKIP_REASON]


def test_repo_file_is_valid():
    rules = overrides.load_rules(config._DEFAULT_OVERRIDES_PATH)
    assert overrides.for_file(A, rules).skip_stimuli == {"LSCOARSE", "LSFINEST"}


def test_skip_stimuli_exact_names_and_bytes(write):
    write(rule('skip_stimuli = ["LSCOARSE"]'))
    f = overrides.for_file(A)
    assert skipped(f, data_set("LSCOARSE", "LSCOARSE2", b"LSCOARSE", "STEPS"), range(4)) == [0, 2]
    assert overrides.for_file("/cache/000020/sub-1/x.nwb").description == ""


def test_skip_sweeps_including_split_ones(write):
    write(rule('files = ["sub-1/*"]\nskip_sweeps = [1]'))
    assert skipped(overrides.for_file(A), data_set("a", "b", "c"), [0, 1, 2, 1000, 1001, 2000]) == [1, 1000, 1001]
    assert skipped(overrides.for_file(B), data_set("a", "b"), [0, 1]) == []


def test_rules_combine_and_last_param_wins(write):
    write(rule('skip_stimuli = ["X"]\nparams = { min_peak = -30, amp_interval = 10 }')
          + rule('files = ["sub-1_ses-1_icephys.nwb"]\nparams = { min_peak = -35 }'))
    assert overrides.for_file(A).params == {"min_peak": -35, "amp_interval": 10}
    assert overrides.for_file(B).params == {"min_peak": -30, "amp_interval": 10}
    assert overrides.for_file(A).skip_stimuli == {"X"}


def test_params_are_long_square_features_arguments():
    import inspect
    from gigaseal.database.long_square import long_square_features
    assert set(overrides.PARAMS.values()) <= set(inspect.signature(long_square_features).parameters)


def test_skip_files_recorded_as_error_row(write):
    from dandi_scraper.extract import data_for_specimen_id
    write(rule('files = ["sub-1/*"]\nskip_files = true'))
    row = data_for_specimen_id(0, False, "filesystem", None, file_list=[A], debug=False)
    assert row["error_stage"] == "override" and row["error_message"] == "why" and row["overrides"] == "skip_files"


@pytest.mark.parametrize("text, message", [
    (rule('skip_stimulus = ["X"]'), "unknown key"),
    (rule('skip_stimuli = "X"'), "list of names"),
    (rule(""), "nothing to do"),
    (rule("skip_sweeps = [1]"), "need `files`"),
    (rule("skip_files = true"), "need `files`"),
    (rule("params = { threshold = 1 }"), "unknown params"),
    (rule('skip_stimuli = ["X"]', dandiset="337"), "6-digit"),
    ('[[override]]\ndandiset = "000337"\nskip_stimuli = ["X"]', "reason"),
    ('[000337]\nskip_stimuli = ["X"]', "expected only"),
    ("[[override]\n", "overrides.toml"),
])
def test_mistakes_are_errors(write, text, message):
    with pytest.raises(overrides.OverrideError, match=message):
        write(text)


def test_mistake_stops_the_run(write):
    from dandi_scraper.extract import data_for_specimen_id
    with pytest.raises(overrides.OverrideError):
        write(rule(""))
    with pytest.raises(overrides.OverrideError):
        data_for_specimen_id(0, False, "filesystem", None, file_list=[A], debug=False)


def test_stale_dandisets(write, tmp_path):
    def result(code, *recorded):
        rows = [f"/cache/{code}/sub-{k + 1}/x.nwb,1" + (f",{r}" if r is not None else "") for k, r in enumerate(recorded)]
        head = "specimen_id,tau" + (",overrides" if recorded[0] is not None else "")
        (tmp_path / f"{code}.csv").write_text("\n".join([head, *rows]) + "\n")
    result("000020", None)                             # never had overrides
    result("000337", None)                             # analyzed before its rule existed
    result("000008", "skip_stimuli=X")                 # up to date
    result("000035", "skip_stimuli=X")                 # its rule was removed
    write(rule('skip_stimuli = ["X"]') + rule('skip_stimuli = ["X"]', "000008"))
    assert overrides.stale_dandisets(str(tmp_path)) == ["000035", "000337"]
