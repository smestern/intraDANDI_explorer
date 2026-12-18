"""Per-dandiset overrides for the feature extraction, read from ``dandiset_overrides.toml``.

The TOML file documents the format. extract.py and traces.py look up the rules of each file with
``for_file`` and apply them, so the features and the plotted traces use the same sweeps. Each output
row records the rules it was analyzed with in its ``overrides`` column; ``stale_dandisets`` compares
that with the current file to find the dandisets to analyze again.
"""
from __future__ import annotations

import os
import re
import tomllib
from dataclasses import dataclass, field
from fnmatch import fnmatchcase
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

from . import config

#: ``params`` key -> long_square_features argument
PARAMS = {
    "dvdt_filter_hz": "max_filter_hz",
    "spike_thresh_frac": "thresh_frac",
    "stim_start_lead_s": "detect_lead",
    "amp_interval": "amp_interval",
    "max_above_rheo": "max_above_rheo",
    "min_peak": "min_peak",
    "subthresh_min_amp": "subthresh_min_amp",
}
_ACTIONS = ("skip_stimuli", "skip_sweeps", "skip_files", "params")
_KEYS = {"dandiset", "reason", "files", *_ACTIONS}
SKIP_REASON = "left out by dandiset_overrides.toml"


class OverrideError(ValueError):
    """The overrides file is not valid."""


@dataclass(frozen=True)
class Rule:
    dandiset: str
    reason: str
    files: Tuple[str, ...] = ()
    skip_stimuli: Tuple[str, ...] = ()
    skip_sweeps: Tuple[int, ...] = ()
    skip_files: bool = False
    params: Tuple[Tuple[str, float], ...] = ()

    def matches(self, dandiset: str, path: str) -> bool:
        name = path.rsplit("/", 1)[-1]
        return dandiset == self.dandiset and (
            not self.files or any(fnmatchcase(path, g) or fnmatchcase(name, g) for g in self.files))

    def describe(self) -> str:
        """What the rule does, without the reason: this is what the ``overrides`` column records."""
        out = []
        if self.skip_files:
            out.append("skip_files")
        if self.skip_stimuli:
            out.append("skip_stimuli=" + ",".join(sorted(self.skip_stimuli)))
        if self.skip_sweeps:
            out.append("skip_sweeps=" + ",".join(map(str, sorted(self.skip_sweeps))))
        out += [f"{k}={v:g}" for k, v in sorted(self.params)]
        return " ".join(out)


@dataclass
class FileOverrides:
    """All rules that apply to one file, combined."""
    skip: Optional[str] = None  # reason the file is not analyzed
    skip_stimuli: Set[str] = field(default_factory=set)
    skip_sweeps: Set[int] = field(default_factory=set)
    params: Dict[str, float] = field(default_factory=dict)  # as long_square_features arguments
    description: str = ""

    def filter_traces(self, traces, data_set):
        """Pass through nwb_traces(data_set), marking the left-out sweeps as skipped. Filtering here
        rather than in loadNWB keeps the sweep ids unchanged."""
        if not (self.skip_stimuli or self.skip_sweeps):
            yield from traces
            return
        n = len(data_set.sweepMetadata)
        bad = set(self.skip_sweeps)
        for k, meta in enumerate(data_set.sweepMetadata):
            name = meta["stim_dict"].get("stimulus_description", "")
            if (name.decode() if isinstance(name, bytes) else str(name)) in self.skip_stimuli:
                bad.add(k)
        for sweep, t, v, i, why in traces:
            # a sweep holding a whole step family is split into ids sweep*1000 + step
            if sweep in bad or (sweep >= n and sweep // 1000 in bad):
                yield sweep, None, None, None, SKIP_REASON
            else:
                yield sweep, t, v, i, why


def _parse_rule(raw: dict, where: str) -> Rule:
    def check(ok, message):
        if not ok:
            raise OverrideError(f"{where}: {message}")

    def str_list(key):
        value = raw.get(key, [])
        check(isinstance(value, list) and all(isinstance(x, str) and x for x in value),
              f"{key} must be a list of names")
        return tuple(value)

    unknown = sorted(set(raw) - _KEYS)
    check(not unknown, f"unknown key(s) {', '.join(unknown)}; known: {', '.join(sorted(_KEYS))}")
    code, reason = raw.get("dandiset"), raw.get("reason")
    check(isinstance(code, str) and re.fullmatch(r"\d{6}", code), 'dandiset must be a 6-digit string such as "000337"')
    check(isinstance(reason, str) and reason.strip(), "a reason is required")
    check(any(raw.get(k) for k in _ACTIONS), f"nothing to do; give one of {', '.join(_ACTIONS)}")

    files, sweeps, skip_files = str_list("files"), raw.get("skip_sweeps", []), raw.get("skip_files", False)
    check(isinstance(sweeps, list) and all(type(x) is int and x >= 0 for x in sweeps),
          "skip_sweeps must be a list of sweep ids")
    check(isinstance(skip_files, bool), "skip_files must be true or false")
    check(files or not (sweeps or skip_files), "skip_sweeps and skip_files need `files`")
    params = raw.get("params", {})
    check(isinstance(params, dict), "params must be a table")
    bad = sorted(set(params) - set(PARAMS))
    check(not bad, f"unknown params {', '.join(bad)}; known: {', '.join(PARAMS)}")
    check(all(type(v) in (int, float) for v in params.values()), "params must be numbers")
    return Rule(code, " ".join(reason.split()), files, str_list("skip_stimuli"), tuple(sweeps), skip_files,
                tuple(params.items()))


def load_rules(path: Optional[str] = None) -> Tuple[Rule, ...]:
    """The rules in the overrides file (default: config.CONFIG.overrides_path). Raises OverrideError
    if it is not valid, rather than analyzing with half of the rules."""
    path = path or config.CONFIG.overrides_path
    try:
        with open(path, "rb") as f:
            raw = tomllib.load(f)
    except tomllib.TOMLDecodeError as e:
        raise OverrideError(f"{path}: {e}") from e
    extra = sorted(set(raw) - {"override"})
    if extra or not isinstance(raw.get("override", []), list):
        raise OverrideError(f"{path}: expected only [[override]] entries, found {', '.join(extra) or '[override]'}")
    return tuple(_parse_rule(r, f"{os.path.basename(path)}, override {k + 1} ({r.get('dandiset')})")
                 for k, r in enumerate(raw.get("override", [])))


def for_file(path: str, rules: Optional[Tuple[Rule, ...]] = None) -> FileOverrides:
    """The overrides of one file, given its cache path or specimen_id."""
    m = re.search(r"(?:^|/)(\d{6})/(.+)$", str(path).replace(os.sep, "/"))
    code, rel = m.groups() if m else ("", str(path))  # dandiset, path inside it
    out, parts = FileOverrides(), []
    for rule in load_rules() if rules is None else rules:
        if not rule.matches(code, rel):
            continue
        if rule.skip_files and out.skip is None:
            out.skip = rule.reason
        out.skip_stimuli |= set(rule.skip_stimuli)
        out.skip_sweeps |= set(rule.skip_sweeps)
        out.params.update({PARAMS[k]: v for k, v in rule.params})  # the last matching rule wins
        parts.append(rule.describe())
    out.description = " | ".join(parts)
    return out


def stale_dandisets(cache_dir: Optional[str] = None) -> List[str]:
    """Dandisets whose <cache_dir>/<code>.csv was made with other overrides than the current ones."""
    cache_dir, rules = cache_dir or config.CONFIG.cache_dir, load_rules()
    stale = []
    for name in sorted(os.listdir(cache_dir)):
        if not re.fullmatch(r"\d{6}\.csv", name):
            continue
        csv = os.path.join(cache_dir, name)
        columns = pd.read_csv(csv, nrows=0).columns
        code, recorded = name[:6], "overrides" in columns
        if not recorded and not any(r.dandiset == code for r in rules):
            continue  # nothing then, nothing now
        df = pd.read_csv(csv, usecols=[columns[0]] + ["overrides"] * recorded, dtype=str)
        used = df["overrides"].fillna("") if recorded else [""] * len(df)
        if any(for_file(p, rules).description != u for p, u in zip(df[columns[0]], used)):
            stale.append(code)
    return stale


def report(cache_dir: Optional[str] = None) -> str:
    """The rules, how many cached files each one matches, and the dandisets to analyze again."""
    cache_dir, lines = cache_dir or config.CONFIG.cache_dir, []
    for rule in load_rules():
        folder = os.path.join(cache_dir, rule.dandiset)
        files = [os.path.relpath(os.path.join(d, f), folder).replace(os.sep, "/")
                 for d, _, names in os.walk(folder) for f in names if f.endswith(".nwb")]
        hits = sum(rule.matches(rule.dandiset, f) for f in files)
        lines += [f"{rule.dandiset}: {rule.describe()}",
                  f"    files:  {', '.join(rule.files) or 'all'} ({hits} of {len(files)} cached files match)"
                  + ("  <- matches nothing" if files and not hits else ""),
                  f"    reason: {rule.reason}"]
    stale = stale_dandisets(cache_dir)
    lines.append(f"\nTo analyze again: {', '.join(stale)}" if stale else "\nEvery result is up to date with the overrides.")
    return "\n".join(lines)
