"""Write gigaseal's golden atlas rows: the DANDI scraper's long square row for ~15 cached cells.

gigaseal's LongSquareAnalysis must reproduce these rows (tests/test_long_square_atlas.py,
test_matches_atlas, run with GIGASEAL_DANDI_CACHE set). The rows are computed now with the
current scraper (extract.data_for_specimen_id), not copied from all_new.csv, which predates
later gigaseal changes. Rerun this after an intended change to the atlas features.

The cells cover: one per lab, the common sampling rates, a split step-family file (001454),
a file with several long square runs, the dandisets that mislabel units or conversions
(000035, 001261, 001281), a cell with no hyperpolarizing step, and cells the scraper rejects
at run selection and at feature extraction.

    python tools/make_gigaseal_golden.py --cache /media/inouelinux/sgbackup/ \\
        --out ~/source/gigaseal/tests/test_data/atlas_golden.csv
"""
import argparse
import logging
import os
import sys
import warnings

import pandas as pd

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO)


def _pick(cache):
    """[(cache-relative specimen_id, why)] for the golden cells, in a fixed order."""
    cols = ["specimen_id", "lab", "sampling rate (kHz)", "n_protocol_groups", "analyzed_sweeps", "dandiset_id"]
    kept = pd.read_csv(os.path.join(REPO, "all_new.csv"), usecols=cols, low_memory=False)
    kept = kept[[os.path.exists(os.path.join(cache, p)) for p in kept["specimen_id"]]]
    kept["ds"] = kept["specimen_id"].str[:6]
    picks = []

    def add(rows, why):
        rows = rows[~rows["specimen_id"].isin([p for p, _ in picks])]
        if len(rows):
            picks.append((rows.sample(1, random_state=0)["specimen_id"].iloc[0], why))
        else:
            logging.warning("no cached cell for: %s", why)

    for lab in sorted(kept["lab"].dropna().unique()):
        add(kept[kept["lab"] == lab], f"lab {lab}")
    for rate in (10.0, 20.0, 25.0, 50.0, 100.0, 200.0):
        add(kept[kept["sampling rate (kHz)"] == rate], f"{rate:g} kHz")
    add(kept[kept["ds"] == "001454"], "split step family (001454)")
    add(kept[kept["n_protocol_groups"] > 2], "several long square runs")
    for ds in ("000035", "001261", "001281"):
        add(kept[kept["ds"] == ds], f"mislabelled units ({ds})")
    amps = kept["analyzed_sweeps"].fillna("").map(
        lambda s: [float(x.split(":")[1]) for x in s.split(";") if ":" in x])
    add(kept[amps.map(lambda a: bool(a) and min(a) >= 0)], "no hyperpolarizing step")

    errors = pd.read_csv(os.path.join(REPO, "all_new.errors.csv"), low_memory=False)
    errors["specimen_id"] = errors["id_full"].str.split("/", n=1).str[1]
    errors = errors[[os.path.exists(os.path.join(cache, p)) for p in errors["specimen_id"]]]
    for stage in ("select", "features"):
        add(errors[errors["status"] == f"analysis_failed:{stage}"], f"scraper fails at {stage}")
    return picks


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--cache", required=True, help="dandiset cache root (holds 000008/...)")
    parser.add_argument("--out", required=True, help="golden CSV to write (gigaseal tests/test_data/atlas_golden.csv)")
    args = parser.parse_args()
    warnings.filterwarnings("ignore")
    logging.basicConfig(level=logging.WARNING)

    from gigaseal.loadFile.loadNWB import GLOBAL_STIM_NAMES
    from dandi_scraper import extract

    picks = _pick(args.cache)
    files = [os.path.join(args.cache, p) for p, _ in picks]
    GLOBAL_STIM_NAMES.stim_inc = ['']
    GLOBAL_STIM_NAMES.stim_exc = []
    rows = []
    for k, (rel, why) in enumerate(picks):
        row = extract.data_for_specimen_id(k, passed_only=False, data_source="filesystem", ontology=None,
                                           file_list=files, debug=False)
        row["specimen_id"] = rel
        row["golden_reason"] = why
        rows.append(row)
        print(f"{why:32s} {rel[:70]} {row.get('error_stage') or 'ok'}")
    out = pd.DataFrame(rows)
    front = ["specimen_id", "golden_reason"]
    out = out[front + [c for c in out.columns if c not in front]]
    out.to_csv(args.out, index=False)
    print(f"wrote {len(out)} golden rows to {args.out}")


if __name__ == "__main__":
    main()
