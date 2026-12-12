"""One-off: copy a random sample of cached NWBs from prominent dandisets into ~/Dropbox/dandi/.

Picks files round-robin across DANDISETS so every dandiset gets one file before any gets a
second. Stops at N_FILES or when the next file would push the total over MAX_TOTAL_BYTES.
Reads from the sgbackup cache, which has bad sectors, so each copy is retried and checked
by size.

    python tools/sample_nwbs.py            # default: 15 files, <2 GB total
    python tools/sample_nwbs.py --n 20 --seed 1
"""
import argparse
import csv
import random
import shutil
import time
from pathlib import Path

CACHE = Path("/media/inouelinux/sgbackup")
DEST = Path.home() / "Dropbox" / "dandi"

# Well-known intracellular dandisets (Allen, Tolias/Scala, human cortex, etc.)
DANDISETS = [
    "000020", "000008", "000023", "000035", "000043", "000109", "000142",
    "000209", "000228", "000636", "000769", "001538", "000012", "000148",
]
MAX_TOTAL_BYTES = 2 * 1024**3
MAX_FILE_BYTES = 300 * 1024**2  # skip giant files so one doesn't eat the budget


def copy_with_retry(src: Path, dst: Path, tries: int = 4) -> bool:
    tmp = dst.with_suffix(dst.suffix + ".part")
    for attempt in range(1, tries + 1):
        try:
            shutil.copyfile(src, tmp)
            if tmp.stat().st_size != src.stat().st_size:
                raise OSError("size mismatch after copy")
            tmp.rename(dst)
            return True
        except OSError as e:
            print(f"    attempt {attempt} failed: {e}")
            tmp.unlink(missing_ok=True)
            time.sleep(2 * attempt)
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=15)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    # Shuffled candidate list per dandiset, filtered by per-file size cap
    pools = {}
    for ds in DANDISETS:
        files = [p for p in (CACHE / ds).rglob("*.nwb")
                 if 0 < p.stat().st_size <= MAX_FILE_BYTES]
        if files:
            rng.shuffle(files)
            pools[ds] = files
        else:
            print(f"[skip] {ds}: no cached NWBs under size cap")

    DEST.mkdir(parents=True, exist_ok=True)
    picked, total = [], 0
    while len(picked) < args.n and any(pools.values()):
        for ds in list(pools):
            if len(picked) >= args.n:
                break
            if not pools[ds]:
                continue
            src = pools[ds].pop()
            size = src.stat().st_size
            if total + size > MAX_TOTAL_BYTES:
                continue
            dst = DEST / ds / src.name
            dst.parent.mkdir(exist_ok=True)
            print(f"[{len(picked) + 1}/{args.n}] {ds}/{src.name} ({size / 1e6:.1f} MB)")
            if dst.exists() and dst.stat().st_size == size:
                print("    already present")
            elif not copy_with_retry(src, dst):
                print("    giving up on this file")
                continue
            picked.append((ds, src.relative_to(CACHE / ds), size))
            total += size

    with open(DEST / "manifest.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dandiset", "path_in_dandiset", "bytes"])
        w.writerows(picked)
    print(f"\nCopied {len(picked)} files, {total / 1e9:.2f} GB -> {DEST}")


if __name__ == "__main__":
    main()
