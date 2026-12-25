"""Validate a recovered protein FASTA and convert representatives to an embedding input table."""
import argparse
import csv
from pathlib import Path
import re
import shutil
import subprocess


def read_fasta(path):
    records = {}
    key = None
    with path.open(encoding="utf-8-sig") as f:
        for i, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                key = line[1:].split(maxsplit=1)[0] if line[1:].strip() else ""
                if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]*", key) or key in records:
                    raise ValueError(f"{path}, line {i} has an invalid or repeated record ID {key!r}")
                records[key] = []
            elif key is None or not re.fullmatch("[A-Za-z]+", line):
                raise ValueError(f"Malformed protein FASTA at {path}, line {i}")
            else:
                records[key].append(line.upper())
    if not records or not all(records.values()):
        raise ValueError(f"No records or empty sequence in {path}")
    return {k: "".join(v) for k, v in records.items()}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    source = ap.add_mutually_exclusive_group(required=True)
    source.add_argument("--raw", type=Path, help="Local FASTA to reduce with CD-HIT")
    source.add_argument("--representatives", type=Path, help="Existing representative FASTA")
    ap.add_argument("--identity", type=float, help="Explicit CD-HIT identity for a new run")
    ap.add_argument("--output-dir", type=Path, required=True)
    ap.add_argument("--check-counts", action="store_true", help="Require the manuscript record counts")
    args = ap.parse_args()
    if args.raw and (args.identity is None or not 0.7 <= args.identity <= 1):
        ap.error("For --raw, supply --identity between 0.7 and 1.0 (word size 5)")
    if args.representatives and args.identity is not None:
        ap.error("--identity only applies to --raw")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    path = args.representatives
    if args.raw:
        raw = read_fasta(args.raw)
        if args.check_counts and len(raw) != 4274:
            ap.error(f"Expected 4,274 input sequences, found {len(raw)}")
        exe = shutil.which("cd-hit")
        if not exe:
            ap.error("cd-hit is required on PATH for --raw")
        path = args.output_dir / "representatives.fasta"
        if path.exists() or path.with_suffix(".fasta.clstr").exists():
            ap.error("Choose a fresh output directory for CD-HIT")
        subprocess.run([exe, "-i", str(args.raw.resolve()), "-o", str(path.resolve()),
                        "-c", str(args.identity), "-n", "5", "-d", "0"], check=True)
    reps = read_fasta(path)
    if args.raw and any(raw.get(k) != v for k, v in reps.items()):
        ap.error("The representatives do not match the input FASTA")
    if args.check_counts and len(reps) != 205:
        ap.error(f"Expected 205 representatives, found {len(reps)}")
    out = args.output_dir / "representatives.csv"
    with out.open("x", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["target_id", "sequence"])
        writer.writerows(reps.items())
    print(f"Wrote {len(reps)} representatives to {out}")


if __name__ == "__main__":
    main()
