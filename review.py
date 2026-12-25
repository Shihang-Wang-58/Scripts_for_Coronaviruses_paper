"""Verify the study files and recompute correlations on the external test set."""
from collections import Counter
from pathlib import Path
from itertools import product
import argparse
import csv
import hashlib
import math
import statistics

ROOT = Path(__file__).resolve().parent
MODEL = ROOT / "03_GEM-DTA"
EVAL = ROOT / "04_evaluation"
PAPER_COLUMNS = ("GEM-DTA_nM", "DeepConvDTI", "AIBind", "DrugBAN", "MGraphDTA")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def unique(rows, *keys):
    result = {}
    for row in rows:
        key = tuple(row[k].strip() for k in keys)
        require(all(key) and key not in result, f"Empty or duplicate key {key}")
        result[key] = row
    return result


def number(value):
    x = float(value)
    require(math.isfinite(x), f"Non-finite value {value}")
    return x


def check_clusters(rows):
    records = unique(rows, "record_id")
    counts = Counter(int(r["cluster"]) for r in rows)
    require(len(records) == 205 and set(counts) == set(range(14)), "Expected 205 records in 14 clusters")
    for r in rows:
        number(r["tsne1"])
        number(r["tsne2"])
    return counts


def check_test_sequences(assignments, targets):
    # The suffix in each target ID is the sequence digest from data/preparation.py.
    development = {key.rsplit("_", 1)[-1] for key, split in assignments.items() if split != "test"}
    external = set()
    for row in targets:
        sequence = row["sequence"].strip()
        tag = hashlib.sha1(sequence.encode("utf-8")).hexdigest()[:8]
        require(sequence and row["target_id"].endswith("_" + tag), "Test sequence and ID disagree")
        require(tag not in development, "Test sequence matches a development sequence ID")
        external.add(tag)
    require(len(external) == 4, "Expected four distinct test sequences")


def check_split():
    rows = read(MODEL / "paper/splits.csv")
    unique(rows, "compound_id")
    counts = Counter(r["split"] for r in rows)
    require(counts == {"train": 116, "valid": 68, "test": 28}, f"Unexpected split sizes {counts}")
    assignments = {}
    for row in rows:
        number(row["negative_log_nm"])
        target = row["target_id"]
        require(target and assignments.setdefault(target, row["split"]) == row["split"],
                f"Target ID crosses splits {target}")
    require(Counter(assignments.values()) == {"train": 17, "valid": 16, "test": 4},
            "Unexpected target ID counts")
    key = ("compound_id", "target_id")
    test = unique(read(MODEL / "data/test.csv"), *key)
    held = unique([r for r in rows if r["split"] == "test"], *key)
    require(test.keys() == held.keys(), "Holdout keys disagree")
    targets = unique(read(MODEL / "data/targets.csv"), "target_id")
    require({(r["target_id"],) for r in test.values()} == targets.keys(), "Target list mismatch")
    check_test_sequences(assignments, targets.values())
    store = unique(read(MODEL / "data/compounds/index.csv"), "SMILES")
    require(len(store) == 7, "Expected seven molecular feature keys")
    for k, row in test.items():
        ref = held[k]
        require(row["split"] == "test" and row["compound_name"] == ref["compound_name"]
                and store[(row["smiles"],)]["row_idx"] == ref["feature_row"], f"Input mismatch {k}")
        require(abs(number(ref["negative_log_nm"]) + 9 - number(row["y"])) < 1e-6, f"Units mismatch {k}")
    return unique(test.values(), "target_name", "compound_name")


def check_panel(paper_rows, deployment_rows, inputs):
    paper = unique(paper_rows, "target", "compound")
    deploy = unique(deployment_rows, "target", "compound")
    targets = {target for target, _ in paper}
    compounds = {compound for _, compound in paper}
    require(len(targets) == 4 and len(compounds) == 7, "Expected four targets and seven compounds")
    require(set(product(targets, compounds)) == paper.keys() == deploy.keys() == inputs.keys(),
            "Inconsistent 4 x 7 pair grid")
    keys = sorted(paper)
    observed, scores, actual, predicted = [], [], [], []
    for key in keys:
        concentration = number(paper[key]["observed_nM"])
        require(concentration > 0 and number(paper[key]["GEM-DTA_nM"]) > 0, f"Invalid IC50 {key}")
        y = number(deploy[key]["observed_pIC50"])
        require(max(abs(9 - math.log10(concentration) - y), abs(number(inputs[key]["y"]) - y)) < 1e-6,
                f"Measured activity mismatch {key}")
        observed.append(concentration)
        actual.append(y)
        predicted.append(number(deploy[key]["predicted_pIC50"]))
    for col in PAPER_COLUMNS:
        r = statistics.correlation(observed, [number(paper[k][col]) for k in keys])
        scores.append(("paper", col.removesuffix("_nM"), "nM", len(keys), r))
    for scale, values, estimates in [
        ("pIC50", actual, predicted),
        ("nM", observed, [10 ** (9 - v) for v in predicted]),
    ]:
        r = statistics.correlation(values, estimates)
        scores.append(("deployment", "GEM-DTA", scale, len(keys), r))
    return scores


def check_files():
    lines = (ROOT / "SHA256SUMS").read_text(encoding="utf-8").splitlines()
    for line in lines:
        expected, name = line.split("  ", 1)
        digest = hashlib.sha256()
        with (ROOT / name).open("rb") as handle:
            for block in iter(lambda: handle.read(1024 * 1024), b""):
                digest.update(block)
        require(digest.hexdigest() == expected, f"Checksum mismatch for {name}")
    require(lines, "Empty checksum list")
    print(f"Verified {len(lines)} archived files")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, help="Write the recomputed correlations as CSV")
    args = parser.parse_args()
    check_files()
    counts = check_clusters(read(ROOT / "02_clustering/clusters.csv"))
    print(f"{sum(counts.values())} records in {len(counts)} K-means clusters")
    inputs = check_split()
    print(f"116 training rows, 68 validation rows and {len(inputs)} external test pairs")
    scores = check_panel(read(EVAL / "paper.csv"), read(EVAL / "deployment.csv"), inputs)
    for source, model, scale, n, r in scores:
        print(f"{source:<12} {model:<13} reference={scale:<5} n={n}   r={r:.6f}")
    if args.report:
        args.report.parent.mkdir(parents=True, exist_ok=True)
        with args.report.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle, lineterminator="\n")
            writer.writerow(["source", "model", "reference_scale", "n", "pearson_r"])
            writer.writerows(scores)


if __name__ == "__main__":
    main()
