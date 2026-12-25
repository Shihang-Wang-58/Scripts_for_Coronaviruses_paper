"""Compare one deployment prediction CSV to the archived holdout by pair ID."""
import argparse
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT.parent))
from review import read, unique, number, require
from statistics import correlation


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("predictions", type=Path)
    args = parser.parse_args()
    incoming = unique(read(args.predictions), "compound_id", "target_id")
    test = unique(read(ROOT / "data/test.csv"), "compound_id", "target_id")
    archive = unique(read(ROOT.parent / "04_evaluation/deployment.csv"), "target", "compound")
    require(len(incoming) == 28 and test.keys() == incoming.keys(), "Expected all 28 held-out keys")
    expected, observed, predicted = [], [], []
    for k, row in test.items():
        record = archive[(row["target_name"], row["compound_name"])]
        observed.append(number(record["observed_pIC50"]))
        expected.append(number(record["predicted_pIC50"]))
        predicted.append(number(incoming[k]["pred_pic50"]))
    print(f"Pearson r on pIC50 = {correlation(observed, predicted):.6f}")
    delta = max(abs(a - b) for a, b in zip(expected, predicted))
    print(f"Maximum absolute difference from archived predictions = {delta:.6g} pIC50 units")


if __name__ == "__main__":
    main()
