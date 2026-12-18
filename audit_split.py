"""Check exact file overlap and rescore the archived predictions. No model needed."""
import csv
import hashlib
from pathlib import Path

root = Path(__file__).resolve().parent

def digest(path):
    return hashlib.sha256(path.read_bytes()).digest()

def report(rows):
    hits = sum(row["ground_truth"] == row["prediction"] for row in rows)
    print(f"{hits}/{len(rows)} ({hits / len(rows):.2%})")

if __name__ == "__main__":
    train = {digest(p) for p in (root / "data/train_val").rglob("*.jpg")}
    test = list((root / "data/test").rglob("*.jpg"))
    with (root / "predictions.csv").open(newline="", encoding="utf-8-sig") as f:
        rows = list(csv.DictReader(f))
    names = {p.name for p in test}
    if not train or not test or len(test) != len(names) or len(rows) != len(test) or names != {r["image"] for r in rows}:
        raise ValueError("Expected one prediction per unique test image and a populated training directory.")
    overlap = {p.name for p in test if digest(p) in train}
    print("Test images also in train_val:", sorted(overlap))
    report(rows)
    report([row for row in rows if row["image"] not in overlap])
