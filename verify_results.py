"""Check the exported experiment results without retraining the models."""
import csv
from collections import defaultdict
from pathlib import Path

results = Path(__file__).resolve().parent / "results"


def read_csv(name):
    with (results / name).open(encoding="utf-8", newline="") as file:
        return list(csv.DictReader(file))


metrics = read_csv("metrics.csv")
captions = read_csv("captions.csv")
training = read_csv("training.csv")
budgets = read_csv("budgets.csv")
settings = {(row["model"], row["setting"]) for row in metrics}
images_by_setting = defaultdict(set)
for row in captions:
    images_by_setting[row["model"], row["setting"]].add(row["image"])

assert len(metrics) == len(settings) == 19
assert len(captions) == 1900
assert set(images_by_setting) == settings
assert all(len(images) == 100 for images in images_by_setting.values())
assert len({frozenset(images) for images in images_by_setting.values()}) == 1
assert len({(r["model"], r["setting"], r["image"]) for r in captions}) == 1900
assert len(training) == 20 and len(budgets) == 4
assert all(r["checkpoint_reused"].lower() == "false" for r in budgets)
for metric, expected in [("CIDEr", 0.5773), ("BLEU-4", 0.1951)]:
    best = max(metrics, key=lambda row: float(row[metric]))
    assert (best["model"], best["setting"]) == ("prefix", "temp_0.3")
    assert round(float(best[metric]), 4) == expected
    print(f"Best {metric}: {best['model']} / {best['setting']} ({float(best[metric]):.4f})")
print("Verified: 19 settings, 100 common images, 1,900 unique generated captions, 20 training rows and 4 budget rows.")
