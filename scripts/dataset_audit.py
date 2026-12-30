"""Audit the CropHarvest filtering and label-mapping pipeline."""
from __future__ import annotations
import argparse, collections, json, sys
from pathlib import Path
import pandas as pd
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import cropharvest_data as ch
from config import CLASS_NAMES

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True)
    ap.add_argument("--csv", required=True)
    ap.add_argument("--out", default="reports/dataset_audit.json")
    ap.add_argument("--other-samples", type=int, default=50000)
    a = ap.parse_args()
    d = json.load(open(a.labels, encoding="utf-8"))
    rows = [f["properties"] for f in d["features"]]
    n_raw = len(rows)
    non_test = [r for r in rows if not r.get("is_test")]
    n_test = n_raw - len(non_test)
    labeled = [r for r in non_test if r.get("classification_label") is not None]
    n_null = len(non_test) - len(labeled)
    mapped = [ch.map_label(r.get("label")) for r in labeled]
    focus = [m for m in mapped if m >= 0]
    other_pool = [r for r, m in zip(labeled, mapped) if m == -1 and r.get("is_crop")]
    n_other = min(a.other_samples, len(other_pool))
    keep_before_missing = len(focus) + n_other
    csv = pd.read_csv(a.csv)
    final_counts = csv["crop_class"].value_counts().sort_index().to_dict()

    # Per-source audit for the 16 datasets that contribute final rows.  The
    # other source datasets contain only rows removed by is_test / null-label.
    final_by_source = csv["source_dataset"].value_counts().to_dict()
    agg = collections.defaultdict(lambda: dict(raw=0, is_test=0, null=0,
                                               kept=0, focus=0, other_pool=0))
    for r in rows:
        source = r.get("dataset") or "unknown"
        entry = agg[source]
        entry["raw"] += 1
        if r.get("is_test"):
            entry["is_test"] += 1
            continue
        if r.get("classification_label") is None:
            entry["null"] += 1
            continue
        entry["kept"] += 1
        mapped = ch.map_label(r.get("label"))
        if mapped >= 0:
            entry["focus"] += 1
        elif r.get("is_crop"):
            entry["other_pool"] += 1
    source_audit = []
    for source, entry in sorted(agg.items(), key=lambda kv: -kv[1]["raw"]):
        final_n = int(final_by_source.get(source, 0))
        if final_n > 0 or entry["focus"] > 0:
            source_audit.append({"dataset": source, **entry,
                                 "final_rows": final_n})

    out = {
        "raw_labels": n_raw,
        "excluded_is_test": n_test,
        "excluded_null_classification_label": n_null,
        "with_classification_label": len(labeled),
        "mapped_focus": len(focus),
        "mapped_focus_by_class": {CLASS_NAMES[k]: int(v) for k, v in sorted(collections.Counter(m for m in focus if m >= 0).items())},
        "other_pool": len(other_pool),
        "other_sampled": n_other,
        "kept_before_missing_feature_files": keep_before_missing,
        "final_rows_in_csv": int(len(csv)),
        "final_class_counts": {CLASS_NAMES[k]: int(v) for k, v in final_counts.items()},
        "missing_feature_rows": int(keep_before_missing - len(csv)),
        "source_datasets_in_csv": int(csv["source_dataset"].nunique()),
        "source_dataset_counts": csv["source_dataset"].value_counts().sort_index().to_dict(),
        "source_dataset_audit": source_audit,
        "other_datasets_raw": n_raw - sum(x["raw"] for x in source_audit),
        "top_other_raw_labels": collections.Counter(csv.loc[csv.crop_class == 3, "raw_label"].astype(str)).most_common(20),
    }
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    json.dump(out, open(a.out, "w", encoding="utf-8"), indent=1, ensure_ascii=False)
    print(json.dumps(out, indent=1, ensure_ascii=False)[:2000])

if __name__ == "__main__":
    main()
