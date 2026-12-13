"""Acquisition protocol summary (CBCT and CT) for the patients used, from the dataset spreadsheet."""
import json
from pathlib import Path

import pandas as pd

ov = Path("data/synthrad2023/Task2/brain/overview/2_brain_train.xlsx")
ids = json.loads(Path("results/cohort.json").read_text())["patients"]
out = {}
for sheet in ("CBCT", "CT"):
    df = pd.read_excel(ov, sheet_name=sheet)
    df = df[df["ID"].isin(ids)].copy()
    df["centre"] = df["ID"].str[2]
    out[sheet] = {}
    for z, g in df.groupby("centre"):
        out[sheet][z] = {
            "n": int(len(g)),
            "model": sorted({f"{a} {b}" for a, b in zip(g["Manufacturer"], g["ManufacturerModelName"])
                             if str(a) != "nan"}) or ["not recorded"],
            "kvp": sorted({float(v) for v in g["KVP"] if str(v) != "empty"}),
            "slice_thickness_mm": sorted({float(v) for v in g["SliceThickness"] if str(v) != "empty"}),
        }
Path("results/protocols.json").write_text(json.dumps(out, indent=1))
print(json.dumps(out, indent=1))
