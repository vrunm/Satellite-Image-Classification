"""Run the live fetch-and-classify path on places with an obvious land type.

This is a sanity check of about 20 hand-picked spots, not an accuracy estimate.
"""
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from landcover import CLASSES  # noqa: E402
from satellite import RENDERINGS, fetch_chip  # noqa: E402

# (place, latitude, longitude, acceptable classes)
PLACES = [
    ("Paris centre", 48.8606, 2.3376, ["Residential", "Industrial"]),
    ("Berlin Neukoelln", 52.4811, 13.4350, ["Residential"]),
    ("London Walthamstow", 51.5830, -0.0200, ["Residential"]),
    ("Madrid Chamberi", 40.4350, -3.7040, ["Residential", "Industrial"]),
    ("Black Forest", 48.2000, 8.2000, ["Forest"]),
    ("Bialowieza forest", 52.7200, 23.8500, ["Forest"]),
    ("Swedish forest", 61.5000, 15.0000, ["Forest"]),
    ("Lake Geneva", 46.4500, 6.5500, ["SeaLake"]),
    ("Lake Balaton", 46.8500, 17.7500, ["SeaLake"]),
    ("North Sea", 54.5000, 4.0000, ["SeaLake"]),
    ("Lake Vaenern", 58.9000, 13.3000, ["SeaLake"]),
    ("Beauce fields", 48.2000, 1.7000, ["AnnualCrop", "PermanentCrop", "Pasture"]),
    ("Po valley fields", 45.0500, 10.9000, ["AnnualCrop", "PermanentCrop", "Pasture"]),
    ("East Anglia fields", 52.5500, 0.1000, ["AnnualCrop", "PermanentCrop", "Pasture"]),
    ("Friesland pasture", 53.0500, 5.7000, ["Pasture", "AnnualCrop"]),
    ("Rotterdam port", 51.9500, 4.0500, ["Industrial", "SeaLake", "River"]),
    ("Antwerp port", 51.2900, 4.3000, ["Industrial", "River"]),
    ("Danube in Bulgaria", 43.6900, 25.3500, ["River"]),
    ("Jaen olive groves", 37.8500, -3.7500, ["PermanentCrop"]),
    ("Medoc vineyards", 45.2000, -0.7600, ["PermanentCrop"]),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=Path, default=ROOT / "artifacts")
    out = parser.parse_args().out
    session = ort.InferenceSession(str(out / "landcover.onnx"), providers=["CPUExecutionProvider"])
    report = {}
    for rendering in RENDERINGS:
        rows, sheet = [], Image.new("RGB", (5 * 256, 4 * 290), "white")
        for i, (place, lat, lon, expected) in enumerate(PLACES):
            try:
                chip, day = fetch_chip(lat, lon, rendering)
            except Exception as err:  # report every place, whatever failed
                rows.append({"place": place, "error": f"{type(err).__name__}: {err}"})
                continue
            probs = session.run(None, {"image": chip[None]})[0][0]
            got = CLASSES[int(np.argmax(probs))]
            rows.append({"place": place, "date": day, "expected": expected, "predicted": got,
                         "score": round(float(probs.max()), 3), "ok": got in expected})
            x, y = i % 5 * 256, i // 5 * 290
            sheet.paste(Image.fromarray(chip).resize((256, 256), Image.NEAREST), (x, y))
            ImageDraw.Draw(sheet).text((x + 4, y + 262), f"{place}\n{got} {probs.max():.0%}",
                                       fill="black")
        sheet.save(out / f"map_check_{rendering}.png")
        report[rendering] = {"agree": sum(r.get("ok", False) for r in rows),
                             "places": len(PLACES), "results": rows}
    (out / "map_check.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(report, indent=1))


if __name__ == "__main__":
    main()
