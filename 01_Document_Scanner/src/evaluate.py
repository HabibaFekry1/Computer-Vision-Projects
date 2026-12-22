"""Compare the untuned baseline with the final configuration on every image.

Writes evaluation.csv.   Usage:  python src/evaluate.py
"""
from dataclasses import replace

import pandas as pd

from experiments import BASE, ROOT, dataset, run, summarise
from scanner import Config

SYSTEMS = {
    "A baseline (contour, 50/150)": replace(BASE, method="contour"),
    "B tuned values, contour only": Config(method="contour"),
    "C Hough stage, untuned values": BASE,
    "D final (Hough stage + tuned)": Config(),
}


def main():
    df = run([(p, c, cfg, dict(system=name)) for name, cfg in SYSTEMS.items() for p, c in dataset()])
    df.round(4).to_csv(ROOT / "evaluation.csv", index=False)
    print(summarise(df, ["system"]).to_string(index=False))
    final = df[df.system.str.startswith("D")]
    print(summarise(final, ["condition"]).to_string(index=False))
    print(final[["document", "condition", "corner_error", "iou", "success", "confidence", "warned"]].round(3).to_string())
    print("\nDoes the warning catch failures? (rows: success, columns: warned)")
    print(pd.crosstab(df.success, df.warned))
    print(pd.crosstab(final.success, final.warned))


if __name__ == "__main__":
    main()
