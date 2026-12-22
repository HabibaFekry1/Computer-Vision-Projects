"""Tune on 8 sheets, test once on 16 others.   Usage:  python src/experiments.py"""
from dataclasses import replace
from multiprocessing import Pool

import cv2
import pandas as pd

from grader import Settings, read_sheet
from template import QUESTIONS, ROOT

EXP = ROOT / "experiments"
TRUTH = pd.read_csv(ROOT / "dataset" / "ground_truth.csv", dtype=str)
KEY = (ROOT / "dataset" / "answer_key.txt").read_text().strip()
BEST = Settings()


def score(job):
    name, value, s, r = job
    x = read_sheet(cv2.imread(str(ROOT / "dataset" / "photos" / r["image"])), s)
    base = dict(experiment=name, value=str(value), image=r["image"], style=r["style"], light=r["light"], questions=QUESTIONS)
    true_score = sum(a == k for a, k in zip(r["answers"], KEY))
    if x is None:
        return dict(base, read=False, correct=0, number_ok=False, wrong_unflagged=0, flagged=QUESTIONS, true_score=true_score, score=0, score_error=true_score)
    bad = [q for q in range(QUESTIONS) if x["answers"][q] != r["answers"][q]]
    got = sum(a == k for a, k in zip(x["answers"], KEY))
    return dict(base, read=True, correct=QUESTIONS - len(bad), number_ok=x["student"] == r["student"],
                wrong_unflagged=sum(q + 1 not in x["review"] for q in bad), flagged=len(x["review"]),
                true_score=true_score, score=got, score_error=abs(got - true_score))


def summary(df, by):
    g = df.groupby(by, sort=False)
    return pd.DataFrame(dict(sheets=g.size(), markers_found=g.read.mean(), answer_accuracy=g.correct.sum() / g.questions.sum(),
                             student_number_accuracy=g.number_ok.mean(), exact_scores=g.score_error.apply(lambda e: (e == 0).mean()),
                             wrong_without_warning=g.wrong_unflagged.sum(), review_share=g.flagged.sum() / g.questions.sum())).round(4)


def main():
    EXP.mkdir(exist_ok=True)
    rows = TRUTH.to_dict("records")
    tune, test = ([r for r in rows if r["split"] == s] for s in ("tune", "test"))
    plan = [("E1 constant C", v, replace(BEST, C=v)) for v in (10, 25, 40, 55, 70, 90, 110)]
    plan += [("E2 fill limit", v, replace(BEST, fill=v)) for v in (.15, .25, .35, .45, .55, .65, .8)]
    plan += [("E3 block size", v, replace(BEST, block=v)) for v in (15, 31, 61, 101, 151)]
    plan += [("E4 measured radius", v, replace(BEST, inner=v)) for v in (.4, .6, .75, .9, 1.1)]
    with Pool() as p:
        a = pd.DataFrame(p.map(score, [(*x, r) for x in plan for r in tune], chunksize=2))
        b = pd.DataFrame(p.map(score, [("test", "final", BEST, r) for r in test]))
    a.to_csv(EXP / "tuning_raw.csv", index=False)
    s = summary(a, ["experiment", "value"])
    s.to_csv(EXP / "tuning_summary.csv")
    print(s.to_string())
    b.drop(columns=["experiment", "value"]).to_csv(ROOT / "evaluation.csv", index=False)
    for by in ("experiment", "style", "light"):
        s = summary(b, [by])
        s.to_csv(EXP / f"test_by_{by if by != 'experiment' else 'all'}.csv")
        print(s.to_string())


if __name__ == "__main__":
    main()
