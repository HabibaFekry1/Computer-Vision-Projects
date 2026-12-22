# Project 06: Sports Court Line Detector & Top-Down Tactical View

**Catalog no. 6 | Tier 1 – Foundational | CSE381 Computer Vision, MSA University, Fall 2026**

Turns a photo of a basketball court from the stands into a top-down view and shows where players stand, in metres.

> **Data status:** the 24 photos are simulated from the official FIBA court size, so the true camera position is known. Photos of a real court have not been tested yet.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

Coaches think in top-down diagrams, but cameras see a slanted view. The goals are to find the court lines without any clicks, match them with the known 28 × 15 m court, and project positions onto a tactical board.

## 2. Dataset

24 photos from `src/make_dataset.py` (8 for tuning, 16 for the test): full and half court, four floor colours, and four conditions:

- **clean**
- **players** that hide parts of the lines
- **worn** paint
- **uneven** light with a lamp reflection

## 3. Pipeline

1. **White-line mask:** a top-hat filter keeps only thin bright structures.
2. **`HoughLinesP`**, then short segments are merged into full lines.
3. **Two families:** lines along the court (flat in the photo) and across it (steep).
4. **Template matching:** two lines of each family are assigned to two court lines, giving four corner points and a homography. All assignments are tested together with NumPy.
5. **Score:** share of the template that lies on white lines × share of white lines explained by the template.
6. **Refinement:** least squares moves the template onto the centre of the painted lines.
7. **`warpPerspective`** to the top view, and projection of clicked players (stretch goal).

**Why step 5 needs both parts:** a small wrong court can lie perfectly on a few lines. It is rejected because it leaves many other lines unexplained.

## 4. Metrics

- **Error in metres:** mean distance between true and estimated position of the visible court markings.
- **Success rate:** share of photos with a mean error below 0.30 m (fixed before the experiments).

## 5. Hyperparameter experiments (8 tuning photos)

| Exp. | Parameter | Success rate |
|---|---|---|
| E1 | White threshold | 5: 75 %, **8: 100 %**, 14: 88 %, 22: 88 %, 35: 38 % |
| E2 | Top-hat size | 5: 88 %, 9: 88 %, **13: 100 %**, 21: 75 %, 35: 50 % |
| E3 | Hough votes | 20–120: 100 % |
| E4 | Minimum line length | 20–130: 100 % |

- **Threshold too high:** worn and distant lines disappear. **Too low:** wood grain looks like lines.
- **Top-hat too large:** floorboards and key-area edges pass the filter.
- Hough settings hardly matter, because matching rejects false lines later.
- With 8 photos, one photo is 12.5 points, so small differences are uncertain.

![White threshold](screenshots/E1_white_threshold.jpg)
![Top-hat size](screenshots/E2_tophat.jpg)

**Final:** threshold 8, top-hat 13, votes 50, minimum length 45, maximum gap 25.

## 6. Results (16 test photos)

| Method | Success rate | Median error |
|---|---|---|
| Straight lines only | 62.5 % | 0.060 m, 1.4 px |
| + circles and three-point lines | 75.0 % | 0.060 m, 1.4 px |
| **+ refinement** | **81.3 % (13/16)** | **0.023 m, 0.4 px** |

![Results](screenshots/results_test_photos.jpg)

- When a photo is solved, the mean error is only **2.4 cm**.
- Half court: 6 of 6. Full court: 7 of 10, because far lines are only one or two pixels wide.
- **Confidence below 0.40** flagged all 3 failures and also 2 correct photos.
- A photo takes about 1.4 seconds.

Refinement first made results slightly worse: inside a thick painted line, every position looked equally good. Using the line centre (skeleton) solved this.

All values: [`evaluation.csv`](evaluation.csv), [`experiments/`](experiments).

## 7. Creative features

- Fully automatic matching, without clicking corners.
- Player positions in metres on a tactical board.
- Confidence warning and fitted-court overlay, so errors are easy to see.

## 8. Limitations

- Simulated courts have no advertising, second sport's lines, crowd or lens distortion. Real gyms will be harder.
- The photo must be taken from a long side, with at least two lines along and two across the court visible.
- **Left and right cannot be distinguished** by lines alone, because the court is symmetric.
- Players are clicked, not detected, and only feet on the floor are projected correctly.
- The detection method was improved while looking at results on these photos, so new photos may give a lower success rate.

**Next step:** photograph the MSA court from the stands and mark four known points to measure the real error.

## 9. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/view_court.py photo.jpg 640,410 820,395      # two players
python src/make_dataset.py && python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13.

## 10. References

- FIBA Official Basketball Rules, court dimensions.
- D. Farin et al., "Robust Camera Calibration for Sport Videos Using Court Models", 2004.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2004.
