# Project 01: Automatic Document & ID Scanner

**Catalog no. 1 | Tier 1 – Foundational | CSE381 Computer Vision, MSA University, Fall 2026**

Turns an angled phone photo of a page into a flat, clean scan, and says when the result should not be trusted.

![Pipeline stages](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

A page photographed by phone is tilted, unevenly lit and surrounded by clutter. The goal is to:

1. find the four page corners without user clicks,
2. remove the perspective distortion,
3. produce a readable black-and-white scan,
4. detect unreliable results instead of silently saving a bad scan.

**Who it helps:** students digitising notes, and the department when digitising printed teaching material.

## 2. Dataset

| Set | Images | Source |
|---|---|---|
| `dataset/original` | 4 | My own phone photos |
| `dataset/simulated` | 18 | Generated from those 4 photos by `src/make_variants.py` |

**The simulated images are not new photographs.** They apply a known shadow, low light with noise, defocus, 15° rotation or strong tilt, so the true corners can be calculated exactly. The cut-off page gets no rotation or tilt, because its missing part cannot be recreated.

| Photo | What makes it difficult |
|---|---|
| `notebook_cover` | Spiral binding, two-colour cover, other papers around it |
| `notes_tricks` | Curved top edge, torn corner, about 30 ruled lines |
| `notes_pipeline` | Keyboard and wood grain in the background, bent bottom edge |
| `assignment_page` | Patterned fabric; the top of the page is **outside the photo** |

**Ground truth:** `dataset/ground_truth.csv` holds the four corners of each original. They were marked on enlarged crops with the help of an AI assistant. They can be checked or re-marked with `python src/annotate.py dataset/original`.

## 3. Pipeline

| Step | Technique | Why |
|---|---|---|
| 1 | Resize to 1000 px, grayscale | Kernel sizes and thresholds mean the same for every photo |
| 2 | Gaussian blur | Removes paper texture before gradients are computed |
| 3 | Canny | Finds strong gradients; hysteresis keeps weak edges connected to strong ones |
| 4a | Contours, convex hull, `approxPolyDP` | Required method: largest outline that simplifies to 4 corners |
| 4b | Hough lines and their intersections | Stretch goal: works when the outline is broken or joined to clutter |
| 5 | Homography (Direct Linear Transform) | Maps the 4 corners to a rectangle |
| 6 | `warpPerspective` | Produces the flat page |
| 7 | Adaptive threshold | Compares each pixel with its neighbourhood, so shadows do not turn black |

The homography is written from scratch in `scanner.py` with point normalisation and SVD. A test checks that it matches OpenCV.

### Why the Hough stage was needed

The contour method alone found **4 of 22** pages. In these photos the page edge touches a spiral, a keyboard or fabric lines, so Canny joins them into one shape that no longer has four corners.

A plain Hough transform has the opposite problem: lined paper gives about 30 strong false lines. Three decisions solved this:

- **Two-sided colour test.** A real page border has different colours on its two sides. A ruled line has the same paper on both sides, so it is rejected.
- **Photo frame as a candidate side.** This handles pages that run out of the picture. It gets a low score (0.2), so a real edge always wins.
- **Border padding that repeats pixels.** A constant black border created a false edge around the whole photo, and the photo itself was detected as the page.

![Baseline and final](screenshots/baseline_vs_final.jpg)

## 4. Metrics

| Metric | Meaning |
|---|---|
| Corner error | Mean distance between detected and true corners, as % of the image diagonal |
| IoU | Shared area of detected and true page / their combined area (1 = perfect) |
| Success rate | Share of images with IoU of at least 0.90 (limit fixed before the experiments) |
| Character error rate (CER) | Edits needed to correct the OCR text / length of the true text |

## 5. Hyperparameter experiments

E1–E4 change one parameter and keep the others at the starting point (kernel 5, Canny 50/150, epsilon 2 %, minimum area 10 %). All 22 images are used each time.

| Exp. | Parameter | Values: success rate with Hough stage | Observation |
|---|---|---|---|
| E1 | Gaussian kernel | 3: 68 %, 5: 68 %, 7: 64 %, 9: 45 % | At Canny 50/150, a large kernel erases weak page edges |
| E2 | Canny low/high | 10/30: 82 %, 20/60: 91 %, 30/90: 91 %, 50/150: 68 %, 75/200: 59 %, 100/200: 50 %, 150/300: 23 % | **The most important parameter** |
| E3 | Contour epsilon | 68 % for 1, 2, 3 and 5 % | No effect with the Hough stage; contour only: 14, 18, 23, 18 % |
| E4 | Minimum area | 5, 10, 20 %: 68 %; 40 %: 64 % | Little effect; the pages fill most of the photo |

![Success rate per parameter](screenshots/E1_E4_success_rate.png)

**E2 on one photo.** Low thresholds keep texture; high thresholds lose the page border.

![Canny experiment](screenshots/E2_canny.jpg)

<details><summary>E1, E3 and E4 comparison images</summary>

![Blur](screenshots/E1_blur.jpg)
![Epsilon](screenshots/E3_epsilon.jpg)
![Minimum area](screenshots/E4_min_area.jpg)

</details>

### E5: blur and Canny together

The two interact: more blur weakens gradients, so it needs lower thresholds. A 4 × 7 grid was therefore tested.

![Grid search](screenshots/E5_grid.png)

### E6: adaptive threshold

Tesseract read the six printed heading lines of `assignment_page` in four conditions.

| Block size | C | Mean CER | CER without defocus |
|---|---|---|---|
| 11 | 20 | 48.2 % | 31.0 % |
| 31 | 10 | 21.7 % | 4.4 % |
| **51** | **10** | **21.4 %** | **4.6 %** |
| 81 | 20 | 21.6 % | 3.6 % |
| Global Otsu | – | 24.2 % | 5.7 % |

A small block with a large C breaks the letters apart; a small C keeps noise. Blocks 31, 51 and 81 are nearly tied: one character is about 0.5 % of this text, so the differences between them are not meaningful.

![Threshold experiment](screenshots/E6_threshold.jpg)

All values are in [`experiments/`](experiments).

## 6. Final configuration

| Gaussian kernel | Canny | Epsilon | Minimum area | Block size | C |
|---|---|---|---|---|---|
| 7 | 20 / 60 | 2 % | 10 % | 51 | 10 |

**Why:** rule set in the code: highest success rate, then highest mean IoU. Kernel 7 with Canny 20/60 is best on both. It is also inside the tested range, not at its edge.

- **Thresholds too high:** low-contrast page edges disappear.
- **Thresholds too low:** texture creates false lines.
- **Cost:** the Hough stage takes about 450 ms per photo, against about 30 ms for contours only.

## 7. Results

| System | Success rate | Mean IoU | Median corner error |
|---|---|---|---|
| A. Baseline: contour, 50/150 | 18 % (4/22) | 0.298 | 4.69 % |
| B. Contour with tuned values | 18 % (4/22) | 0.350 | 24.51 % |
| C. Hough stage, untuned | 68 % (15/22) | 0.923 | 1.55 % |
| **D. Final: Hough stage, tuned** | **95 % (21/22)** | **0.962** | **1.12 %** |

All 4 original photos pass. Per-image values are in [`evaluation.csv`](evaluation.csv).

![Results](screenshots/results_original_photos.jpg)

### Does it generalise?

The 95 % was measured on the images used for tuning, so it is optimistic. In a fairer check, the kernel and Canny values were chosen on three documents and tested on the fourth:

| Held-out document | Chosen kernel, Canny | Success |
|---|---|---|
| notebook_cover | 9, 20/60 | 4/6 |
| notes_tricks | 9, 10/30 | 5/6 |
| notes_pipeline | 5, 20/60 | 5/6 |
| assignment_page | 7, 20/60 | 4/4 |
| **Total** | | **18/22 (82 %)** |

**82 % is the more realistic figure**, and even this is somewhat optimistic because the detector was designed while looking at these four photos.

![Robustness](screenshots/robustness_simulated.jpg)

## 8. Creative features

- **Confidence score and failure warning.** It combines edge support on all four sides, the weakest side and the corner angles. Across the four systems above, 42 of 44 failed detections were flagged. The cost is false alarms: the final system also warned on 6 of its 21 correct results, 4 of them the page that really is cut off.
- **Manual rescue.** The app lets the user correct the corners.
- **Pipeline explorer.** Every stage updates live with the sliders.
- **Batch mode.** A folder of photos becomes one searchable PDF.

![Application](screenshots/app_manual_corners.png)

## 9. Limitations

- Only four real photos of paper documents. **No ID card has been tested yet.**
- A homography assumes a flat page. Curled edges leave some background or cut a little of the page.
- One unflagged failure remains: `notebook_cover` rotated (IoU 0.892, confidence 0.62). The detector chose a line inside the cover.
- Defocused text stays unreadable (CER above 65 % in every setting).
- Writing from the back of thin paper appears in the scan.
- E6 uses printed text from a single page.

**Next steps:** photograph an ID card and more documents, correct curled pages, reduce show-through.

## 10. Installation and use

Python 3.13, from this folder:

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
pip install -r requirements.txt

streamlit run app.py                     # interactive app
python src/scan.py dataset/original      # batch scan to results/
python -m pytest tests                   # tests
```

A searchable PDF and experiment E6 also need the [Tesseract](https://github.com/tesseract-ocr/tesseract) program on the PATH. Without it, the PDF contains images only.

To reproduce the experiments:

```bash
python src/make_variants.py
python src/experiments.py
python src/evaluate.py
python src/figures.py
```

| File | Purpose |
|---|---|
| `src/scanner.py` | The full pipeline |
| `src/experiments.py`, `src/evaluate.py` | Parameter search and final comparison |
| `src/metrics.py`, `src/figures.py` | Metrics and comparison images |
| `src/scan.py`, `app.py` | Batch tool and interactive app |
| `src/annotate.py` | Marking true corners |

## 11. References

- J. Canny, "A Computational Approach to Edge Detection", IEEE TPAMI, 1986.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, Cambridge University Press, 2004 (normalised DLT).
- CSE381 Capstone & Portfolio Project Catalog, project 1.
- OpenCV documentation. No public dataset was used.
