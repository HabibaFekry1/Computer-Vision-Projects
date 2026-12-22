# Project 04: Egyptian Currency Coin Counter & Sorter

**Catalog no. 4 | Tier 1 – Foundational | CSE381 Computer Vision, MSA University, Fall 2026**

Counts Egyptian coins in one photo, recognises each denomination and adds up the total value.

> **Data status:** the coin photos are simulated from the real coin sizes and colours. Two backgrounds come from my own photos. Photos of real coins have not been tested yet.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

Counting loose change by hand is slow. The goals are to find every coin, even when coins touch, measure its **real size in millimetres**, and calculate the total. The difficulty is that neighbouring coin types differ by only 2 mm.

| Coin | Diameter | Look |
|---|---|---|
| 25 piastres | 21 mm | Silver-coloured |
| 50 piastres | 23 mm | Brass-coloured |
| 1 pound | 25 mm | Brass centre, silver ring |

## 2. Dataset

30 photos with 267 coins from `src/make_dataset.py`: 12 for tuning, 18 for the test. Conditions: plain, crowded (touching coins), tilted camera, uneven light, textured background, warm light.

Each photo contains a white card of standard bank-card size (85.60 × 53.98 mm) as the reference object.

## 3. Pipeline

1. **Reference card:** find the largest bright, colourless rectangle with the right shape.
2. **Homography** from the card to millimetres. A tilted photo becomes an overhead view with a known scale.
3. **Gaussian blur and `HoughCircles`** with radius limits taken from the real coin sizes.
4. **Diameter refinement (added):** 72 rays look for the outer border and a circle is fitted by least squares.
5. **Classification** by diameter, plus metal colour of centre and ring (catalog stretch goal). The white card also corrects the white balance.
6. **Total value.**

## 4. Hyperparameter experiments (12 tuning photos)

| Exp. | Parameter | Tested | Finding |
|---|---|---|---|
| E1 | Votes, `param2` | 15–60 | At 15, false circles appear between touching coins. 20–60 are equal. |
| E2 | Gaussian kernel | 3, 5, 7, 11, 15 | 15 starts to lose coins. |
| E3 | Minimum distance | 0.3–1.2 of the smallest coin | 1.2 deletes touching coins (recall 97 %). |
| E4 | Canny, `param1` | 60, 120, 200, 300 | Recall is 87 % at 300, because dark coins lose their edge. |

**Final:** kernel 7, `param1` 120, `param2` 30, minimum distance 0.85. These values are in the middle of the stable range. All numbers: [`experiments/`](experiments).

![Votes](screenshots/E1_votes.jpg)
![Blur](screenshots/E2_blur.jpg)

## 5. Results (18 test photos, 164 coins)

| Method | Coins found | Denomination accuracy | Mean value error |
|---|---|---|---|
| A. Radius from Hough | 100 % | 75.0 % | 1.04 EGP |
| B. Refined radius | 100 % | 98.8 % | 0.08 EGP |
| C. Hough radius + colour | 100 % | 81.7 % | 0.79 EGP |
| **D. Refined radius + colour** | **100 %** | **98.8 %** | **0.08 EGP** |

16 of 18 photos were completely correct. No false coins were found.

![Results](screenshots/results_test_photos.jpg)

**The main lesson:** `HoughCircles` is good at *finding* coins but not at *measuring* them. Its radius errors are as large as the difference between coin types.

![Diameters](screenshots/E5_diameters.png)

## 6. Is the colour check useful?

With perfect calibration it changes nothing. Experiment E6 therefore adds a calibration error, as a slightly wrong card size would:

| Size error | Diameter only | Diameter + colour |
|---|---|---|
| −6 % | 27 % | 63 % |
| −4 % | 27 % | **100 %** |
| +4 % | 100 % | 100 % |
| +6 % | 100 % | 100 % |

So colour works as a safety net. The result is not symmetric because the refined diameter is about **0.5 mm too small** in general (see the chart), so positive errors are partly cancelled.

## 7. Creative features

- Tilt correction and scale from one bank-size card.
- Diameter refinement, with a measured before-and-after comparison.
- "?" mark on uncertain coins.
- App with live settings and value table.

## 8. Limitations

- Simulated coins: real ones have wear, glare and different designs on each side. Results on real photos will be lower.
- The older 25-piastre (25 mm) and 50-piastre (about 25 mm) coins are not supported.
- The refinement was improved after looking at results on earlier simulated sets. The final test photos were generated afterwards with a new random seed.
- The 0.5 mm bias is not corrected.
- The card must be white, flat and fully visible.

**Next step:** photograph 25 pt, 50 pt and 1 EGP coins next to a white card and measure again.

## 9. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/count.py photo.jpg
python src/make_dataset.py && python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13.

## 10. References

- Coin sizes: [uCoin, Egypt](https://en.ucoin.net/catalog/?country=egypt) and [Numista](https://en.numista.com/13799).
- OpenCV documentation, `HoughCircles` (Hough gradient method).
- ISO/IEC 7810, ID-1 card size.
