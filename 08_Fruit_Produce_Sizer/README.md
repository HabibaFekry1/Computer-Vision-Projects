# Project 08: Photogrammetric Fruit & Produce Sizer

**Catalog no. 8 | Tier 2 – Intermediate | CSE381 Computer Vision, MSA University, Fall 2026**

Measures the length and width of fruit and vegetables in millimetres from one photo with a bank-size card.

> **Data status:** the produce photos are 3D-simulated, which gives exact true sizes. Calibration was also run on 13 real chessboard photos from OpenCV's samples. My own produce photos with ruler measurements are still to be added.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

Produce is priced by size grade, and measuring by hand is slow. The goals are to calibrate the camera once, find the scale from a known object, separate the produce from the table, and measure within about 1 mm.

**The hidden difficulty:** the card lies flat on the table, but the widest part of a fruit is several centimetres above it. It is closer to the camera, so it looks bigger. A flat scale therefore overestimates size.

## 2. Dataset

| Set | Content |
|---|---|
| `photos` | 24 images, 96 items (tomato, lemon, orange, date, cucumber): 8 images for tuning, 16 for the test |
| `calibration` | 12 chessboard views from the same virtual camera |
| `calibration_real` | 13 real chessboard photos from [OpenCV](https://github.com/opencv/opencv/tree/5.x/samples/data) (Apache 2.0) |

Conditions: overhead, tilted camera, uneven light, coloured table. The virtual camera has lens distortion, noise and shadows.

## 3. Pipeline

1. **Calibration** (Zhang's method): focal length, centre and lens distortion.
2. **Undistortion.**
3. **Reference card:** the bright rectangle with the right shape that is brighter than the table on all four sides.
4. **Camera pose** from the card with `solvePnP`: this gives the camera height above the table.
5. **Segmentation** with Otsu on the colour difference from the table, or GrabCut.
6. **Size:** the outline is back-projected as rays. An ellipsoid lying on the table is fitted so that every ray just touches its surface.
7. **Colour stage** of tomatoes from the median hue (stretch goal).

### Calibration results

| Camera | Photos | Reprojection error | Focal-length error |
|---|---|---|---|
| Simulated | 3 | 0.35 px | 0.67 % |
| Simulated | 5 | 0.36 px | 0.08 % |
| Simulated | 12 | 0.36 px | 0.03 % |
| Real (OpenCV) | 13 | 0.18 px | unknown true value |

A low reprojection error alone is not proof of a good calibration: with 3 photos it is just as low, but the focal length is worse.

![Calibration](screenshots/calibration.jpg)

## 4. Hyperparameter experiments (8 tuning photos)

MAE is the mean absolute error of the length.

| Exp. | Parameter | Results |
|---|---|---|
| E1 | Segmentation | Gray Otsu: 66 % of items found. **Colour Otsu: 100 %, 0.66 mm.** GrabCut: 100 %, 0.93 mm |
| E2 | Brightness weight | 0: 1.78 mm, 0.1: 2.21, 0.3: 0.85, **0.6: 0.66**, 1.0: 1.00 with 94 % found |
| E3 | Opening kernel | 3–25: 0.65–0.72 mm, almost no effect |
| E4 | Gaussian kernel | **3: 0.66**, 5: 0.69, 9: 0.78, 15: 0.96 mm |

- **Brightness weight** balances two errors. Too low: dark fruit sides look like the table. Too high: uneven light is mistaken for produce.
- **GrabCut** was not better. It included part of the shadow, so widths came out 1.1 mm too large on average.

![Segmentation](screenshots/E1_segmentation.jpg)
![Brightness weight](screenshots/E2_brightness_weight.jpg)

**Final:** colour Otsu, weight 0.6, blur 3, opening 9.

## 5. Results (16 test photos, 64 items)

| Size model | MAE length | MAE width | Worst error |
|---|---|---|---|
| Flat plane, no undistortion | 3.30 mm | 2.79 mm | 18.3 mm |
| Flat plane | 5.97 mm | 4.80 mm | 21.4 mm |
| Height formula | 1.78 mm | 1.19 mm | 13.3 mm |
| **3D ellipsoid fit** | **0.57 mm (1.0 %)** | **0.56 mm (1.3 %)** | **3.4 mm** |

![Size errors](screenshots/E5_size_error.png)
![Results](screenshots/results_test_photos.jpg)

- All 64 items were found, and all 14 tomatoes got the right colour stage.
- **Undistortion made the flat model worse.** Barrel distortion shrinks objects and height enlarges them, so the two errors partly cancelled. Correcting only one of them is not enough.
- Dates have the largest relative error (2–3 %), because a one-pixel border error matters more on a small dark object.

All values: [`evaluation.csv`](evaluation.csv), [`experiments/`](experiments).

## 6. Creative features

- 3D ellipsoid fit, which cut the length error about tenfold against the flat plane.
- Camera height reported from the card alone.
- Tomato colour stage, and small/large grading in the app.

## 7. Limitations

- Simulated fruit are perfect ellipsoids. Real produce has stems and bumps, so real errors will be larger.
- The fit assumes the height equals the width and that the item lies flat.
- Items must not touch each other or the card.
- The colour stage is only meaningful for tomatoes; the program does not recognise the type of produce.
- `camera.json` belongs to the simulated camera. **A new phone must be calibrated first.**

**Next step:** calibrate my phone, photograph real produce with a card, and compare with ruler measurements.

## 8. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/calibrate.py my_board_photos --cols 9 --rows 6 --square 25   # once per camera
python src/measure.py photo.jpg
python src/make_dataset.py && python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13.

## 9. References

- Z. Zhang, "A Flexible New Technique for Camera Calibration", IEEE TPAMI, 2000.
- C. Rother, V. Kolmogorov and A. Blake, "GrabCut", 2004.
- N. Otsu, "A Threshold Selection Method from Gray-Level Histograms", 1979.
