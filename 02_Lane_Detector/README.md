# Project 02: Ring-Road Lane & Vehicle-Edge Detector

**Catalog no. 2 | Tier 1 – Foundational | CSE381 Computer Vision, MSA University, Fall 2026**

Finds the left and right lane lines in dashcam video and warns when the car leaves the lane centre. Every decision can be explained, unlike in a neural network.

> **Data status:** tested on three real highway clips published by Udacity (California). Night is simulated. Cairo Ring Road footage has not been tested yet.

![Result on the most difficult clip](screenshots/challenge.gif)

## 1. Problem and objectives

A safety system must be auditable: a regulator should be able to follow each step. The goals are to detect both lines in every frame, keep them stable between dashes, and report how far the car is from the lane centre.

## 2. Dataset

[Udacity CarND-LaneLines-P1](https://github.com/udacity/CarND-LaneLines-P1) (MIT licence, included):

| Clip | Frames | Difficulty |
|---|---|---|
| `solidWhiteRight` | 221 | Dashed left line |
| `solidYellowLeft` | 681 | Yellow line, short dashes |
| `challenge` | 251 | Curve, tree shadows, yellow line on light concrete |

**Ground truth:** the line position was read by hand, with the help of an AI assistant, at two image rows in 30 frames (88 points). The first five frames of each clip are for tuning, the last five for the test.

## 3. Pipeline

1. **Resize** to 960 × 540.
2. **Paint channel (added):** highlights white and yellow paint.
3. **Gaussian blur** and **Canny.**
4. **Trapezoid mask:** keeps only the road ahead.
5. **`HoughLinesP`** finds short line segments.
6. **Slope separation:** negative slope = left, positive = right; flat segments are dropped.
7. **One line per side**, fitted with length weights and outlier removal.
8. **Temporal smoothing:** new line = 25 % new frame + 75 % previous line. A lost line is kept for up to 12 frames.
9. **Lane departure:** offset from the centre in metres (stretch goal).

![Pipeline](screenshots/pipeline_stages.jpg)

## 4. Metrics

- **Correct point:** within 20 pixels of the true position (about 13 cm on the road at the lower row).
- **Recall:** correct points / all annotated points. **Precision:** correct points / all predicted points.
- **Jitter:** mean movement of the line between two frames. Lower is calmer.

## 5. Hyperparameter experiments

On the tuning frames nearly every setting found all points, so the mean error and jitter decide.

| Exp. | Parameter | Mean error in pixels |
|---|---|---|
| E1 | Canny | 20/60: 2.9, 30/90: 3.0, **50/150: 2.2**, 100/200: 2.5, 150/300: 2.0 |
| E2 | Gaussian kernel | 3: 2.7, **5: 2.2**, 9: 2.2, 15: 2.1 |
| E3 | Top of trapezoid | 0.55: 2.2, **0.61: 2.2**, 0.65: 2.7, 0.70: 2.9 |
| E4 | Hough votes | 10: 3.5, 20: 2.8, 40: 2.8, **60: 2.2**, 90: 2.4 |
| E5 | Maximum gap | 5: 2.6, 20: 2.2, **40: 2.2**, 80: 2.3, 150: 2.1 |
| E7 | Hold frames | 0: only 91 % of points found, **5 or more: 100 %** |

- Differences below 1 pixel are smaller than the precision of the hand-read positions. **The method is robust; no single value is critical in daylight.**
- Kernel 5 was kept although 9 is equally good by day: in a separate check at simulated night, kernel 9 found only 54 % of the points and kernel 5 found all of them.

![Canny](screenshots/E1_canny.jpg)
![Trapezoid](screenshots/E3_trapezoid.jpg)

**E6 smoothing** is a real trade-off:

| Alpha | Mean error | Jitter |
|---|---|---|
| 0.05 | 4.1 px (reacts too slowly) | 0.4 px |
| **0.25** | **2.2 px** | **1.4 px** |
| 1.0 (off) | 3.0 px | 6.3 px |

![Smoothing](screenshots/E6_smoothing.png)

## 6. Results (15 test frames, 45 points)

| System | Recall | Mean error | Both lines visible | Jitter |
|---|---|---|---|---|
| Gray Canny, no smoothing | 97.8 % | 3.2 px | 76.7 % | 5.9 px |
| Gray Canny + smoothing | 100 % | 2.9 px | 98.6 % | 1.2 px |
| **Paint channel + smoothing** | **100 %** | **2.9 px** | **99.1 %** | **1.4 px** |
| Gray + smoothing, night | **0 %** | – | 0 % | – |
| **Paint channel + smoothing, night** | **95.6 %** | **3.3 px** | **93.9 %** | **1.1 px** |

Precision was 100 % in every case that found lines.

**In daylight the paint channel is not needed. In the dark it decides everything:** the contrast of the gray image falls below the Canny thresholds, while the paint channel amplifies the lines.

![Input channel](screenshots/E0_input_channel.jpg)

Processing takes about 10 ms per frame, fast enough for live video. Full video: [`results/challenge_lanes.mp4`](results/challenge_lanes.mp4). All values: [`evaluation.csv`](evaluation.csv).

## 7. Creative features

- Paint channel with a measured day and night comparison.
- Lane-departure warning in metres.
- App with frame slider, parameter sliders and a darkness slider.

## 8. Limitations

- Lines are straight, so sharp curves are only approximated.
- The slope limits and the trapezoid fit this camera position; another camera needs new values.
- The offset assumes a 3.7 m lane and a centred camera.
- Simulated night has no headlights, glare or reflections.
- Faded or missing markings, as on some Cairo roads, will fail.
- Vehicles are not detected. Their edges are removed by the mask and the slope test.

**Next step:** safe passenger-recorded or mounted-camera footage from the Ring Road.

## 9. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/detect_video.py dataset/videos/challenge.mp4 --out results/lanes.mp4
python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13.

## 10. References

- J. Canny, "A Computational Approach to Edge Detection", 1986.
- J. Matas, C. Galambos and J. Kittler, "Robust Detection of Lines Using the Progressive Probabilistic Hough Transform", 2000.
- Udacity, CarND-LaneLines-P1 (MIT licence, see `dataset/LICENSE_udacity.txt`).
