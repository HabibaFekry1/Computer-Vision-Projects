# Project 03: Landmark & Campus Panorama Stitcher

**Catalog no. 3 | Tier 1 – Foundational | CSE381 Computer Vision, MSA University, Fall 2026**

Joins any number of overlapping photos into one wide image and finds their order automatically.

> **Data status:** tested on two public photo series and on overlapping views cut from my own photos. An MSA campus series still has to be photographed.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

One photo rarely shows a whole building or landscape. The goals are to stitch **three or more** photos, accept them in any order, hide the seams, and measure how accurate the alignment is.

## 2. Dataset

| Series | Photos | Source | Used for |
|---|---|---|---|
| boat | 6 | [opencv_extra](https://github.com/opencv/opencv_extra) test data, downloaded by script | Real panorama |
| budapest | 6 | same | Flat scene (scanned map) |
| simulated | 4 per series | Views cut from **my own photos** with tilt, brightness changes and noise, then shuffled | Exact accuracy, because the true homographies are known |

## 3. Pipeline

1. **SIFT** (or ORB) finds distinctive points.
2. **Matching with the ratio test:** a match is kept only if it is clearly better than the second-best candidate.
3. **RANSAC homography** for every pair of photos. A pair counts as overlapping only with enough inliers.
4. **Automatic order:** the strongest pairs form a tree, and its middle photo becomes the reference, so errors add up over fewer steps.
5. **Inverse warping** onto a plane, or onto a **cylinder** for wide views. The focal length is estimated from the homographies.
6. **Exposure correction** and **multi-band blending**.
7. **Cropping** to a clean rectangle.

In the matching picture, RANSAC rejects the ice on the water and its reflections: they moved between the photos.

**Why a cylinder?** On a plane, photos far from the centre are stretched more and more; six photos in a half circle cannot be drawn at all. On a cylinder, turning the camera is a simple shift.

## 4. Metrics

- **Inlier ratio:** share of matches that agree with the homography.
- **Reprojection error (RMSE):** distance of the inliers after alignment, in pixels.
- **True error:** distance to the known correct position (simulated series only).
- **Success:** all photos linked and every neighbouring pair within 3 pixels.
- **Seam visibility:** extra brightness step at photo borders; near or below 0 means invisible.

## 5. Hyperparameter experiments (9 tuning series)

| Exp. | Setting | Success | Median true error | Inlier ratio |
|---|---|---|---|---|
| E1 | **SIFT** | **100 %** | **0.05 px** | 89 % |
| E1 | ORB | 78 % | 0.72 px | 90 % |
| E2 | Ratio 0.50 | 100 % | 0.07 px | 99 % |
| E2 | **Ratio 0.75** | 100 % | 0.05 px | 89 % |
| E2 | Ratio 0.99 (almost off) | 78 % | 0.05 px | 47 % |
| E3 | RANSAC 0.5 / **3** / 25 px | 100 % | 0.08 / **0.05** / 0.07 px | 79 / 89 / 90 % |
| E5 | 200 / 1000 / **4000** features | 33 / 67 / **100 %** | – | – |

![Matching](screenshots/E1_E2_matching.jpg)

**A high inlier ratio alone is misleading.** ORB has the same ratio as SIFT, but its true error is more than ten times larger, because ORB points are located less precisely.

### E4: how much overlap is needed?

![Overlap](screenshots/E4_overlap.png)

With SIFT, 30 % was enough and 20 % failed in a third of the series. The recommended **40 % leaves a safety margin**.

### E6: blending

| Method | Seam visibility: boat | budapest |
|---|---|---|
| No blending, no exposure correction | 1.19 | 3.46 |
| No blending, with exposure correction | 0.83 | 3.35 |
| Feather | 0.04 | −0.21 |
| **Multi-band** | **−0.07** | **−0.37** |

![Blending](screenshots/E6_blending.jpg)

**Final settings:** SIFT with 4000 features, ratio 0.75, RANSAC 3 px, multi-band with 5 bands, exposure correction.

## 6. Results

| Test | Result |
|---|---|
| 12 new simulated series, SIFT | 12/12 aligned, true error 0.06 px |
| Same series, ORB | 10/12 aligned, 0.62 px |
| boat, 6 real photos | All used, 87 % inliers, RMSE 0.62 px |
| budapest, 6 scans | All used, 89 % inliers, RMSE 0.96 px |

Six photos take about 3 seconds. Full images: [`results/`](results). All values: [`evaluation.csv`](evaluation.csv), [`experiments/`](experiments).

![Order detection](screenshots/order_detection.jpg)
![Map](screenshots/result_map.jpg)

## 7. Creative features

- N photos in any order (stretch goal); photos that do not belong are reported and left out.
- Automatic choice between plane and cylinder.
- Own implementation of multi-band blending, exposure correction and focal-length estimation.
- Accuracy measured against known homographies, not only against its own inliers.

## 8. Limitations

- Simulated views have no parallax. Real photos taken while **moving** instead of turning will show double edges.
- No bundle adjustment: small errors can add up, and a closed 360° view is not supported.
- Moving people can appear twice or be cut.
- Plain walls or sky give too few features.
- Lens distortion is not corrected.

### How to take the campus photos

Stand in one place, turn only the phone, overlap neighbouring photos by about 40 %, keep the phone level, and lock exposure if possible. Use 4 to 8 photos.

## 9. Installation and use

```bash
pip install -r requirements.txt
python src/get_data.py                                   # needs git, about 20 MB
streamlit run app.py
python src/make_panorama.py my_photos --out panorama.jpg
python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13. `get_data.py` uses the photos of Project 01 in this repository.

## 10. References

- D. Lowe, "Distinctive Image Features from Scale-Invariant Keypoints", IJCV 2004.
- M. Brown and D. Lowe, "Automatic Panoramic Image Stitching using Invariant Features", IJCV 2007.
- P. Burt and E. Adelson, "A Multiresolution Spline with Application to Image Mosaics", 1983.
- R. Szeliski, "Image Alignment and Stitching: A Tutorial", 2006.
