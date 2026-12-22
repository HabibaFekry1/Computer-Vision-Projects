# Project 11: Build-Your-Own-ISP Demo

**Catalog no. 11 | Tier 2 – Intermediate | CSE381 Computer Vision, MSA University, Fall 2026**

An interactive app that shows how a camera turns raw sensor data into a photo, one stage at a time.

> **Data status:** the input is **simulated RAW** made from my own four phone photos. No real RAW (DNG) file has been used, and the official Lab 9 code was not available, so the stages were written from their definitions.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

Every phone photo has already passed an image signal processor (ISP), but it is usually invisible. The goals are to implement each stage from scratch, let visitors step through them, and measure what each stage contributes.

## 2. Dataset

`dataset/photos`: parts of my own photos (notebook cover, two pages of notes, fabric). `simulate_raw` reverses the ISP:

1. undo gamma,
2. multiply by the colour of the light (daylight, lamp or shade),
3. keep only one colour per pixel (RGGB Bayer pattern),
4. add noise and a black level of 64, and store 10 bits.

**Advantage:** the original photo is a known reference, so PSNR and SSIM are valid. **Limit:** a phone photo is already sharpened and compressed, so this is not the same as a real sensor.

## 3. Pipeline

| Stage | What it does |
|---|---|
| 1. Black level | Subtracts the value the sensor reports in darkness |
| 2. Demosaicing | Fills in the two missing colours per pixel: nearest, bilinear or Malvar |
| 3. White balance | Removes the colour of the light: gray world, white patch or shades of gray |
| 4. Gamma | Converts linear light to values for screens |

## 4. Metrics

- **PSNR** (dB): pixel error against the original; higher is better.
- **SSIM** (0 to 1): similarity of local structure.
- **Light angle:** degrees between the estimated and the true light colour.

## 5. Experiments

E1, E2, E5, E6 and E7 use the true white-balance gains, so that only one stage is tested at a time.

| Exp. | Setting | Result |
|---|---|---|
| E1 | Black level 0 / 32 / **64** / 96 (true 64) | 19.0 / 22.8 / **29.1** / 21.4 dB |
| E2 | Nearest / bilinear / Malvar | 26.0 / 30.4 / 29.1 dB; SSIM 0.822 / 0.905 / 0.913 |
| E3 | None / gray world / white patch / **shades of gray** | Light angle 19.3° / 3.2° / 1.8° / **1.7°** |
| E4 | Norm p = 1 / 2 / 4 / **6** / 10 / 20 | Light angle 3.2 / 2.4 / 1.8 / **1.7** / 2.4 / 5.3° |
| E5 | Gamma 1.0 / 1.8 / **2.2** / 2.6 (true 2.2) | 12.7 / 23.4 / **29.1** / 24.6 dB |
| E6 | Noise × 0 / 1 / 3 / 6, Malvar | 29.4 / 29.1 / 27.3 / 24.4 dB |

- **Gray world fails on the notebook cover** (8.9°), because a green and brown object is not gray on average. On white paper it works well (0.4°).
- E1 and E5 confirm that the wrong value is visible at once: a low black level gives a gray haze, a wrong gamma a dark or pale image.

![White balance](screenshots/E3_white_balance.jpg)
![Black level and gamma](screenshots/E1_E5_black_level_gamma.jpg)

### E7: the order of the stages matters

Malvar demosaicing is known to be better than bilinear, but here its PSNR was **lower**. The reason: it uses edges in one colour to correct another, which only works when the colours are equally strong. In unbalanced RAW data they are not.

| Order | Bilinear | Malvar |
|---|---|---|
| Demosaic, then balance (catalog order) | 30.3 dB | 28.1 dB |
| **Balance, then demosaic** | 30.3 dB | **31.8 dB** |

Balancing the mosaic first gains **3.8 dB**. Bilinear does not change, because it treats each colour separately.

![Demosaicing](screenshots/E2_E7_demosaicing.jpg)

## 6. Results of the whole pipeline (automatic white balance, all three lights)

| Stages used | PSNR | SSIM |
|---|---|---|
| None | 10.6 dB | 0.601 |
| Black level, demosaicing, white balance | 12.3 dB | 0.641 |
| + gamma: complete catalog pipeline | 27.6 dB | 0.902 |
| **Complete, balance before demosaicing** | **30.9 dB** | **0.934** |

![Results](screenshots/results.jpg)

**Final settings:** black level 64, Malvar, shades of gray with p = 6, gamma 2.2. The app keeps the catalog order by default and has a switch for the better order.

All values: [`evaluation.csv`](evaluation.csv), [`experiments/`](experiments).

## 7. Creative features

- Stage slider with an explanation, zoom view and live PSNR and SSIM.
- Side-by-side comparison with the original phone photo (stretch goal).
- Experiment E7, which explains and fixes an unexpected result.
- Adjustable light and noise of the simulated sensor.

## 8. Limitations

- Simulated RAW only; the app does not open DNG files.
- No noise reduction, sharpening, lens correction or colour matrix, which real ISPs include.
- One light colour for the whole photo; mixed light is not handled.
- Settings were chosen on the same four photos that were used for the results.

**Next step:** add a real DNG photo and the official Lab 9 implementation for comparison.

## 9. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13.

## 10. References

- H. Malvar, L. He and R. Cutler, "High-Quality Linear Interpolation for Demosaicing of Bayer-Patterned Color Images", ICASSP 2004.
- G. Finlayson and E. Trezzi, "Shades of Gray and Colour Constancy", 2004.
- Z. Wang et al., "Image Quality Assessment: From Error Visibility to Structural Similarity", 2004.
