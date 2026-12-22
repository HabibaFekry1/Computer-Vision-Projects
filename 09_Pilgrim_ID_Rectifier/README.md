# Project 09: Pilgrim ID & Luggage-Tag Rectifier

**Catalog no. 9 | Tier 2 – Intermediate | CSE381 Computer Vision, MSA University, Fall 2026**

Makes ID cards and luggage tags readable when they are photographed at an angle in harsh sun and shadow, as in Hajj and Umrah logistics.

> **Data status:** the cards are simulated and all names and numbers are fictional. The backgrounds are cut from my own photos (fabric and desk). Real printed cards have not been tested yet.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

Staff need to read thousands of cards outdoors. Tilt, hard shadows and warm low sun make the text unreliable for people and for OCR. The goals are to flatten the card, correct the lighting, and **measure whether the text really becomes easier to read**.

## 2. Dataset

24 images: 6 cards (3 IDs, 3 tags) × 4 kinds of light, made by `src/make_dataset.py`.

| Light | Simulation |
|---|---|
| even | Neutral light |
| shadow | Hard shadow edge; the shaded part is 6 to 12 times darker and bluer |
| warm | Orange low sun |
| mixed | Warm light, shadow and a glare spot |

Cards 1–3 are used for tuning, cards 4–6 only for the test. The simulation gives the exact corners, text and original colours.

## 3. Pipeline

1. **Corners** with Canny, contours and Hough lines, reused from Project 01.
2. **Homography** and `warpPerspective` to a 1000 × 630 card.
3. **White balance:** the brightest area (the paper) is scaled to neutral.
4. **Shadow removal (added):** the paper brightness around each pixel is estimated by morphological closing and a median filter, then divided out.
5. **CLAHE** on the lightness channel only, so colours do not shift.

### Finding the whole card

The white area under the coloured header is a perfect rectangle, so the Project 01 detector took it for the whole card. The card layout is known, so the program scores the evidence around the white area and then calculates the header with a homography.

| | Mean corner error, 24 images | Mean CER after correction |
|---|---|---|
| Project 01 detector | 3.56 % | 84.3 % |
| **With known card layout** | **1.42 %** | **21.8 %** |

## 4. Metrics

- **Character error rate (CER):** edits needed to correct the OCR text / true length. Lower is better.
- **Colour error:** mean Delta E from the evenly lit card.
- **Corner error:** mean corner distance, % of the image diagonal.

## 5. Hyperparameter experiments (cards 1–3, true corners)

| Exp. | Setting | Mean CER | Colour error |
|---|---|---|---|
| E1 | No white balance | 26.6 % | 23.1 |
| E1 | Gray world | 26.9 % | 20.6 |
| E1 | **White patch** | 26.9 % | **15.9** |
| E3 | CLAHE clip 2, no shadow removal | 26.2 % | 15.0 |
| E3 | CLAHE clip 8, no shadow removal | 18.9 % | 15.1 |
| E5 | Shadow removal, no CLAHE | 1.4 % | 10.1 |
| E5 | **Shadow removal + CLAHE clip 1** | **0.7 %** | **9.5** |
| E5 | Shadow removal + CLAHE clip 8 | 2.1 % | 10.3 |

- **White balance fixes colour, not readability.** OCR reads gray values, so CER does not change.
- **CLAHE alone is not enough.** It cannot remove a hard shadow edge; stronger clipping helps a little but amplifies noise.
- **Shadow removal makes the difference.** After it, CLAHE needs only a low clip limit.
- The white percentile (80–99) had almost no effect. All values: [`experiments/`](experiments).

![CLAHE without shadow removal](screenshots/E3_clahe_only.jpg)
![CLAHE after shadow removal](screenshots/E5_clahe_after_shadow_removal.jpg)

<details><summary>E1: white balance</summary>

![White balance](screenshots/E1_white_balance.jpg)
</details>

**Final settings:** white patch (95th percentile), shadow removal on, CLAHE clip 1, 8 × 8 tiles.

## 6. Results

Fully automatic run on the unseen cards 4–6:

| Light | CER before | CER after |
|---|---|---|
| shadow | 68.1 % | 18.4 % |
| mixed | 24.8 % | 2.8 % |
| warm | 2.1 % | 2.8 % |
| even | 61.0 % | 62.4 % |

![Results](screenshots/results_test_cards.jpg)

**What decides success is the corners.** They were found within 1 % in 18 of 24 images. In those, CER in shadow fell from 51 % to 3 %. In the other 6, text fields end up in the wrong place and OCR fails, whatever the lighting. This explains the bad "even" row: two of its three test cards had wrong corners.

Per image: [`evaluation.csv`](evaluation.csv).

## 7. Creative features

- Shadow removal, which had the largest measured effect.
- Card-layout reasoning that calculates a header the detector cannot see.
- OCR accuracy report (the catalog's stretch goal).
- App with live settings; warning when confidence is below 60 % (4 of the 6 corner failures).

## 8. Limitations

- Orange tags on brown wood are the main failure: header and background look alike, and the wood grain adds false lines.
- Shadow removal treats large coloured areas as shaded paper, so the **portrait fades** and the header gets spots. Use the "Rectified" image to look at the face.
- With `card layout` on, only this card design works. Turn it off for other cards.
- On already even light, the correction slightly changes the colours.
- Simulated photos have no lamination glare, folds or motion blur.

**Next steps:** photograph printed fictional cards outdoors; protect the portrait from shadow removal; test Arabic text.

## 9. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/rectify_card.py dataset/photos --out results
python src/make_dataset.py && python src/experiments.py && python src/figures.py
python -m pytest tests
```

The experiments need the [Tesseract](https://github.com/tesseract-ocr/tesseract) program; the app does not. Tested with Python 3.13.

## 10. References

- S. Pizer et al., "Adaptive Histogram Equalization and Its Variations", 1987.
- R. Hartley and A. Zisserman, *Multiple View Geometry in Computer Vision*, 2004.
- R. Smith, "An Overview of the Tesseract OCR Engine", 2007.
