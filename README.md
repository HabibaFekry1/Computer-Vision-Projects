# CSE381 – Computer Vision Portfolio

Ten Computer Vision projects for CSE381 at MSA University, Faculty of Engineering, Fall 2026. Each project has working code, an interactive app, hyperparameter experiments, measured results and a discussion of its limits.

| | | |
|:---:|:---:|:---:|
| [![Lane detector](02_Lane_Detector/screenshots/challenge.gif)](02_Lane_Detector)<br>Lane detector | [![Document scanner](01_Document_Scanner/screenshots/pipeline_stages.jpg)](01_Document_Scanner)<br>Document scanner | [![Court view](06_Sports_Court_Detector/screenshots/pipeline_stages.jpg)](06_Sports_Court_Detector)<br>Court top view |
| [![Panorama](03_Panorama_Stitcher/results/boat_panorama.jpg)](03_Panorama_Stitcher)<br>Panorama stitcher | [![Leaf diseases](13_Leaf_Disease_Classifier/screenshots/confusion_matrices.png)](13_Leaf_Disease_Classifier)<br>Leaf-disease classifier | [![Card rectifier](09_Pilgrim_ID_Rectifier/screenshots/pipeline_stages.jpg)](09_Pilgrim_ID_Rectifier)<br>Card rectifier |

## Academic Information

- **Student:** Habiba Fekry
- **Student ID:** 248773
- **Department:** Computer and Systems Engineering
- **Course:** CSE381 – Computer Vision
- **Instructor:** Prof. Ghada Abdelhady
- **Teaching Assistant:** Eng. Youmna Ahmed

## Project Catalog

Numbers follow the official course catalog.

| No. | Project | Tier | Main result | Test data |
|---|---|---|---|---|
| 01 | [Automatic Document & ID Scanner](01_Document_Scanner) | 1 | 82 % of pages found on held-out documents (contours only: 18 %) | **Own photos** + variants |
| 02 | [Ring-Road Lane & Vehicle-Edge Detector](02_Lane_Detector) | 1 | 100 % recall by day, 96 % at simulated night | Public real video |
| 03 | [Landmark & Campus Panorama Stitcher](03_Panorama_Stitcher) | 1 | 6 unordered photos joined, 0.6 px error | Public real photos + views of own photos |
| 04 | [Egyptian Currency Coin Counter & Sorter](04_Coin_Counter) | 1 | 98.8 % correct denominations | Simulated |
| 05 | [Automated Bubble-Sheet Exam Grader](05_Bubble_Sheet_Grader) | 1 | 640 of 640 answers read correctly | Simulated, own template |
| 06 | [Sports Court Line Detector & Top-Down Tactical View](06_Sports_Court_Detector) | 1 | 13 of 16 courts solved, 2.4 cm mean error when solved | Simulated |
| 08 | [Photogrammetric Fruit & Produce Sizer](08_Fruit_Produce_Sizer) | 2 | 0.6 mm mean length error (flat-plane method: 6.0 mm) | Simulated, 3D |
| 09 | [Pilgrim ID & Luggage-Tag Rectifier](09_Pilgrim_ID_Rectifier) | 2 | Text errors in shadow reduced from 68 % to 18 % | Simulated, fictional cards |
| 11 | [Build-Your-Own-ISP Demo](11_ISP_Demo) | 2 | 30.9 dB PSNR after the full pipeline | Simulated RAW from **own photos** |
| 13 | [Egyptian Crop Leaf-Disease Classifier](13_Leaf_Disease_Classifier) | 3 | 93.4 % with transfer learning, 82.8 % with kNN | Public dataset |

**Reading the results:** simulated images are never presented as photographs. They give exact ground truth, but real photos are harder, so real results will be lower. Every README states its data source and limitations.

## Progress

- Implemented, tested and documented: **10 / 10**
- Evaluated on my own photographs: Project 01. Projects 03 and 11 use images derived from my photos.
- Planned: own photos for coins, printed answer sheets, a campus court, produce, printed cards, leaves and a campus panorama.

## Highlights

- **A standard method can fail for a clear reason.** In Project 01 the notebook spiral broke the contour method. Comparing the colours on both sides of each line solved it.
- **Finding is not measuring.** In Project 04 `HoughCircles` found every coin, but its radius was too inaccurate to name the coin.
- **Height matters.** In Project 08 a 3D fit cut the measuring error about tenfold.
- **The order of steps matters.** In Project 11, white balance before demosaicing gained 3.8 dB.
- **High accuracy can hide bias.** In Project 13, eight background pixels alone predict the disease in 53 % of the photos.

## Project Structure

```text
NN_Project_Name/
├── README.md          problem, method, experiments, results, limitations
├── app.py             interactive Streamlit app
├── src/               source code
├── dataset/           images or generated data, and ground truth
├── experiments/       measured values of every experiment (CSV)
├── evaluation.csv     final test results
├── screenshots/       comparison figures
├── tests/             automatic tests
└── requirements.txt
```

## Quick Start

Python 3.13:

```bash
git clone https://github.com/HabibaFekry1/Computer-Vision-Projects.git
cd Computer-Vision-Projects/02_Lane_Detector
python -m venv .venv
.venv\Scripts\activate            # Windows
pip install -r requirements.txt
streamlit run app.py
```

Each project runs independently, except that Project 03 creates its own-photo series from the photos in Project 01. Projects 03 and 13 download public data with `python src/get_data.py`. OCR in Projects 01 and 09 needs [Tesseract](https://github.com/tesseract-ocr/tesseract).

## Method

1. Implement the pipeline from the course catalog.
2. Change one parameter at a time on tuning data.
3. Choose the final values from the measurements.
4. Test on separate data where available, and report failures.

## Technologies

Python, OpenCV, NumPy, Pandas, Matplotlib, SciPy, scikit-image, scikit-learn, TensorFlow/Keras, Streamlit, Tesseract, Git and GitHub.
