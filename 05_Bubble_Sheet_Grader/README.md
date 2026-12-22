# Project 05: Automated Bubble-Sheet Exam Grader

**Catalog no. 5 | Tier 1 – Foundational | CSE381 Computer Vision, MSA University, Fall 2026**

Grades photographed multiple-choice sheets, analyses every question, and sends doubtful answers to a person.

> **Data status:** the 24 sheets are simulated from my own template; student names and numbers are fictional. The backgrounds are cut from my own photos. Printed sheets filled by real people are still to be tested.

![Pipeline](screenshots/pipeline_stages.jpg)

## 1. Problem and objectives

Marking quizzes by hand is slow, and special scanners are expensive. A phone photo should be enough. The goals are to read 40 questions and the student number, calculate the score, and **never give a wrong mark silently**.

## 2. The answer sheet

[`template/answer_sheet.pdf`](template/answer_sheet.pdf) is an original A4 design, ready to print: four corner markers, a 6-digit student number and 40 questions with 4 options. The top-left marker has a hole, so the program knows which way is up.

## 3. Dataset

24 sheets (8 for tuning, 16 for the test) made by `src/make_dataset.py`:

- **Writing:** pen, light pencil, partly filled bubbles, mixed.
- **Problem cases:** blank answers, two answers, crosses, badly erased marks.
- **Photo:** flat, tilted, hard shadow, dark. Some sheets are upside down.

## 4. Pipeline

1. **Markers:** adaptive threshold, then square contours. The marker with the hole gives the orientation.
2. **Homography** to the flat template.
3. **Adaptive threshold** after evening out the paper brightness.
4. **Bubble contours:** nearby contours correct the expected bubble positions by a few pixels.
5. **Fill ratio:** share of ink inside 75 % of the bubble radius, so the printed ring is not counted.
6. **Decision:** one filled bubble = answer, none = blank, several = `*`.
7. **Score and item analysis.**

## 5. Hyperparameter experiments (8 tuning sheets, 320 answers)

"Review" is the share of answers sent to a person. Less is better if accuracy stays at 100 %.

| Exp. | Value | Answer accuracy | Review |
|---|---|---|---|
| E1 constant C | 10 | 91.9 % | 62.5 % |
| | 25 | 95.0 % | 15.3 % |
| | 40 | 98.4 % | 12.2 % |
| | **55** | **100 %** | **8.4 %** |
| | 70 | 100 % | 11.6 % |
| | 110 | 87.8 % | 22.8 % |
| E2 fill limit | 0.15 | 98.8 % | 12.8 % |
| | 0.35 / **0.45** / 0.55 | 100 % | 9.1 / **8.4** / 12.2 % |
| | 0.80 | 95.6 % | 19.4 % |
| E3 block size | 15 | 4.1 % | 100 % |
| | 31 | 73.1 % | 44.1 % |
| | 61 / **101** / 151 | 100 % | 10.6 / **8.4** / 8.8 % |
| E4 measured radius | 0.40 / **0.75** / 1.10 | 98.4 / **100** / 99.7 % | 10.9 / **8.4** / 15.0 % |

- **C separates erased marks from real ones.** With small C, a badly erased bubble looks filled. With large C, light pencil disappears.
- **The block must be much larger than a bubble (30 px).** With block 15 the neighbourhood is all ink, so only the outline of a filled bubble remains.

![Constant C](screenshots/E1_constant_C.jpg)
![Block size](screenshots/E3_block_size.jpg)

All values: [`experiments/`](experiments).

## 6. Results (16 test sheets, 640 answers)

| Measure | Result |
|---|---|
| Sheets with markers found | 16 / 16 |
| Answers read correctly | 640 / 640 |
| Student numbers correct | 16 / 16 |
| Scores correct | 16 / 16 |
| Answers sent to review | 7.2 % |

There is a wide empty gap between filled and empty bubbles, which explains the result. The group near 0.65 is the crosses.

![Fill ratios](screenshots/fill_ratios.png)

## 7. Item analysis

For the whole class the program calculates:

- **Facility:** share of correct answers.
- **Discrimination:** facility in the best third minus the worst third.
- How often each wrong option was chosen.

![Item analysis](screenshots/item_analysis.png)

**Check:** the simulation contained one question that almost nobody understood (question 18). The report flagged it (facility 12.5 %). With only 24 students, flags based on discrimination alone, such as question 10, can also be chance.

## 8. Creative features

- **Manual review list** for blank, double and unclear marks (stretch goal). Even with bad settings (C = 25), every wrongly read tuning answer was on this list.
- Works upside down.
- Printable original template; marked image for every student.
- App for grading several photos at once.

## 9. Limitations

- **100 % is a result on simulated sheets.** Real pens, folded paper and hurried students will cause errors.
- All four markers must be visible.
- One fixed layout with 40 questions; each question has one correct answer.
- A person should check the review list before publishing marks.

**Next step:** print the template, have 10–20 volunteers fill it, and repeat the test.

## 10. Installation and use

```bash
pip install -r requirements.txt
streamlit run app.py
python src/grade.py dataset/photos dataset/answer_key.txt --out results
python src/template.py                                   # create the PDF again
python src/make_dataset.py && python src/experiments.py && python src/figures.py
python -m pytest tests
```

Tested with Python 3.13.

## 11. References

- J. Bradley and G. Roth, "Adaptive Thresholding Using the Integral Image", 2007.
- R. Ebel and D. Frisbie, *Essentials of Educational Measurement*, 1991 (item analysis).
- OpenCV documentation.
