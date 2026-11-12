# Data

## Source

**Water Quality Prediction dataset**, UCI Machine Learning Repository, dataset 733:
<https://archive.ics.uci.edu/dataset/733/water+quality+prediction-1>. Licence: **CC BY 4.0**.

It was built by Zhao, Gkountouna and Pfoser (2019) from **US Geological Survey (USGS)** daily monitoring records, and it is the exact dataset used by our base paper (Chen et al., 2026, Section 2.1). No download script is needed: the file is committed here.

| File | What it is |
|---|---|
| `raw/water_dataset.mat` | The dataset (MATLAB format, ~1 MB). Load it in Python with `scipy.io.loadmat`. |
| `raw/dataset_README_original.docx` | The dataset authors' own description, as shipped in the UCI zip. |

## Contents

| Variable | Shape | Meaning |
|---|---|---|
| `X_tr` | 423 cells, each 37 × 11 | Training inputs: 423 consecutive days from 2016-01-28, 37 stations, 11 features |
| `X_te` | 282 cells, each 37 × 11 | Test inputs: the following 282 days, until 2018-01-01 |
| `Y_tr` | 37 × 423 | Training target: daily pH (median) for each station |
| `Y_te` | 37 × 282 | Test target |
| `features` | 11 names | The 11 input features (below) |
| `location_ids` | 37 | USGS station IDs |
| `location_group` | 3 groups | Stations grouped by connected water system (Atlanta area, Georgia coast, and one separate station) |

**Samples:** 37 stations × 423 days = **15,651 training** and 37 × 282 = **10,434 test** samples, with **no missing values**. These match the paper exactly.

### The 11 input features
Daily maximum, minimum and mean values of:
1. Specific conductance (µS/cm at 25 °C): max, min, mean
2. Dissolved oxygen (mg/L): max, mean, min
3. Water temperature (°C): mean, min, max
4. pH: max, min

**Target:** daily pH (median), field-measured, standard units.

## Things to know before modelling

- **Already normalised.** All features and the target are scaled to 0–1 by the dataset authors. The target ranges from 0.574 to 0.963 in the training set (mean 0.664, SD 0.029), exactly as the paper reports. All published errors (e.g. MAE 0.0062) are on this 0–1 scale, not in pH units. The target only takes 38 distinct values, spaced 1/108 apart, which suggests pH was recorded to 0.1 units. If so, an MAE of 0.0062 is roughly 0.07 pH units.
- **Train/test split is fixed by time.** Training is the first 423 days, test is the next 282 days. We keep this split, as the paper does, rather than shuffling.
- **Each column was scaled separately**, so values cannot be compared across columns (e.g. a "pH max" value with the pH target).
- **Some feature labels in the file look swapped.** `python -m src.explore` writes the evidence to `results/tables/feature_label_check.csv`:
  - the column labelled *pH min* (3rd) behaves like conductance: tiny skewed values and r = 0.84–0.96 with conductance max/min;
  - the column labelled *DO max* (6th) does not behave like DO: every other DO column falls in summer (r ≈ −0.7 with season), this one does not (r = −0.09), and it correlates 0.89 with pH max and 0.88 with the pH target, so it is most likely **pH min**;
  - the column labelled *conductance mean* (5th) behaves like DO (r = 0.96 with DO mean, −0.82 with temperature), so it is most likely **DO max**.

  We keep the file's labels so our results line up with the paper, which uses them as given. But the paper's conclusion that "dissolved oxygen maximum" is the top predictor probably refers to pH min. This is worth raising in the report.
- **The dataset's own README says 36 sites**, but the file contains 37 stations. The paper also uses 37.

## Reference

L. Zhao, O. Gkountouna and D. Pfoser, "Spatial Auto-regressive Dependency Interpretable Learning Based on Spatial Topological Constraints," *ACM Transactions on Spatial Algorithms and Systems*, 5(3), art. 19, 2019. DOI: [10.1145/3339823](https://doi.org/10.1145/3339823)
