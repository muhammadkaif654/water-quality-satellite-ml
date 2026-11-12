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
- **Same-day pH max and min are inputs.** The target (daily median pH) lies between that day's pH min and pH max in 98.4 % of training samples, so these two features carry a lot of information about the target.
- **The dataset's own README says 36 sites**, but the file contains 37 stations. The paper also uses 37.

## Reference

L. Zhao, O. Gkountouna and D. Pfoser, "Spatial Auto-regressive Dependency Interpretable Learning Based on Spatial Topological Constraints," *ACM Transactions on Spatial Algorithms and Systems*, 5(3), art. 19, 2019. DOI: [10.1145/3339823](https://doi.org/10.1145/3339823)
