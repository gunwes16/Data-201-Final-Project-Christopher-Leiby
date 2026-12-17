# DATA 201 Final Project: Predicting Bank Term Deposit Subscriptions Without Data Leakage

## Prediction Question
**Before placing an outbound telemarketing call, can a retail bank accurately predict whether a client will subscribe to a term deposit (`y = "yes"`) from pre-call demographic, campaign-history, and macroeconomic indicators?**

---

## Original Data Source & Zero-Leakage Cleaning Explanation
* **Official Public Source (Non-Kaggle):** UCI Machine Learning Repository — **Bank Marketing Dataset** (Moro, Cortez, & Rita, 2014)  
  * **Dataset Page:** https://archive.ics.uci.edu/dataset/222/bank+marketing  
  * **Direct UCI Archive Download:** https://archive.ics.uci.edu/static/public/222/bank+marketing.zip  
  * **DOI:** `10.24432/C5K306`
* **Brief Data Description:** `bank_additional_full.csv` contains **41,188 outbound phone-marketing contacts** conducted by a Portuguese retail banking institution between May 2008 and November 2010 across **21 raw columns** (converted from UCI's `;`-delimited `bank-additional-full.csv` to standard comma-separated CSV with zero rows dropped).
* **Removed Column (`duration`) to Prevent Future Data Leakage:**
  * Raw column `duration` (last call duration in seconds) is **explicitly excluded from the predictor matrix `X`**, leaving **19 pre-call predictors** (9 numeric, 10 categorical). Call duration is unknown *before* a phone call is placed, and `duration == 0` deterministically yields `y = "no"`. Removing `duration` prevents post-call future information from leaking into model training and evaluation.
* **Missing-Value Handling & Stratified 60/20/20 Split (`random_state=0`):**
  * While explicit `NaN` count is `0`, six categorical predictors encode missingness as `"unknown"` (`default`: 8,597; `education`: 1,731; `housing`: 990; `loan`: 990; `job`: 330; `marital`: 80).
  * `"unknown"` tokens were converted to `np.nan` and split via two-step stratified `train_test_split(random_state=0)` into **60% Training (24,712 rows)**, **20% Validation (8,238 rows)**, and **20% Held-Out Test (8,238 rows)**.
  * Imputers (median for numeric, most-frequent for categorical), `OneHotEncoder(handle_unknown="ignore")` (56 encoded columns), and `StandardScaler` (applied to numeric features for `LogisticRegression` only) were **fitted strictly on the 60% training split** and applied to validation and test splits.
* **Target (`subscribed`, binary classification):**
  * **Positive Class (`1` — Subscribed Term Deposit, `y == "yes"`):** **4,640 contacts (11.27%)**
  * **Negative Class (`0` — Did Not Subscribe, `y == "no"`):** **36,548 contacts (88.73%)**

---

## Chosen Model Path & Hyperparameter Selection (Using Validation Data Only)
* **Common Baseline:** `LogisticRegression(max_iter=1000, random_state=0)` on train-fitted imputed, scaled, and one-hot encoded features.
* **Chosen Model Path:** **Path C — Random Forest (`RandomForestClassifier`, `random_state=0`)**
* **Pre-Selected Tuning Metric:** **Validation Recall** on the positive class (`subscribed = 1`), chosen before fitting because under an 88.73% `"no"` majority class, missing a receptive multi-year term-deposit customer (**false negative**) costs far more in lost deposit margin than placing one 4-minute phone call (**false positive**).
  * **Investigation 1 (`n_estimators` in `[50, 100, 200, 400]`, holding `max_depth=None`):** Validation recall rose steadily from `0.2909` (50 trees) $\rightarrow$ `0.2931` (100) $\rightarrow$ `0.3028` (200) $\rightarrow$ **`0.3050` at `n_estimators=400`** (`0.8938` validation accuracy).
  * **Investigation 2 (`max_depth` in `[3, 6, 12, None]`, holding `n_estimators=400`):** Shallow trees underfit minority subscribers (`0.1713` validation recall at depth 3; `0.1950` at depth 6), depth 12 reached `0.2748` recall (`0.9031` accuracy), and **`max_depth=None`** achieved the highest validation recall (**`0.3050`**).
  * **Final Settings Chosen from Validation Data:** `n_estimators=400`, `max_depth=None`, `random_state=0`.

---

## Main Finding & Final Held-Out Test Set Comparison (`n = 8,238` Untouched Contacts)

On the **untouched 20% held-out test set (8,238 contacts: 7,310 non-subscribers, 928 true subscribers)**, the tuned **`RandomForestClassifier`** increased **test recall by +5.39 percentage points** over **`LogisticRegression`** (`22.74%` $\rightarrow$ **`28.12%`**, a **23.7% relative gain** in captured term deposits, catching **261 vs. 211 subscribers** and lifting F1 from `0.3376` to `0.3635`), while trading off `1.04` percentage points of overall test accuracy (`89.95%` $\rightarrow$ `88.91%`). Even with more aggressive outreach, over **1 in every 2 calls flagged by Random Forest converts (`51.38%` precision)**—4.5× the unscreened 11.27% conversion rate.

| Model | Final Settings (Chosen on Validation Split) | Train Accuracy | Train Recall | Validation Accuracy | Validation Recall | Held-Out Test Accuracy | Held-Out Test Recall (Pos=1) | Held-Out Test Precision |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **Baseline: `LogisticRegression`** | Train-fitted Imputer + `StandardScaler` + OHE, `max_iter=1000`, `random_state=0` | 0.9005 | 0.2299 | 0.8994 | 0.2306 | **0.8995** | **0.2274** | 0.6553 |
| **Chosen: `RandomForestClassifier`** | Train-fitted Imputer + OHE, `n_estimators=400`, `max_depth=None`, `random_state=0` | 0.9956 | 0.9652 | 0.8938 | 0.3050 | **0.8891** | **0.2812** | 0.5138 |

---

## Repository Structure
* `DATA201_Final_Project_Bank_Marketing.ipynb` — Sequentially executed, Google Colab-compatible Jupyter Notebook (with inline PNG charts and automatic UCI archive fallback if opened standalone in Colab).
* `bank_additional_full.csv` — Comma-separated CSV dataset (41,188 rows × 21 columns) extracted directly from UCI's official `bank+marketing.zip`.
* `README.md` — Project overview, direct UCI link, zero-leakage explanation, and matching held-out test comparison table.
* `requirements.txt` — Pinned Python package versions tested with this repository.
