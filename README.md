# No-Show Fraud Detection: Protecting Hotel Inventory from Loyalty Reservation Abuse
 
Break Through Tech AI Studio, Fall 2026 | Host company: Wyndham Hotels & Resorts
Last updated: December 13, 2026
 
This README explains the problem, the data, every model we
tried, the final model, the analyst dashboard, how to run all of it, and what specifically needs further development.
 
> **Read this first:** the final model and the dashboard are not on `main`. The newest, most complete version is on
> the branch `dashboard-only`, which includes everything on `main` plus the `dashboard/` folder. See "Repository
> map" below.

---
### **Team Members**
| Name             | GitHub Handle | Contribution                                                             |
|------------------|---------------|--------------------------------------------------------------------------|
| Ellie Torres    | @ellietorres-dev | Data exploration, dashboard creation, overall project coordination            |
| Murtaza Khan    | myprojectstorage1747        | Feature engineering, Model selection, Model development                  |
| Jayden Woo      | @marethyu64                 | Feature engineering, Model selection, Model development                  |
| Sienna Curry     |        | Data Exploration, Creation of Test Model  |
| Maisha Islam       |     | Data Exploration, Creation of Test Model           |

---
## 1. Our Project
 
'Bad actors' book hotel rooms through the Wyndham loyalty program with no intent to stay. When the booking is a
no-show (or a late cancel) the member still earns loyalty points, and the fraudster redeems those points quickly for
value. The hotel loses inventory it could have sold, and Wyndham carries extra points liability. Our job: build a
model that flags these accounts/reservations early, at a false-alarm rate low enough that a human analyst queue
is workable, explain every flag in plain English, and put it in a dashboard an analyst can use on day one.
 
Success criteria from the challenge brief:
1. A model that catches a meaningful share of fraud before redemption, with a workable false-positive rate.
2. A dashboard an analyst can easily work with to keep track of possible fraud.
3. An honest presentation of the tradeoff: fraud caught vs. cost in false positives vs. what deployment would take.
4. A Red Team exercise: say clearly what the model misses and why.
---
## 2. Our Results
All numbers are on **synthetic data** and come from `notebooks/refined_fraud_model.ipynb` (train May to July, test on
September, which has fresh fraud accounts) and the run summary the training script writes (`dashboard/models/run_summary_refined.json`).
 
| Metric | Result |
|---|---|
| Final model | Refined EBM (11 features) plus a "hard-to-fake" backstop EBM (7 features) |
| Fraud caught on September | 1,586 of 1,600 (99.1% recall) |
| Precision of the dashboard queue | 99.2% (1,599 alerts, 13 false alarms) |
| PR-AUC (refined model) | 1.0000 |
| Red Team, fraudsters change four behaviors | Refined model alone catches 0%; with the backstop it still catches 75.4% |
 
**Treat these as an upper bound.** The synthetic fraud is very easy to separate (fraud bookings are made about a
quarter of a day before check-in on average, versus 42.6 days for normal ones). Section 9 explains why the numbers
look so good and what that does and does not tell us about this model's potential accuracy on real data.
 
---
## 3. Repository map
 
### Branches
 
| Branch | Contents | Status |
|---|---|---|
| `main` | Notebooks, feature scripts, challenge docs | Missing the dashboard |
| `dashboard-only` | `main` merged in, plus the `dashboard/` folder: the updated dashboard (`dashboard_updated_st.py`), the refined training script, and the refined alert data | **Newest and most complete; merge this into `main`** |
| `refined-model-dashboard` | Jayden's first integration of the refined model: the training script (writing `dashboard_data.json`) with the original `dashboard_st.py` | Superseded by `dashboard-only` |
| `maisha` | Early cleaning and random forest work | Historical |
---
### Files
 
```
Challenge-Project-Overview.md      The assignment from Wyndham
Getting-Started-for-Fellows.md     Program onboarding
data/
  data_dictionary.csv              Field definitions for the raw CSVs
  data_links.md                    Google Drive links (May, June, July only)
my_features/
  merge.py                         Joins stays + fraud ground truth + reservations into merged_<month>_2026.csv
  feature_generation.py            Checks/creates six features across the three merged months
notebooks/
  data_cleaning.ipynb              Cleaning; writes clean parquet files
  make_monthly_parquet.ipynb       DuckDB join of reservations + stays + labels into bookings_<month>.parquet
  wyndham.py                       Logistic regression / decision tree baseline on all bookings
  baseline_logistic_parquet_all_features.png   Output chart from wyndham.py
  decision_tree_baseline_model.ipynb           Decision tree baseline with SHAP
  random_forest_model.ipynb        LightGBM model on all bookings (file name says random forest)
  model_generation.py              XGBoost + SHAP pipeline
  Wyndham_1CD_EBM_Model_Test.ipynb First EBM, QNS/QXY rows only, with robustness checks
  refined_fraud_model.ipynb        FINAL model: refined EBM, backstop, red team, September check
dashboard/        (branch dashboard-only)
  dashboard_updated_st.py          CURRENT dashboard: reads the refined model's alerts
  dashboard_st.py                  Original dashboard (single EBM); kept for reference
  train_export_refined_updated.py  Trains the refined + hard-to-fake models, scores September, writes the *_refined files
  export_scores.py                 Converts EBM output to dashboard alerts (score + reasons)
  demo_data.py                     Synthetic alerts shown when no real data file exists
  train_export.py                  Older single-EBM training script (kept for reference)
  dashboard_data_refined.json      Alerts the current dashboard reads (generated; 1,599 alerts, Sep 2 to Sep 23)
  dashboard_data.json              Alerts for the original dashboard (older; can be deleted)
  models/ebm_model.joblib          Older single-EBM model (generated)
  models/run_summary.json          Older single-EBM metrics (generated)
  (the training script also writes models/ebm_model_refined.joblib and models/run_summary_refined.json
   each time it runs; these two are not committed yet)
```
 
---
 
## 4. Setup and how to run
 
### 4.1 Get the data
The data is not in the repo.
 
1. Raw CSVs (May, June, July): download the reservations and stays files from the Drive links in
   `data/data_links.md` (`reservations_<month>_2026.csv`, `stays_<month>_2026.csv`). The label files
   (`fraud_event_ground_truth_<month>2026.csv`) came from the advisors and are **not linked in the repo**; ask
   a teammate for them or request them again.
2. Build one parquet per month with `notebooks/make_monthly_parquet.ipynb` (Colab). It joins reservations to stays,
   adds `data_month`, and sets `is_fraud = 1` if the confirmation number appears in the ground-truth file.
3. The final model expects these three files in one folder:
   - `bookings_train_may_june_1.parquet`
   - `bookings_test_july_1.parquet`
   - `bookings_test_september.parquet`
 
   **The September files are not listed in `data_links.md`.** Get them from the person who built them, or ask the
   advisors, and add the link to `data_links.md`.
 
The dashboard script reads three columns the notebook does not need: `site_id`, `site_name`, and `country`.
 
### 4.2 Install
```bash
git clone https://github.com/Break-Through-Tech/Wyndham-1C-no-show-fraud-detection.git
cd Wyndham-1C-no-show-fraud-detection
git checkout dashboard-only
pip install pandas numpy scikit-learn pyarrow joblib interpret-core altair "streamlit>=1.50"
```
Utilize the `requirements.txt` to download needed dependencies.
 
### 4.3 Train, score, and write the dashboard files
```bash
cd dashboard
python train_export_refined_updated.py --data-dir /path/to/folder/with/parquets
```
On Windows put the path in quotes and do not end it with a backslash:
`--data-dir "C:\Users\you\Desktop\wyndham"`. Building features takes several minutes (about 6 minutes on the
notebook run). The script prints a metrics summary when it finishes.
 
It writes, inside `dashboard/`:
- `dashboard_data_refined.json`: one alert per flagged booking, with score, reasons, and which model scored it
- `models/ebm_model_refined.joblib`: both trained models
- `models/run_summary_refined.json`: recall, precision, false alarms, and how many bookings each model flagged
 
### 4.4 Open the dashboard
```bash
streamlit run dashboard_updated_st.py
```
On Windows you can also use `python -m streamlit run dashboard_updated_st.py`. This opens http://localhost:8501.
If `dashboard_data_refined.json` does not exist, the dashboard runs on synthetic demo data
and shows a yellow warning banner at the top. When the banner is gone you are on real model output.
To use a data file somewhere else, set the `DASHBOARD_DATA` environment variable to its path.
 
### 4.5 Reproduce the model analysis
Open `notebooks/refined_fraud_model.ipynb` in Colab or Jupyter. Set `DATA_DIR` in the config cell to the folder
with the three parquet files and run all cells. It writes `results_september.csv`, `results_red_team.csv`, and
`results_september_cv.csv`.
 
---
 
## 5. Data
 
**Source.** Synthetic, Wyndham-shaped data generated with ChatGPT from prompts based on real fraud cases.
 
| Fact | Value |
|---|---|
| Files per month | reservations, stays, fraud ground truth |
| Bookings per month | 3,200,000 |
| Fraud bookings per month | 1,600 (0.05% of all bookings) |
| May to July combined | 9.6 million bookings, 4,800 fraud |
| Label | `is_fraud = 1` when the confirmation number is in the advisors' ground-truth file |
 
### Decisions and discoveries that shaped the model
- **Only member no-shows and late cancels matter.** Fraud only occurs on rows with qualification code `QNS` (no-show)
  or `QXY` (late cancel) that belong to a member. Filtering to those rows leaves about 5% fraud (96,000 training
  rows with 4,800 fraud; 32,000 September rows with 1,600 fraud) instead of 0.05%.
- **`points_redeemed` is excluded.** The advisor confirmed redemption happens too late to use for detection.
- **The same fraud accounts appear every month** in May, June and July. This is a flaw in the synthetic data,
  confirmed by the advisor. It lets a model memorize accounts, so we test on unseen accounts and on September.
- **Account age drifts.** The same fraud accounts get about 30 days older each month, so a rule learned on
  "accounts under 59 days old" breaks the next month. The fix is account age measured at the member's first booking
  (or a simple "enrolled within 30 days" flag), which does not drift.
- **September is the cleanest test.** It has fresh fraud accounts, so the model cannot lean on memorized members.
 
Field definitions are in `data/data_dictionary.csv`.
 
---
 
## 6. How the models evolved
 
| Step | Who | Model | Rows used | Result on the last saved run |
|---|---|---|---|---|
| 1 | Maisha | Logistic regression / tree baseline (`wyndham.py`) | All bookings | Output chart saved as a PNG; no numbers committed |
| 2 | Sienna | Decision tree, depth 8, six features (`decision_tree_baseline_model.ipynb`) | All bookings | Recall 100%, precision 17.9%, false-positive rate 0.23% (7,351 false alarms on 3.2M July bookings) |
| 3 | Ellie | LightGBM (`random_forest_model.ipynb`) | All bookings | ROC-AUC 0.647, PR-AUC 0.023. Scores saturated, so the top 1%, 5% and 10% of the ranking all caught the same 29.6% of fraud |
| 4 | Murtaza | XGBoost + SHAP (`model_generation.py`) | All bookings | Writes metrics and SHAP charts to `fraud_model_outputs_xg/` when run; none are committed |
| 5 | Jayden | First EBM (`Wyndham_1CD_EBM_Model_Test.ipynb`) | QNS/QXY member rows | 100% precision and recall on July, even on held-out accounts. Dropping price cut recall to 25% (cutoff problem); dropping price and account age gave 97% |
| 6 | Jayden | **Refined EBM + backstop** (`refined_fraud_model.ipynb`) | QNS/QXY member rows | See section 8 |
 
The big jump between steps 3 and 5 came mostly from filtering to the no-show rows where fraud can occur, and from
adding account-level features. It was not mainly a better algorithm.
 
---
 
## 7. The final model
 
### 7.1 What it is
Two Explainable Boosting Machines (EBMs, from the `interpret` library). An EBM is a boosted additive model: each
feature gets its own learned curve, and a prediction is the sum of those curves. That makes every prediction
exactly explainable, with no separate SHAP step. Settings: `interactions=3, outer_bags=4, max_rounds=2000,
random_state=42`.
 
- **Refined model (11 features):** the best overall detector.
- **Hard-to-fake model (7 features):** uses only behaviors a fraudster cannot change cheaply. It is the backstop.
- **Combined rule:** a booking is flagged if either model crosses its cutoff.
 
### 7.2 Features
All are computed per no-show/late-cancel booking, from information available when it was made, with one exception noted below.
 
| Feature | Meaning | Fraud | Normal |
|---|---|---|---|
| `lead_time_days` | Days from booking to check-in | 0.25 | 42.60 |
| `enrolled_within_30d` | Loyalty account was created within 30 days of the member's first booking | 1.00 | 0.02 |
| `enrolled_online` | Account created through the website or app | 1.00 | 0.33 |
| `booking_channel` | Website, Mobile App, OTA, Voice and so on | (categorical) | |
| `los_nights` | Length of stay in nights (at least 1) | 1.10 | 1.97 |
| `email_initial_lastname_format` | Email handle is first initial + last name (not full first name) | 0.66 | 0.00 |
| `phone_prefix_accounts_at_booking` | Accounts already enrolled with the same phone prefix (first 9 digits) on the booking day | 2.12 | 1.04 |
| `bookings_prior7d` | The member's other bookings in the 7 days before this one | 1.71 | 0.13 |
| `noshows_last30d` | The member's earlier no-shows that checked out 2 to 30 days before the booking day | 0.94 | 0.01 |
| `is_sdc4` | Booked on rate code SDC4 | 0.55 | 0.09 |
| `is_late_cancel` | The row is a late cancel (`QXY`) rather than a no-show | 0.20 | 0.00 |
 
Columns are averages on the September test set. The 2-day lag in `noshows_last30d` reflects that hotels report
no-shows with a short delay, so a model scoring a new booking could not yet know about a no-show from yesterday.
 
The **hard-to-fake set** is `enrolled_within_30d, phone_prefix_accounts_at_booking, bookings_prior7d,
noshows_last30d, is_sdc4, is_late_cancel, los_nights`. The **team set** (the original six) is `enrolled_online,
email_initial_lastname_format, los_nights, booking_channel, enrolled_within_30d, lead_time_days`.
 
Most important to the refined model (term importance): `enrolled_online` 5.77, `booking_channel` 4.63,
`enrolled_within_30d` 3.66, `lead_time_days` 3.49, `los_nights` 2.44, then everything else below 1.
 
### 7.3 How the cutoff is chosen
The model is fit on 80% of members, and the cutoff is set on the other 20%. If the classes separate perfectly the
cutoff is the midpoint between the highest-scoring normal booking and the lowest-scoring fraud booking. Otherwise
it is the value that maximizes F1. The final model is then refit on all training rows with that cutoff. The
cutoff is never set on test data.
 
### 7.4 Results on September (trained on May to July)
 
| Model | Features | Fraud caught | Recall | False alarms | PR-AUC |
|---|---|---|---|---|---|
| Team model | 6 | 1,600 / 1,600 | 1.000 | 4 | 0.9996 |
| **Refined model** | 11 | 1,586 / 1,600 | 0.991 | 3 | 1.0000 |
| Hard-to-fake only | 7 | 1,206 / 1,600 | 0.754 | 10 | 0.9816 |
| Refined + price | 13 | 1,600 / 1,600 | 1.000 | 0 | 1.0000 |
 
"Refined + price" adds `room_revenue` and `points_earned`, which separate fraud almost perfectly in this data. We
chose not to rely on them, because a real fraudster can simply book cheaper rooms.
 
A cross-check that trains only on September, using 5-fold cross-validation grouped by member, gave:
Team model 1,540 / 1,600 caught with 7 false alarms; Refined 1,588 / 1,600 with 3; Hard-to-fake 1,506 / 1,600
with 97.
 
### 7.5 Red Team test
We changed fraud rows the way an adaptive fraudster would, then re-scored. Numbers are the share of fraud still caught.
 
| Scenario | Team | Refined | Hard-to-fake | Refined + backstop |
|---|---|---|---|---|
| No change | 1.000 | 0.991 | 0.754 | 0.991 |
| Enroll by phone instead of online | 0.000 | 0.406 | 0.754 | 0.759 |
| Book by phone (Voice channel) | 0.577 | 0.432 | 0.754 | 0.759 |
| Book 5+ days ahead | 0.000 | 0.334 | 0.754 | 0.755 |
| Normal-looking email | 0.998 | 0.971 | 0.754 | 0.971 |
| All four at once | 0.000 | 0.000 | 0.754 | 0.754 |
 
What this tells us:
- The model that scores best on paper (Team model) is the most fragile. Changing a single behavior (enrolling by phone, or booking 5+ days ahead) takes it to 0%.
- The refined model is more robust than the team model but still collapses when several behaviors change.
- The hard-to-fake model never moves, because the Red Team scenarios do not change the features it uses. That
  is also its weakness: it tops out at 75.4%.
- The backstop keeps 75.4% under the worst attack, at a cost of 13 false alarms.
 
Note the scenarios only perturb features the attacker controls directly. They do not test an attacker who also
spaces out bookings or rotates phone numbers.
 
---
 
## 8. Why the numbers look so good, and what that does not mean
 
Be upfront about this in any presentation:
- The synthetic fraud is simple. A handful of features nearly separate it by themselves, so a near-perfect score
  is a property of the data generator, not proof that the model would work on real fraud.
- Fraud accounts recur across months in May to July. We controlled for it with unseen-account tests and the
  September test, but it still weakens everything trained on those months.
- The final model only sees bookings that already ended as no-shows or late cancels. That filter uses the
  outcome, so this is **after-the-fact detection, not booking-time scoring**. The stretch goal (flag a
  reservation the moment it is made) is not done. Most features would carry over, but the model would have to score
  all bookings, and the earlier decision tree on all bookings had only 17.9% precision.
- The notebook states every feature uses only information known at booking time. `is_late_cancel` is the exception:
  it comes from the qualification code, which is assigned after the stay is processed. Its importance is small
  (0.12), but it should be removed or discussed before anyone claims booking-time scoring.
- We score bookings, not accounts. The success criteria ask about catching fraudulent accounts before redemption.
  Rolling alerts up to a member and measuring "how many bookings or points before the account was first flagged"
  would match the business goal better.
 
---
 
## 9. The dashboard
 
An analyst-facing Streamlit app that goes from the high-level picture down to why one booking was flagged.
 
### 9.1 What the analyst sees
- **30-day chart.** Flagged reservations per day, stacked by Critical (score 75+), High (50 to 74) and Medium (30 to 49).
  Click a bar to jump to that day.
- **Sidebar filters.** Date (with previous/next buttons), region (shown with full names such as "Asia-Pacific"), a
  minimum-risk slider, and which tiers to show. The page opens on the busiest day in the data.
  The slider caption shows how many alerts a day the queue would average, so the analyst can trade workload against coverage.
- **Count cards.** Potential fraudulent reservations (with change versus the prior 7-day average), potential
  fraudulent members, loyalty points at risk, and analyst progress.
- **Tier hit rates.** For each tier, the share of already-reviewed alerts that analysts confirmed or escalated.
  This is the false-positive tradeoff in one line.
- **Transaction table.** Confirmation #, site ID, site geo, length of stay, member #, risk score bar, score
  explanation, status. Switch between grouping by reservation or by member, filter to items still needing review,
  and download the queue as CSV.
- **Drill-down.** Select a row to see the risk score, tier, the plain-English signals that drove the score (each
  with the risk points it added), which model produced the score (Refined model or Hard-to-fake backstop), the
  member's other flagged bookings, and Confirm fraud / Escalate / Dismiss buttons.
 
### 9.2 How the score is built
1. Each EBM produces a raw log-odds score. Its per-feature contributions sum to that score exactly.
2. The log-odds are turned into a percentile against the training scores, then rescaled so the riskiest 10% of
   training bookings span 0 to 100 (`floor_pct=90` in `export_scores.py`).
3. For the two-model setup, a booking is flagged if either model crosses its cutoff. The **displayed score is the
   higher of the two models' 0 to 100 scores**, and the reasons come from whichever model gave that score.
   Anything flagged is shown at a score of at least 30, so it clears the dashboard's default threshold.
4. Reasons are the model's positive contributions, rescaled to add up to the displayed score. Small terms are
   grouped into "Other signals". Pairwise interaction terms get a combined readable label.
 
### 9.3 How the pieces connect
```
parquet files -> train_export_refined_updated.py -> dashboard_data_refined.json -> dashboard_updated_st.py
                 (builds features,                   (one alert per               (reads the file,
                  trains both EBMs,                   flagged booking)             shows the queue)
                  scores a month)
```
`dashboard_data_refined.json` holds, per alert: confirmation number, date (check-in day), member info, site and region,
length of stay, points earned, the 0 to 100 score, the list of reasons, and `model` (which model scored it). It
contains no fraud label. Analyst clicks are written to `analyst_decisions_refined.csv` and override each alert's
starting status when the page loads.
 
### 9.4 Last run (September)
1,599 alerts: 383 flagged only by the refined model, 10 only by the backstop, 1,206 by both. 1,586 of 1,600 fraud
bookings caught; 13 false alarms.
 
### 9.5 Fixes already applied, and things to know
`dashboard_updated_st.py` includes these fixes, which `dashboard_st.py` (the original) does not:
1. **Data refresh.** The loader is cached on the file's modified time as well as its path, so re-running the
   training script updates the dashboard instead of showing stale data.
2. **Date range.** If the remembered date is outside the loaded data's range (for example after switching from demo
   to real data), the page resets to the busiest day instead of crashing.
3. **Opens on the busiest day.** The September file ends with days that have 1 to 3 alerts; the busiest day has 170.
4. **Chart title** reads "Past N days" using the number of days actually in the data.
5. **Docstring** no longer contains a Windows path with a backslash, which Python warns about.
 
The dashboard also shows a warning banner if the data file was not made by the refined model.
 
Other things to know:
- "Loyalty points at risk" is a plain sum of `points_earned` on the day's flagged stays. It includes alerts already
  dismissed and is not weighted by risk score. It measures points already posted, not points that might be redeemed later.
- Analyst decisions are saved to a CSV. A real deployment needs a database.
- Data and model files are committed on the branch. They contain synthetic data, so that is fine here, but with
  real data they should be added to `.gitignore`.
- Region comes from a country-to-region map in the training script. Countries missing from the map show as "Other".
 
---
 
## 10. Repository housekeeping still to do
 
- Merge `dashboard-only` into `main`. Then delete the older `dashboard_data.json`, `models/ebm_model.joblib` and
  `models/run_summary.json`, and commit the `*_refined` model and summary files from a fresh run.
- Keep the training script named `train_export_refined_updated.py`. The dashboard's warning banners and the script's
  own header both use that name.
- Update `requirements.txt`. It currently lists only pandas, numpy, scikit-learn, lightgbm and joblib. Add:
  `interpret-core`, `pyarrow`, `altair`, `streamlit>=1.50`, `xgboost`, `shap`, `matplotlib`, `scipy`, `duckdb`.
- Remove hard-coded local paths. `wyndham.py` points at `C:\Users\Maisha\Desktop\wyndham`, and `model_generation.py`
  at `other/content/`. Both should take a data-directory argument.
- In `data_cleaning.ipynb`, `df = df.sort_values(...)` inside a loop reassigns a local variable and does not change
  the original dataframes.
- Add the September data link to `data/data_links.md`.
- `notebooks/random_forest_model.ipynb` actually trains LightGBM. Rename it or its title.
- Fill in the license section and the team handles.
 
---
 
## 11. Recommended next steps
 
1. **Validate on genuinely new data** (new fraud accounts, a different month) before trusting any metric.
2. **Score at the account level**: roll booking alerts up to the member and report detection time in bookings or
   points before first flag. This matches the "before redemption" goal.
3. **Move toward booking-time scoring** (stretch goal): score every booking at creation, drop `is_late_cancel` and
   any other post-stay field, and measure precision on the full 0.05% base rate.
4. **Pick the threshold by analyst capacity** (for example "top N alerts per day"), not by separation on one split.
5. **Simulate drift** (stretch goal): generate a month where fraudsters have adapted, measure the drop, and decide
   what retraining would recover it. The Red Team results suggest which features to attack first.
6. **Harden the dashboard**: persist analyst decisions to a database, add login, and track analyst-confirmed labels
   so the model can be retrained on real outcomes.
7. **Add SHAP plots for the final model** if the presentation needs them. EBM contributions are equivalent for an
   additive model, but the brief names SHAP explicitly.
 
---
 
## 12. Glossary
 
| Term | Meaning |
|---|---|
| QNS | Qualification code for a member no-show |
| QXY | Qualification code for a late cancel (earns points like a no-show) |
| QC / DQ and others | Other stay outcomes; fraud does not occur there |
| LOS | Length of stay in nights |
| EBM | Explainable Boosting Machine: a boosted additive model whose predictions are sums of per-feature contributions |
| PR-AUC | Area under the precision-recall curve; the right headline metric when fraud is rare |
| Red Team | An exercise where one team tries to defeat another team's model |
| Backstop | The hard-to-fake model that catches fraud even when the main model's signals are faked |
| Decoy | A normal booking that looks like fraud on one feature (for example a new account) |
 
---
 
## 13. Acknowledgements
 
Thanks to our Challenge Advisors Danielle Golinski and Seema Yadav at Wyndham, AI Studio Coach Deanna DiMonte, and
the Break Through Tech AI Program.