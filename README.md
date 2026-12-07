# Hotel Booking Intelligence

An end-to-end data analysis and machine learning project on hotel bookings. It predicts the **price per night (ADR)**, the **risk that a booking is cancelled**, and the **customer segment** of each booking, and delivers the results through a **Power BI dashboard** and an interactive **Streamlit web app**.

## Table of contents

1. [Project overview](#project-overview)
2. [The dataset](#the-dataset)
3. [Data cleaning and feature engineering](#data-cleaning-and-feature-engineering)
4. [Models and results](#models-and-results)
5. [What drives cancellations and price](#what-drives-cancellations-and-price)
6. [Power BI dashboard](#power-bi-dashboard)
7. [Streamlit app](#streamlit-app)
8. [Run the app locally](#run-the-app-locally)
9. [Repository structure](#repository-structure)
10. [Limitations](#limitations)
11. [Tools](#tools)

## Project overview

Hotels lose revenue when bookings are cancelled and when rooms are priced badly. This project answers three questions using one dataset:

| Question | Method | Target |
|---|---|---|
| How much will a night cost? | Linear Regression | `adr` (average daily rate) |
| Will this booking be cancelled? | Logistic Regression | `is_canceled` |
| What type of booking is this? | K-Means clustering | no target (5 segments) |

One dataset is used for all three models so the results can be compared directly. Every booking can be scored from the web app, one at a time or from an uploaded file.

## The dataset

**Hotel Booking Demand**: booking records from two hotels, a **City Hotel** and a **Resort Hotel**. Each row is one booking.

| | Rows |
|---|---|
| Raw data | 119,390 bookings |
| After cleaning | 85,580 bookings |
| Train / test split | 68,464 / 17,116 |

The columns describe a booking from several angles:

| Group | Columns (examples) | What it tells us |
|---|---|---|
| Hotel and timing | `hotel`, `arrival_month_num`, `is_weekend_arrival`, `lead_time` | Which hotel, when the guest arrives, how many days before arrival the booking was made |
| Stay | `stays_in_weekend_nights`, `stays_in_week_nights` | Length of the stay |
| Guests | `adults`, `children`, `babies`, `country` | Who is travelling and where from |
| Booking channel | `market_segment`, `distribution_channel`, `agent` | How the booking arrived (online travel agency, direct, corporate, and so on) |
| Customer history | `customer_type`, `is_repeated_guest`, `previous_cancellations`, `previous_bookings_not_canceled` | How the customer behaved before |
| Room and meal | `reserved_room_type`, `meal` | What was booked |
| Conditions | `deposit_type`, `days_in_waiting_list` | Deposit policy and waiting list time |
| Requests | `total_of_special_requests`, `required_car_parking_spaces`, `booking_changes` | Extra requests and changes |
| Outcomes | `is_canceled`, `adr` | Whether it was cancelled, and the price per night |

About **27.85%** of the cleaned bookings were cancelled, so a model that always says "will not cancel" would already be right 72.1% of the time. This is the baseline every cancellation model has to beat.

## Data cleaning and feature engineering

**Cleaning**
- Removed duplicate bookings.
- Handled missing values.
- Removed invalid ADR values.
- Fixed inconsistent values.

**New features**
- `total_nights`: weekend nights plus week nights.
- `total_guests`: adults plus children plus babies.
- `has_children`: whether the booking includes children or babies.
- `is_weekend_arrival`, `arrival_month_num`: arrival timing.

**Preparation for modelling**
- `log1p` transform on skewed columns: `lead_time`, `days_in_waiting_list`, `previous_cancellations`, `previous_bookings_not_canceled`.
- One-hot encoding for categorical columns (reference categories dropped), giving **69 features**.
- `StandardScaler` on the 10 numeric columns, **fitted on the training set only** to avoid leakage.
- VIF check to look for collinearity.

**Data leakage found and fixed.** An early version of the cancellation model included `room_changed`. That information only exists after the stay is assigned, so it is not known at booking time. Removing it dropped accuracy from a misleading 0.848 to an honest **0.807**.

## Models and results

### 1. Linear Regression: price per night (ADR)

| Metric | Train | Test |
|---|---|---|
| R² | 0.630 | **0.623** |
| RMSE | | 30.77 |
| MAE | | 22.35 |

Train and test R² are almost identical, so the model does not overfit. It explains about 62% of the variation in price.

### 2. Logistic Regression: cancellation risk

The split is stratified on `is_canceled` so the 27.9% cancellation rate is the same in train and test.

| Metric | Threshold 0.50 | **Threshold 0.35 (used)** |
|---|---|---|
| Accuracy | 0.807 | 0.790 |
| Precision | 0.693 | 0.601 |
| Recall | 0.548 | **0.734** |
| F1 | 0.612 | 0.661 |
| ROC-AUC | 0.865 | 0.865 |
| Baseline accuracy | 0.721 | 0.721 |

**Why the threshold is 0.35.** At 0.50 the model missed 45% of the real cancellations. For a hotel, a cancellation that nobody saw coming costs more than one extra confirmation call. Lowering the threshold to 0.35 raises recall from 0.55 to 0.73, and the price is a lower precision.

Confusion matrix at 0.35 (17,116 test bookings):

| | Predicted: stays | Predicted: cancels |
|---|---|---|
| **Actual: stays** | 10,028 | 2,321 (false alarms) |
| **Actual: cancels** | 1,267 (missed) | 3,500 (caught) |

### 3. K-Means: five booking segments

Segments are built from 7 behaviour features: `lead_time`, `adr`, `total_nights`, `total_guests`, `total_of_special_requests`, `required_car_parking_spaces`, `booking_changes`. All features are standardised first because K-Means depends on distances. The result is **k = 5** with a silhouette score of **0.207**.

| Segment | Share of bookings | Avg lead time | Avg ADR | Cancellation rate | Description |
|---|---|---|---|---|---|
| Early Planners | 45.3% | 120 days | 92.5 | 36% | Book far ahead for long stays at a regular price |
| Last-Minute Stays | 23.9% | 8 days | 89.6 | 16% | Book days before arrival |
| Premium Groups | 17.9% | 82 days | 172 | 39% | Larger groups, highest price per night, many requests |
| Resort Drivers | 8.1% | 54 days | 113 | 0% | Guests who ask for parking, mostly at the Resort Hotel |
| Frequent Modifiers | 4.8% | 110 days | 109 | 22% | Change their booking often (about 2.6 changes) |

Early Planners and Premium Groups together are 63% of all bookings and have the highest cancellation rates.

## What drives cancellations and price

**Cancellation risk goes up with**
- **A long lead time.** Bookings made far in advance are cancelled much more often than last-minute ones (36% for Early Planners against 16% for Last-Minute Stays).
- **Certain booking sources**: some countries (Portugal stands out in the model), some agents, and bookings through online travel agencies.
- **No special requests and no parking request.** In the model, bookings with zero requests carry a higher cancellation probability.
- **Non-refundable deposits.** This shows a very high cancellation rate in this dataset. It is a known quirk of the data, not a business recommendation.

**Cancellation risk goes down with**
- Short lead times.
- Special requests and parking requests.
- Repeat guests with earlier completed stays.

**Price per night (ADR).** The clearest pattern is in the segments: Premium Groups (larger parties with many special requests) pay the highest rate at 172, while Early Planners and Last-Minute Stays sit near 90. The Linear model uses hotel, arrival month, room type, party size, stay length, booking channel and the other booking features to estimate the price.

## Power BI dashboard

The dashboard in [`powerbi/Hotel.pbix`](powerbi/Hotel.pbix) is built on the cleaned data and the model outputs.

Headline numbers (cleaned data):

| KPI | Value |
|---|---|
| Total bookings | ~86K |
| Cancellation rate | 27.85% |
| Average ADR | 108.51 |
| Realized revenue | 22.97M |
| Lost revenue (cancellations) | 11.48M |

**Overview**

![Overview](images/overview.png)

**Cancellation analysis**

![Cancellation analysis](images/cancellation-analysis.png)

**Customer segments** (from K-Means)

![Customer segments](images/customer-segments.png)

**Customers and channels**

![Customers and channels](images/customers-and-channels.png)

**Pricing analysis**

![Pricing analysis](images/pricing-analysis.png)

**Key insights**

![Key insights](images/key-insights.png)

**Model results** (actual versus predicted ADR on the test set)

![Model results](images/model-results.png)

## Streamlit app

The web app scores a booking with all three models at once. It has a sidebar form for one booking and four tabs.

| Tab | What it shows |
|---|---|
| Linear: ADR | Predicted price per night and the model metrics |
| Logistic: Cancellation | Cancellation probability, a risk bar, the decision at threshold 0.35, and model metrics |
| K-Means: Segment | The segment of the booking, and a profile of all five segments |
| Upload & Predict | Enter rows in a table, or upload a CSV or Excel file with many bookings |

After you press **Predict**, a banner at the top tells you which cluster the booking belongs to.

**Upload & Predict**
- Type one or more bookings into the table and get the cluster, cancellation probability and ADR for each row.
- Or upload a CSV or Excel file (up to 3,000 rows). A template file can be downloaded from the tab.
- If the file has an `is_canceled` column, the app computes accuracy, precision, recall, F1 and a confusion matrix. If it has an `adr` column, it computes MAE and RMSE.
- The predictions can be downloaded as a CSV.

![Linear ADR tab](images/linear-adr.png)

![Logistic cancellation tab](images/logistic-cancellation.png)

![K-Means segment tab](images/key-mean.png)

![Upload and predict tab](images/upload-and-predict.png)

**How a prediction works.** `inference.py` takes a booking as a dictionary and repeats the exact training steps (feature engineering, `log1p`, one-hot encoding, column order, scaling), then runs the three saved models and returns the price, the cancellation probability, the decision and the segment. It was checked against 300 real bookings from each split and matches the notebook results exactly.

## Run the app locally

Python 3.13 is recommended: `scikit-learn==1.6.1`, which the saved models need, does not install on Python 3.14.

```
git clone https://github.com/m62489496-malak/hotel-booking-ml.git
cd hotel-booking-ml/app
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

On macOS or Linux, activate the environment with `source venv/bin/activate`. The app opens at `http://localhost:8501`.

## Repository structure

```
hotel-booking-ml/
  app/
    app.py                    Streamlit app
    inference.py              predict_booking(): loads the models and scores a booking
    requirements.txt
    .streamlit/               app theme
    models/
      linear_model.pkl, scaler_linear.pkl, feature_columns.pkl
      logistic_model.pkl, scaler_logistic.pkl, scale_cols.pkl
      kmeans_model.pkl, scaler_kmeans.pkl, km_features.pkl, cluster_names.pkl
      config.json, options.json, metrics.json
  data/
    hotel_bookings.csv            raw dataset
    hotel_cleaned_powerbi.csv     cleaned data used by Power BI
    hotel_with_clusters.csv       every booking with its cluster
    linear_train.csv, linear_test.csv
    predicted_vs_actual.csv       actual and predicted ADR on the test set
  notebooks/
    hotel_booking_demand.ipynb    cleaning, modelling and saving the models
  powerbi/
    Hotel.pbix
  presentation/                   project presentation (PDF)
  images/                         screenshots of the app and the dashboard
```

## Limitations

- **Booking-time information.** `required_car_parking_spaces` is usually recorded at arrival and `booking_changes` happens after the booking, so both are only partly known when a booking is made. This is why the Resort Drivers segment shows 0% cancellations.
- **Non-refundable deposits** show a very high cancellation rate in this dataset, which is a known data artifact.
- **Overlapping segments.** The silhouette score is 0.207 (below 0.25), so the segments overlap somewhat. Treat them as descriptive booking types, not sharply separated groups.
- **The price model explains 62%** of the variation in ADR. Other factors outside this dataset also affect price.
- **Statistical estimates.** The predictions are estimates and the model is sensitive to country, agent and special requests. Unusual combinations can produce extreme probabilities.

## Tools

Python, pandas, NumPy, scikit-learn, joblib, Google Colab, Streamlit, Power BI (Power Query and DAX), VS Code, Git and GitHub.

## Author

**Malak Nasser**
