import joblib, json
import numpy as np
import pandas as pd

M = "models/"
linear_model    = joblib.load(M + "linear_model.pkl")
logistic_model  = joblib.load(M + "logistic_model.pkl")
scaler_linear   = joblib.load(M + "scaler_linear.pkl")
scaler_logistic = joblib.load(M + "scaler_logistic.pkl")
feature_columns = joblib.load(M + "feature_columns.pkl")
scale_cols      = joblib.load(M + "scale_cols.pkl")
kmeans_model    = joblib.load(M + "kmeans_model.pkl")
scaler_kmeans   = joblib.load(M + "scaler_kmeans.pkl")
km_features     = joblib.load(M + "km_features.pkl")
cluster_names   = joblib.load(M + "cluster_names.pkl")
THRESHOLD = json.load(open(M + "config.json"))["logistic_threshold"]

LOG1P_COLS = ["lead_time", "days_in_waiting_list",
              "previous_cancellations", "previous_bookings_not_canceled"]

CATEGORICAL = ["hotel", "meal", "country", "market_segment",
               "distribution_channel", "reserved_room_type",
               "deposit_type", "agent", "customer_type", "arrival_month_num"]

# الفئات المرجعية اللي اتشالت بـ drop_first (كل أعمدتها بتبقى صفر)
REFERENCE = {"agent": "0", "country": "BEL"}


def _build_features(raw):
    """raw: dict بقيم الحجز الخام. بترجع صف واحد بنفس شكل X_train (قبل الـ scaling)."""
    r = dict(raw)
    r["total_nights"] = r["stays_in_weekend_nights"] + r["stays_in_week_nights"]
    r["total_guests"] = r["adults"] + r.get("children", 0) + r.get("babies", 0)
    r["has_children"] = int((r.get("children", 0) + r.get("babies", 0)) > 0)

    for c in LOG1P_COLS:
        r[c] = np.log1p(r[c])

    row = pd.DataFrame(0.0, index=[0], columns=feature_columns)

    for col in feature_columns:
        if col in r:                      # الأعمدة الرقمية
            row.at[0, col] = r[col]

    for cat in CATEGORICAL:               # الأعمدة الفئوية
        val = str(r[cat])
        if val == REFERENCE.get(cat):     # الفئة المرجعية: كل الأعمدة صفر
            continue
        name = f"{cat}_{val}"
        if name in row.columns:
            row.at[0, name] = 1.0
        elif f"{cat}_Other" in row.columns:
            row.at[0, f"{cat}_Other"] = 1.0
        # غير كده: فئة مرجعية تانية، كل أعمدتها صفر
    return row


def _scale(row, scaler):
    row = row.copy()
    row[scale_cols] = scaler.transform(row[scale_cols])
    return row


def predict_booking(raw):
    feats = _build_features(raw)

    # Logistic
    prob = float(logistic_model.predict_proba(_scale(feats, scaler_logistic))[:, 1][0])

    # Linear (ADR)
    adr_pred = float(linear_model.predict(_scale(feats, scaler_linear))[0])

    # K-Means: بيستخدم adr (من اليوزر لو دخله، وإلا من الـ Linear)
    adr_for_km = raw.get("adr", adr_pred)
    km_raw = {
        "lead_time": np.log1p(raw["lead_time"]),
        "adr": adr_for_km,
        "total_nights": raw["stays_in_weekend_nights"] + raw["stays_in_week_nights"],
        "total_guests": raw["adults"] + raw.get("children", 0) + raw.get("babies", 0),
        "total_of_special_requests": raw["total_of_special_requests"],
        "required_car_parking_spaces": raw["required_car_parking_spaces"],
        "booking_changes": raw["booking_changes"],
    }
    km_row = pd.DataFrame([km_raw])[km_features]
    cluster = int(kmeans_model.predict(scaler_kmeans.transform(km_row))[0])

    return {
        "cancel_probability": prob,
        "will_cancel": int(prob >= THRESHOLD),
        "predicted_adr": adr_pred,
        "cluster": cluster,
        "cluster_name": cluster_names[cluster],
    }
