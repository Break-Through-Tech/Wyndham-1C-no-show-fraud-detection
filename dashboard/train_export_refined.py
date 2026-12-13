"""
train_export_refined_updated.py: train the refined fraud model and its hard-to-fake backstop, score a new
month, and write the files the dashboard reads.

    python train_export_refined_updated.py --data-dir /path/to/folder/with/parquets

Reads   bookings_train_may_june_1.parquet, bookings_test_july_1.parquet   (training, May-July)
        bookings_test_september.parquet                                   (scored, fresh accounts)
Writes  dashboard_data_refined.json          one alert per booking either model flags, with per-signal reasons
        models/ebm_model_refined.joblib      both trained models, their features, cutoffs and reference scores
        models/run_summary_refined.json      metrics for this run

How the two models combine: a booking is flagged when the refined model OR the hard-to-fake model
crosses its cutoff. The risk score shown is the higher of the two models' 0-100 scores, and the
reasons come from whichever model gave that score.
"""
import argparse
import json
import os
import time

import joblib
import numpy as np
import pandas as pd
from interpret.glassbox import ExplainableBoostingClassifier
from sklearn.metrics import average_precision_score
from sklearn.model_selection import GroupShuffleSplit

import export_scores
from export_scores import export_alerts, to_score

HERE = os.path.dirname(os.path.abspath(__file__))
COLS = ["confirmation_number", "member_number", "booking_timestamp", "check_in_date", "check_out_date",
        "cancellation_date", "rate_code", "room_revenue", "points_earned", "booking_channel",
        "qualification_code", "member_enrollment_date", "member_enrollment_source", "first_name",
        "last_name", "email", "phone_number", "data_month", "is_fraud", "site_id", "site_name", "country"]
TEAM = ["enrolled_online", "email_initial_lastname_format", "los_nights", "booking_channel",
        "enrolled_within_30d", "lead_time_days"]
HARD_TO_FAKE = ["enrolled_within_30d", "phone_prefix_accounts_at_booking", "bookings_prior7d", "noshows_last30d",
                "is_sdc4", "is_late_cancel", "los_nights"]
REFINED = TEAM + [f for f in HARD_TO_FAKE if f not in TEAM]
SETTINGS = dict(interactions=3, outer_bags=4, max_rounds=2000, random_state=42)
NOSHOW_LAG_DAYS = 2
REGION = {"US": "NAMER", "CA": "NAMER", "MX": "LATAM", "BR": "LATAM", "AR": "LATAM", "CO": "LATAM",
          "CN": "APAC", "JP": "APAC", "IN": "APAC", "AU": "APAC", "ID": "APAC", "TH": "APAC", "VN": "APAC",
          "SG": "APAC", "KR": "APAC", "BT": "APAC",
          "GB": "EMEA", "DE": "EMEA", "FR": "EMEA", "ES": "EMEA", "IT": "EMEA", "TR": "EMEA", "AE": "EMEA",
          "PT": "EMEA", "SM": "EMEA"}

# Plain-English reasons for the new signals (added to the dashboard's existing list)
export_scores.TEXT.update({
    "phone_prefix_accounts_at_booking": ("Shared phone number", lambda r: f"{int(r.phone_prefix_accounts_at_booking)} accounts already used this phone prefix when it was booked"),
    "bookings_prior7d": ("Rapid bookings", lambda r: f"{int(r.bookings_prior7d)} other booking{'' if r.bookings_prior7d == 1 else 's'} by this member in the 7 days before"),
    "noshows_last30d": ("Repeat no-shows", lambda r: f"{int(r.noshows_last30d)} no-show{'' if r.noshows_last30d == 1 else 's'} by this member in the 30 days before"),
    "los_nights": ("Stay length", lambda r: f"{int(r.los_nights)}-night stay booked"),
    "enrolled_online": ("Online enrollment", lambda r: "Loyalty account was created online" if r.enrolled_online else "Loyalty account was created by phone or at a hotel"),
})


def phone_prefix(s):
    return s.astype(str).str.replace(r"\D", "", regex=True).str[:9]


def load_cohort(paths):
    """All member bookings (for history features) plus the member no-shows and late cancels to score."""
    members = pd.concat([pd.read_parquet(p, columns=["member_number", "booking_timestamp", "phone_number", "member_enrollment_date"],
                                         filters=[("member_number", "!=", "")]) for p in paths], ignore_index=True)
    members = members[members.member_number.notna()]
    noshows = pd.concat([pd.read_parquet(p, columns=COLS, filters=[("qualification_code", "in", ["QNS", "QXY"])])
                         for p in paths], ignore_index=True)
    return members, noshows[noshows.member_number.notna()].copy()


def build_features(members, df):
    """Every feature uses only what was known when the booking was made."""
    booking_ts = pd.to_datetime(df.booking_timestamp)
    booking_day = booking_ts.dt.normalize()
    check_in, check_out = pd.to_datetime(df.check_in_date), pd.to_datetime(df.check_out_date)
    enrolled = pd.to_datetime(df.member_enrollment_date)

    first_booking = pd.to_datetime(members.booking_timestamp).groupby(members.member_number).min().dt.normalize()
    df["account_age_at_first_booking"] = (first_booking.reindex(df.member_number).values - enrolled.values).astype("timedelta64[D]").astype(int)

    df["lead_time_days"] = (check_in - booking_day).dt.days
    df["los_nights"] = (check_out - check_in).dt.days.clip(lower=1)
    df["enrolled_online"] = df.member_enrollment_source.isin(["ONLINE_WEB", "ONLINE_APP"]).astype(int)
    df["enrolled_within_30d"] = (df.account_age_at_first_booking <= 30).astype(int)
    df["is_sdc4"] = (df.rate_code == "SDC4").astype(int)
    df["is_late_cancel"] = (df.qualification_code == "QXY").astype(int)

    handle = df.email.str.lower().str.split("@").str[0].fillna("")
    first = df.first_name.str.lower().str.replace(r"[^a-z]", "", regex=True).fillna("")
    last = df.last_name.str.lower().str.replace(r"[^a-z]", "", regex=True).fillna("")
    df["email_initial_lastname_format"] = [int(h.startswith(f[:1] + l) and not h.startswith(f + l)) if f and l else 0
                                           for h, f, l in zip(handle, first, last)]

    # accounts that had enrolled with this phone prefix by the booking day
    m = members.assign(prefix=phone_prefix(members.phone_number)).drop_duplicates(["member_number", "prefix"])
    m["enrolled"] = pd.to_datetime(m.member_enrollment_date).values.astype("datetime64[D]")
    by_prefix = {k: np.sort(g.enrolled.values) for k, g in m.groupby("prefix")}
    days = booking_day.values.astype("datetime64[D]")
    empty = np.array([], "datetime64[D]")
    df["phone_prefix_accounts_at_booking"] = [np.searchsorted(by_prefix.get(p, empty), d, side="right")
                                              for p, d in zip(phone_prefix(df.phone_number).values, days)]

    # this member's bookings in the 7 days before this one
    by_member = {k: np.sort(pd.to_datetime(g.booking_timestamp).values.astype("datetime64[s]")) for k, g in members.groupby("member_number")}
    ts = booking_ts.values.astype("datetime64[s]")
    week = np.timedelta64(7 * 86400, "s")
    df["bookings_prior7d"] = [np.searchsorted(by_member[k], t, side="left") - np.searchsorted(by_member[k], t - week, side="left")
                              for k, t in zip(df.member_number.values, ts)]

    # this member's no-shows that had checked out 2-30 days before the booking day
    checkouts = {}
    for k, c in zip(df.member_number.values, check_out.values.astype("datetime64[D]")):
        checkouts.setdefault(k, []).append(c)
    checkouts = {k: np.sort(np.array(v)) for k, v in checkouts.items()}
    lag, window = np.timedelta64(NOSHOW_LAG_DAYS, "D"), np.timedelta64(30, "D")
    df["noshows_last30d"] = [np.searchsorted(checkouts[k], d - lag, side="right") - np.searchsorted(checkouts[k], d - window, side="left")
                             for k, d in zip(df.member_number.values, days)]

    # columns the dashboard's alert card reads
    df["members_sharing_phone_prefix"] = df.phone_prefix_accounts_at_booking
    df["m_mtd_noshows"] = df.noshows_last30d
    df["site_country"] = df.country.fillna("")
    df["site_region"] = df.site_country.map(REGION).fillna("Other")
    return df.reset_index(drop=True)


def pick_cutoff(df, features):
    """Fit on 80% of members, then cut halfway between the highest normal and lowest fraud score on the other 20%."""
    fit_idx, val_idx = next(GroupShuffleSplit(1, test_size=0.2, random_state=42).split(df, groups=df.member_number))
    fit, val = df.iloc[fit_idx], df.iloc[val_idx]
    model = ExplainableBoostingClassifier(**SETTINGS).fit(fit[features], fit.is_fraud)
    score, y = model.decision_function(val[features]), val.is_fraud.values
    if score[y == 1].min() > score[y == 0].max():
        return (score[y == 0].max() + score[y == 1].min()) / 2
    from sklearn.metrics import f1_score
    candidates = np.unique(np.quantile(score, np.linspace(0.8, 0.9999, 400)))
    return max(candidates, key=lambda t: f1_score(y, score >= t))


def name_interactions(model):
    """Give pairwise terms like "a & b" a readable reason, e.g. "Shared phone number + Stay length"."""
    for term in model.term_names_:
        if " & " in term and term not in export_scores.TEXT:
            parts = [export_scores.TEXT.get(t, (t.replace("_", " ").capitalize(), None))[0] for t in term.split(" & ")]
            label = " + ".join(dict.fromkeys(parts))
            export_scores.TEXT[term] = (label, lambda r, label=label: f"{label} together raised the score")


def train(df, features):
    cutoff = pick_cutoff(df, features)
    model = ExplainableBoostingClassifier(**SETTINGS).fit(df[features], df.is_fraud)
    name_interactions(model)
    return {"model": model, "features": features, "cutoff": float(cutoff),
            "ref_logits": model.decision_function(df[features])}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", default=".")
    ap.add_argument("--train", nargs="+", default=["bookings_train_may_june_1.parquet", "bookings_test_july_1.parquet"])
    ap.add_argument("--score", nargs="+", default=["bookings_test_september.parquet"])
    ap.add_argument("--out-dir", default=HERE)
    a = ap.parse_args()
    os.makedirs(os.path.join(a.out_dir, "models"), exist_ok=True)

    print("1/4 building features ...")
    t0 = time.time()
    train_df = build_features(*load_cohort([os.path.join(a.data_dir, p) for p in a.train]))
    test = build_features(*load_cohort([os.path.join(a.data_dir, p) for p in a.score]))
    print(f"    train {len(train_df):,} rows ({int(train_df.is_fraud.sum()):,} fraud) | "
          f"score {len(test):,} rows ({int(test.is_fraud.sum()):,} fraud) | {time.time() - t0:.0f}s")

    print("2/4 training the refined model and the hard-to-fake backstop ...")
    models = {"refined": train(train_df, REFINED), "hard_to_fake": train(train_df, HARD_TO_FAKE)}

    print("3/4 scoring ...")
    logit, score, flag = {}, {}, {}
    for name, m in models.items():
        logit[name] = m["model"].decision_function(test[m["features"]])
        score[name] = to_score(logit[name], m["ref_logits"])
        flag[name] = logit[name] >= m["cutoff"]
    flagged = flag["refined"] | flag["hard_to_fake"]
    use_htf = score["hard_to_fake"] > score["refined"]

    print("4/4 writing dashboard files ...")
    alerts = []
    for name, rows in [("refined", flagged & ~use_htf), ("hard_to_fake", flagged & use_htf)]:
        m = models[name]
        part = export_alerts(m["model"], test[rows], m["features"], m["ref_logits"],
                             out=os.devnull, min_score=0)
        for x in part:
            x["model"] = name
        alerts += part
    # a flagged booking always shows at the dashboard's default minimum score of 30
    for x in alerts:
        x["score"] = max(x["score"], 30)
    alerts.sort(key=lambda x: (x["date"], -x["score"]))
    with open(os.path.join(a.out_dir, "dashboard_data_refined.json"), "w") as f:
        json.dump(alerts, f)
    joblib.dump(models, os.path.join(a.out_dir, "models", "ebm_model_refined.joblib"))

    y = test.is_fraud.to_numpy()
    summary = {"model": "refined EBM + hard-to-fake backstop", "trained_on": a.train, "scored": a.score,
               "alerts": int(flagged.sum()), "fraud_caught": int(y[flagged].sum()), "fraud_total": int(y.sum()),
               "recall": round(float(y[flagged].sum() / max(y.sum(), 1)), 4),
               "precision": round(float(y[flagged].mean()), 4) if flagged.any() else 0.0,
               "false_alarms": int((flagged & (y == 0)).sum()),
               "pr_auc_refined": round(float(average_precision_score(y, logit["refined"])), 4),
               "flagged_by_refined_only": int((flag["refined"] & ~flag["hard_to_fake"]).sum()),
               "flagged_by_backstop_only": int((~flag["refined"] & flag["hard_to_fake"]).sum()),
               "flagged_by_both": int((flag["refined"] & flag["hard_to_fake"]).sum())}
    json.dump(summary, open(os.path.join(a.out_dir, "models", "run_summary_refined.json"), "w"), indent=2)
    print(f"wrote {len(alerts):,} alerts")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()