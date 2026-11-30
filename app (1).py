"""EduPro: Predictive Modeling for Course Demand and Revenue Forecasting.
Run:  streamlit run app.py     (put the 4 CSV files in a data/ folder next to this file)
"""
from pathlib import Path
import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

st.set_page_config(page_title="EduPro Forecast", layout="wide")
DATA = Path(__file__).parent / "data"


@st.cache_data
def load():
    m = pd.read_csv(DATA / "master_data.csv")
    pred = pd.read_csv(DATA / "predictions_oct_dec.csv")
    jan = pd.read_csv(DATA / "jan_forecast.csv")
    cat = pd.read_csv(DATA / "category_revenue.csv")
    keys = ["CourseID", "CourseName", "CourseCategory", "CourseLevel", "CourseType",
            "CoursePrice", "CourseDuration", "CourseRating"]
    ct = (m.groupby(keys).agg(Enrolled=("TransactionID", "count"), Revenue=("Amount", "sum"),
                              InstructorYears=("YearsOfExperience", "mean")).reset_index()
          .merge(jan[["CourseID", "PredEnrollments", "PredRevenue"]], on="CourseID"))
    return m, pred, jan, cat, ct


@st.cache_resource
def train_models(m):
    """Course x month panel, time split (Jan-Sep train, Oct-Dec test), as in the notebook."""
    c = (m.groupby(["CourseID", "CourseCategory", "CourseLevel", "CourseType", "CoursePrice",
                    "CourseDuration", "CourseRating"])
         .agg(AvgTeacherExp=("YearsOfExperience", "mean"), AvgTeacherRating=("TeacherRating", "mean"))
         .reset_index())
    full = pd.MultiIndex.from_product([c.CourseID, range(1, 13)], names=["CourseID", "MonthNum"]).to_frame(index=False)
    e = m.groupby(["CourseID", "MonthNum"]).size().rename("enrollments").reset_index()
    p = (full.merge(e, how="left").fillna({"enrollments": 0}).merge(c, on="CourseID")
         .sort_values(["CourseID", "MonthNum"]).reset_index(drop=True))
    p["IsPaid"] = (p.CourseType == "Paid").astype(int)
    p["Quarter"] = (p.MonthNum - 1) // 3 + 1
    g = p.groupby("CourseID").enrollments
    p["lag1"] = g.shift(1)
    p["roll3"] = g.transform(lambda s: s.shift(1).rolling(3).mean())
    p = pd.get_dummies(p.dropna(), columns=["CourseCategory", "CourseLevel"], drop_first=True)
    feats = [x for x in p.columns if x not in ["CourseID", "CourseType", "enrollments"]]
    tr, te = p[p.MonthNum <= 9], p[p.MonthNum >= 10]
    Xtr, Xte, ytr, yte = tr[feats].astype(float), te[feats].astype(float), tr.enrollments, te.enrollments
    rf = RandomForestRegressor(n_estimators=300, max_depth=5, random_state=42).fit(Xtr, ytr)
    out = {"Baseline (3-month avg)": te.roll3, "Linear Regression": LinearRegression().fit(Xtr, ytr).predict(Xte),
           "Random Forest": rf.predict(Xte)}
    res = pd.DataFrame([{"Model": k, "MAE": mean_absolute_error(yte, v),
                         "RMSE": float(np.sqrt(mean_squared_error(yte, v))), "R2": r2_score(yte, v)}
                        for k, v in out.items()]).round(3)
    imp = pd.Series(rf.feature_importances_, index=feats).sort_values().tail(10)
    return res, imp


@st.cache_resource
def whatif_model(ct):
    """Course-level model: average monthly enrollments from course attributes (60 courses)."""
    X = pd.get_dummies(ct[["CoursePrice", "CourseDuration", "CourseRating", "InstructorYears", "CourseLevel"]],
                       columns=["CourseLevel"])
    rf = RandomForestRegressor(n_estimators=200, max_depth=4, random_state=42).fit(X, ct.Enrolled / 12)
    return rf, list(X.columns)


m, pred, jan, catrev, ct = load()
f = lambda n: f"{n:,.0f}"

page = st.sidebar.radio("EduPro Forecasting", ["Overview", "Course demand", "Revenue forecast",
                                                "Model performance", "Summary"])
st.sidebar.caption("12 months of data (2025). Forecasts are indicative estimates.")

if page == "Overview":
    st.title("EduPro: demand is steady, revenue follows price")
    a, b, c, d = st.columns(4)
    a.metric("Revenue, 2025", f(m.Amount.sum()))
    b.metric("Enrollments", f(len(m)))
    c.metric("Paid share of enrollments", f"{(m.CourseType == 'Paid').mean():.0%}")
    d.metric("January revenue forecast", f(jan.PredRevenue.sum()))
    l, r = st.columns(2)
    cat = m.groupby("CourseCategory").Amount.sum().sort_values().reset_index()
    l.plotly_chart(px.bar(cat, x="Amount", y="CourseCategory", orientation="h", title="Revenue by category"),
                   use_container_width=True)
    mon = m.groupby("MonthNum").agg(Enrollments=("TransactionID", "count"), Revenue=("Amount", "sum")).reset_index()
    r.plotly_chart(px.line(mon, x="MonthNum", y="Enrollments", markers=True, title="Monthly enrollments").update_yaxes(rangemode="tozero"),
                   use_container_width=True)

elif page == "Course demand":
    st.title("Course demand explorer")
    c1, c2, c3 = st.columns(3)
    cats = c1.multiselect("Category", sorted(ct.CourseCategory.unique()))
    lv = c2.multiselect("Level", sorted(ct.CourseLevel.unique()))
    ty = c3.multiselect("Course type", ["Paid", "Free"])
    s1, s2, s3 = st.columns(3)
    pr = s1.slider("Price range", 0.0, float(ct.CoursePrice.max()), (0.0, float(ct.CoursePrice.max())))
    ra = s2.slider("Minimum rating", float(ct.CourseRating.min()), 5.0, float(ct.CourseRating.min()), 0.1)
    ex = s3.slider("Minimum instructor years", 0.0, float(ct.InstructorYears.max()), 0.0, 0.5)
    q = ct[ct.CoursePrice.between(*pr) & (ct.CourseRating >= ra) & (ct.InstructorYears >= ex)]
    for col, sel in [("CourseCategory", cats), ("CourseLevel", lv), ("CourseType", ty)]:
        if sel:
            q = q[q[col].isin(sel)]
    st.caption(f"{len(q)} courses, {f(q.Enrolled.sum())} enrollments in 2025. "
               f"January forecast: {f(q.PredEnrollments.sum())} enrollments, {f(q.PredRevenue.sum())} revenue.")
    if q.empty:
        st.info("No course matches these filters. Widen the price range or lower the rating.")
    else:
        st.plotly_chart(px.scatter(q, x="CoursePrice", y="Enrolled", color="CourseCategory",
                                   hover_name="CourseName", title="Price vs enrollments"), use_container_width=True)
        st.dataframe(q.drop(columns="CourseID").sort_values("Revenue", ascending=False).round(1),
                     use_container_width=True, hide_index=True)
    st.subheader("Estimate demand for a course profile")
    rf, cols = whatif_model(ct)
    w1, w2, w3, w4, w5 = st.columns(5)
    price = w1.number_input("Price", 0.0, 600.0, 200.0, 10.0)
    dur = w2.number_input("Duration (hours)", 1.0, 100.0, float(ct.CourseDuration.median()))
    level = w3.selectbox("Level", sorted(ct.CourseLevel.unique()))
    yrs = w4.number_input("Instructor years", 0.0, 40.0, float(ct.InstructorYears.median()))
    rating = w5.number_input("Course rating", 1.0, 5.0, 4.0, 0.1)
    row = pd.DataFrame([{**{k: 0 for k in cols}, "CoursePrice": price, "CourseDuration": dur,
                         "CourseRating": rating, "InstructorYears": yrs, f"CourseLevel_{level}": 1}])[cols]
    est = float(rf.predict(row)[0])
    st.metric("Estimated enrollments per month", f"{est:.1f}", f"revenue about {f(est * price)} per month")
    st.caption("Built on only 60 courses and weak relationships. Treat it as a rough range, not a promise.")

elif page == "Revenue forecast":
    st.title("Revenue forecast")
    st.caption("Trained on Jan-Sep, tested on Oct-Dec. Revenue = predicted enrollments x course price.")
    tot = pred[["ActualRevenue", "PredRevenue"]].sum()
    a, b, c = st.columns(3)
    a.metric("Actual, Oct-Dec", f(tot.ActualRevenue))
    b.metric("Predicted, Oct-Dec", f(tot.PredRevenue), f"{(tot.PredRevenue / tot.ActualRevenue - 1):+.1%}")
    c.metric("January forecast", f(jan.PredRevenue.sum()))
    long = catrev.melt("CourseCategory", ["ActualRevenue", "PredRevenue"], var_name="Series", value_name="Revenue")
    st.plotly_chart(px.bar(long, x="CourseCategory", y="Revenue", color="Series", barmode="group",
                           title="Actual vs predicted revenue by category"), use_container_width=True)
    mo = pred.groupby("MonthNum")[["ActualRevenue", "PredRevenue"]].sum().reset_index().melt(
        "MonthNum", var_name="Series", value_name="Revenue")
    l, r = st.columns(2)
    l.plotly_chart(px.line(mo, x="MonthNum", y="Revenue", color="Series", markers=True,
                           title="Actual vs predicted by month")
                   .update_xaxes(dtick=1).update_yaxes(rangemode="tozero"), use_container_width=True)
    jc = jan.groupby("CourseCategory").PredRevenue.sum().sort_values().reset_index()
    r.plotly_chart(px.bar(jc, x="PredRevenue", y="CourseCategory", orientation="h",
                          title="January forecast by category"), use_container_width=True)

elif page == "Model performance":
    st.title("Model performance and feature importance")
    res, imp = train_models(m)
    st.dataframe(res, hide_index=True)
    st.caption("Test set: Oct-Dec, 180 course-month predictions. R2 below zero means the model explains less "
               "variation than a flat average.")
    st.plotly_chart(px.bar(imp.rename_axis("Feature").reset_index(name="Importance"), x="Importance", y="Feature", orientation="h",
                           title="Top 10 feature importances (Random Forest)"), use_container_width=True)

else:
    st.title("Summary for decision makers")
    st.markdown("""
- **Demand is flat.** Monthly enrollments stay between 762 and 899 with no visible trend.
- **Price barely moves demand.** Paid courses average 164 enrollments, free ones 169; all price bands sit at 161-165.
  Revenue per course is about 13K, 46K and 69K, so test price rises on mid and high-band courses first.
- **Three categories carry revenue:** AI, Business and Project Management. Marketing and Machine Learning
  earn almost nothing because their courses are mostly free.
- **Course rating is the best demand signal** (correlation 0.29; price is -0.16).
- **Totals forecast well, single courses do not.** Oct-Dec revenue was predicted within 0.7% overall,
  but course-level R2 stays below zero.
- **Limits:** 12 months of data, no discount field, currency not stated in the dataset.
""")
