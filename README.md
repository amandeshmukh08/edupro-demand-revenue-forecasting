# EduPro: Predictive Modeling for Course Demand and Revenue Forecasting

Predicting how many learners enroll in each course and how much revenue the platform earns, so that course launches, pricing and instructor decisions rest on data instead of intuition.

**Tools:** Python (pandas, scikit-learn, XGBoost), Google Colab, Power BI, Streamlit (optional app)

## Business problem
EduPro plans its course catalogue on historical intuition. This project builds:
- a model for **enrollments per course per month**
- **revenue forecasts** at course and category level (forecast enrollments × course price)
- evidence for **pricing and catalogue decisions**

## Data
EduPro Online Platform workbook, Jan–Dec 2025.

| Sheet | Rows | Key fields |
|---|---|---|
| Users | 3,000 | UserID, Age, Gender |
| Teachers | 60 | TeacherID, Expertise, YearsOfExperience, TeacherRating |
| Courses | 60 | CourseCategory, CourseType, CourseLevel, CoursePrice, CourseDuration, CourseRating |
| Transactions | 10,000 | TransactionID, UserID, CourseID, TeacherID, TransactionDate, Amount |

No missing values, duplicates or orphan IDs. 38 of 60 courses are free, so 64% of transactions have an amount of 0.

## Approach
1. Cleaned and merged the four sheets into one master table (10,000 rows).
2. EDA: category revenue, free vs paid, price vs enrollments, monthly trend, top and bottom courses.
3. Built a **course × month** table (60 courses × 12 months) with features: price, course type, level, category, duration, course rating, average teacher rating and experience, month, quarter, last month’s enrollments (lag 1) and 3-month rolling average.
4. **Time-based split:** trained on Jan–Sep, tested on Oct–Dec (no random split, to avoid leakage).
5. Compared a **3-month moving-average baseline** with Linear Regression, Random Forest and XGBoost.
6. Revenue forecast = predicted enrollments × course price, rolled up by category, plus a January 2026 forecast.
7. Power BI dashboard (Overview and Forecast pages).

## Results

| Model | MAE | RMSE | R² |
|---|---|---|---|
| Baseline (3-month average) | 3.17 | 4.08 | -0.238 |
| Linear Regression | 2.94 | 3.81 | -0.079 |
| Random Forest | 2.94 | 3.80 | -0.074 |
| XGBoost | 3.15 | 3.99 | -0.184 |

- Linear Regression and Random Forest cut MAE by about 7% against the baseline; XGBoost barely beats it (3.15 vs 3.17). **R² stays below zero for every model**: month-to-month demand for a single course is close to random in this data.
- **Revenue forecast works at total level.** Oct–Dec revenue: actual 227.2K vs predicted 228.9K (+0.7%). The three largest categories are within about 7%; small categories vary more (for example Digital Marketing).
- January 2026 forecast: about 76K revenue and 840 enrollments.

## Key findings
- **Demand is flat:** 762 to 899 enrollments every month, with no visible trend.
- **Price barely changes demand:** paid courses average 164 enrollments, free courses 169. Low, mid and high price bands each sit at 161–165, yet revenue per course is about 13K, 46K and 69K.
- **Revenue is concentrated:** Artificial Intelligence, Business and Project Management earn most of it. Marketing and Machine Learning earn almost nothing because their courses are mostly free.
- **Course rating is the strongest link to enrollments** (correlation 0.29; price is -0.16).

## Recommendations
1. Test price increases on mid and high-priced courses first, since demand does not drop with price in this data.
2. Review free courses in Marketing and Machine Learning for a paid or freemium option.
3. Improve low-rated courses before discounting.
4. Use forecasts for category and total planning, not for launch or retire decisions on one course.

## Limitations
- Only 12 months of data, so yearly seasonality cannot be tested.
- No discount field, so discount effects are not modelled.
- The data looks synthetic and shows weak patterns; treat forecasts as indicative estimates.
- Currency is not stated in the dataset.

## Power BI dashboard
![Overview](images/dashboard_overview.png)
![Forecast](images/dashboard_forecast.png)

## Streamlit app
A five-page app: overview, course demand explorer (with a demand estimator), revenue forecast, model performance and summary.

```bash
pip install -r requirements.txt
streamlit run app.py
```

Put the four CSV files from `data/` next to `app.py` in a folder named `data`.

![Streamlit overview](images/streamlit_overview.png)
![Streamlit forecast](images/streamlit_forecast.png)

## Documents
- [Executive summary](docs/Executive_Summary.pdf)
- [Research paper](docs/Research_Paper.pdf)

## Repository structure
```
├── notebooks/EduPro_Demand_Revenue_Forecasting.ipynb
├── data/                 # master_data.csv, predictions_oct_dec.csv, category_revenue.csv, jan_forecast.csv
├── dashboard/EduPro_Dashboard.pbix
├── docs/                 # Executive_Summary.pdf, Research_Paper.pdf
├── images/               # dashboard and Streamlit screenshots
├── app.py                # Streamlit app (streamlit run app.py)
├── requirements.txt
└── README.md
```

## Author
Aman Deshmukh
