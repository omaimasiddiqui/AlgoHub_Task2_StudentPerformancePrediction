# Automated Exploratory Data Analysis (EDA) Report

## 1. Dataset Overview
- **Total Rows:** 25000
- **Total Columns:** 16
- **Duplicate Rows:** 10000

## 2. Feature Types
- **Numerical Features (8):** student_id, age, study_hours, attendance_percentage, math_score, science_score, english_score, overall_score
- **Categorical Features (8):** gender, school_type, parent_education, internet_access, travel_time, extra_activities, study_method, final_grade

## 3. Missing Values Report
- ✅ No missing values detected.


## 4. Potential Target Variable(s)
- Automatically detected potential targets: **math_score, science_score, english_score, overall_score, final_grade**

## 5. Statistical Summary (Numerical Features)
|       |   student_id |        age |   study_hours |   attendance_percentage |   math_score |   science_score |   english_score |   overall_score |
|:------|-------------:|-----------:|--------------:|------------------------:|-------------:|----------------:|----------------:|----------------:|
| count |     25000    | 25000      |   25000       |              25000      |   25000      |      25000      |      25000      |      25000      |
| mean  |      7493.04 |    16.4828 |       4.25322 |                 75.0841 |      63.7859 |         63.7453 |         63.6819 |         64.0062 |
| std   |      4323.56 |     1.7039 |       2.16754 |                 14.3732 |      20.8753 |         20.9705 |         20.7927 |         18.932  |
| min   |         1    |    14      |       0.5     |                 50      |       0      |          0      |          0      |         14.5    |
| 25%   |      3743.75 |    15      |       2.4     |                 62.8    |      48.3    |         48.2    |         48.3    |         49      |
| 50%   |      7461.5  |    16      |       4.3     |                 75.1    |      64.1    |         64.1    |         64.2    |         64.2    |
| 75%   |     11252    |    18      |       6.1     |                 87.5    |      80      |         80      |         80      |         79      |
| max   |     15000    |    19      |       8       |                100      |     100      |        100      |        100      |        100      |