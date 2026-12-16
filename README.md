<div align="center">

# MTTRF - Interstate Traffic: Repeated Hours, a Midnight-Only Holiday Flag and Day-Ahead Forecasts
### 48,204 Rows on 52,551 Hours of I-94 Westbound (Minneapolis-St Paul, 2012-2018), Same Hour Last Week vs LightGBM, Shuffled Folds vs the Final Year

<br/>

![Data](https://img.shields.io/badge/Data-UCI%20Metro%20Interstate%20Traffic-111827?style=flat-square)
![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)
![Models](https://img.shields.io/badge/Models-Naive%20%7C%20LightGBM-0F766E?style=flat-square)
![WAPE](https://img.shields.io/badge/WAPE%20final%20year-6.5%25-D97706?style=flat-square)
![Charter](https://img.shields.io/badge/Charter-ELMAS.md%20Compliant-0F766E?style=flat-square)
![License](https://img.shields.io/badge/License-MIT-64748B?style=flat-square)

<br/>

**How many vehicles will pass tomorrow, hour by hour? The raw file repeats 7,629 hours, misses 11,976 others and marks holidays only on the midnight row. This project repairs the hourly grid, spreads the holiday flag to the whole day and measures day-ahead forecasts on the final year it never saw.**

</div>

<br/>

<table align="center">
<tr>
<td align="center"><h2>193 → 215</h2><sub>LightGBM MAE (vehicles/h), shuffled raw rows vs final year</sub></td>
<td align="center"><h2>-37%</h2><sub>final-year MAE vs same hour last week (343)</sub></td>
<td align="center"><h2>403 → 347</h2><sub>holiday MAE, flag at midnight only vs whole day</sub></td>
<td align="center"><h2>-1.9%</h2><sub>MAE gain from observed weather (not known a day ahead)</sub></td>
</tr>
</table>

---

## Table of Contents

1. [Problem & Protocol](#problem--protocol)
2. [Key Contributions](#key-contributions)
3. [Tech Stack](#tech-stack)
4. [System Architecture](#system-architecture)
5. [Data Dictionary & Audit](#data-dictionary--audit)
6. [Models & Hyperparameters](#models--hyperparameters)
7. [Results](#results)
8. [Visual Evidence](#visual-evidence)
9. [Quickstart & Reproduction](#quickstart--reproduction)
10. [Project Structure](#project-structure)
11. [Scientific Conclusion](#scientific-conclusion)
12. [Roadmap](#roadmap)
13. [Author](#author)

---

## Problem & Protocol

The **UCI Metro Interstate Traffic Volume** dataset (id 492, Hogue, 2019) counts westbound vehicles per hour at a MnDOT station on I-94 between Minneapolis and St Paul, from October 2012 to September 2018, with weather from OpenWeatherMap and a holiday column.

- **Audit first.** Repeated hours (one row per weather description), missing hours, sentinel values, holiday coverage.
- **Repair.** One row per hour on a complete grid; 0 K temperatures and a 9,831 mm rain hour set to missing; holiday copied to all 24 hours of its date.
- **Day-ahead inputs.** Calendar, volume 24 h and 168 h earlier, holiday flag; optionally the same hour's observed weather (an upper bound, since tomorrow's weather is not known).
- **Three validations.** Shuffled 5-fold on raw rows (repeats included), shuffled 5-fold on unique hours, and train to September 2017 / test October 2017 to September 2018.

---

## Key Contributions

| Component | Implementation | Impact |
|---|---|---|
| **Hourly Grid** | Drop repeats, reindex | 7,629 repeats (identical volume in 100% of cases), 11,976 missing hours, 59% of 2015 empty |
| **Holiday Repair** | Flag the whole date | 61 flagged rows become 1,203 holiday hours; holiday MAE 403 → 347 |
| **Validation Ladder** | Raw shuffled, unique shuffled, forward | 193 → 202 → 215 MAE for the same model |
| **Weather Ceiling** | Same-hour observed weather | Only 2% better: calendar and lags carry the forecast |

---

## Tech Stack

| Layer | Tools |
|---|---|
| **Language & Shell** | Python 3.10+, PowerShell (`run.ps1`) |
| **Data** | `pandas`, `numpy` |
| **Models** | `lightgbm`, `scikit-learn` (`KFold`) |
| **Visualization** | `matplotlib` (300 DPI PNG) |
| **Testing** | `pytest` (10 tests: sentinels, holiday spreading, grid and lags, scoring, real-file audit, `ELMAS.md` AST audit) |

---

## System Architecture

```mermaid
flowchart LR
    A["Metro_Interstate_Traffic_Volume (48,204 rows)"] --> B["Audit: repeats, gaps, sentinels, holidays"]
    B --> C["Hourly grid + holiday whole day"]
    C --> D["Calendar + lags 24 h / 168 h"]
    D --> E["Same hour last week"]
    D --> F["LightGBM (3 feature sets)"]
    E --> G["Shuffled raw / unique hours"]
    F --> G
    E --> H["Final year Oct 2017 - Sep 2018"]
    F --> H
    H --> I["Holiday vs other days"]

    style B fill:#FEF3C7,stroke:#D97706,color:#0F172A
    style C fill:#CCFBF1,stroke:#0F766E,color:#0F172A
    style H fill:#FFE4E6,stroke:#BE123C,color:#0F172A
```

---

## Data Dictionary & Audit

| Column | Meaning |
|---|---|
| `traffic_volume` | Westbound vehicles in the hour (target) |
| `holiday` | US national or regional holiday name, only on the 00:00 row |
| `temp` | Kelvin |
| `rain_1h`, `snow_1h` | mm in the hour |
| `clouds_all` | Cloud cover % |
| `weather_main` | Short description (Clear, Clouds, Rain, Snow...) |
| `date_time` | Local hour |

| Check | Value |
|---|---:|
| Raw rows | 48,204 |
| Rows repeating an hour already present | 7,629 |
| Hours in range / missing | 52,551 / 11,976 |
| Temperature at 0 K | 10 |
| Rain over 100 mm in an hour | 1 |
| Rows with a holiday name | 61 |
| Hours on a holiday date | 1,203 |

Missing hours by year: 2013 16.7%, 2014 48.6%, 2015 59.0%, 2016 10.8%, 2017 0.5%, 2018 0.3%.

---

## Models & Hyperparameters

| Model | Settings |
|---|---|
| Same hour last week | Volume 168 h earlier |
| LightGBM | 600 trees, learning rate 0.05, 63 leaves, min 30 rows per leaf, 80% subsampling, missing lags left to the trees |

All models are scored on the same hours: an observed volume and an observed volume one week earlier.

---

## Results

| Validation | Feature set | Model | Hours | MAE | WAPE |
|---|---|---|---:|---:|---:|
| Shuffled, raw rows | Holiday whole day | LightGBM | 44,597 | **193.4** | 5.96% |
| Shuffled, unique hours | Holiday whole day | LightGBM | 37,519 | 202.3 | 6.18% |
| Final year | Holiday whole day | Same hour last week | 8,706 | 342.9 | 10.30% |
| Final year | Holiday as given | LightGBM | 8,706 | 224.2 | 6.74% |
| Final year | Holiday whole day | LightGBM | 8,706 | **215.1** | 6.46% |
| Final year | Same + observed weather | LightGBM | 8,706 | 211.1 | 6.34% |

Final year, holiday dates (263 hours) vs other days: naive 1,016 vs 322; LightGBM flag as given 403 vs 219; whole day 347 vs 211; with weather 341 vs 207.

- **Repeats and shuffling flatter by 11%.** 193 on raw rows, 202 on unique hours, 215 on the next year.
- **The holiday column was broken, not useless.** Spread to the whole day, it removes 14% of the holiday error.
- **Weather is worth 2%,** and that is with perfect knowledge of it. A real day-ahead system would get less.

---

## Visual Evidence

<p align="center"><img src="images/mttrf_missing_hours.png" width="70%"/></p>
<p align="center"><img src="images/mttrf_error_by_setting.png" width="90%"/></p>
<p align="center"><img src="images/mttrf_thanksgiving_week.png" width="85%"/></p>

---

## Quickstart & Reproduction

```powershell
pip install -r requirements.txt
.\run.ps1                       # or: python main.py
python -m pytest -q             # 10 tests
jupyter notebook notebooks/mttrf_interstate_traffic_study.ipynb
```

The raw file is included in `data/raw/` (UCI, CC BY 4.0).

---

## Project Structure

```text
MTTRF/
├── main.py
├── data/raw/Metro_Interstate_Traffic_Volume.csv.gz
├── src/
│   ├── core/                                 # frozen config, contracts
│   ├── ingestion/traffic_loader.py           # schema, sentinels, holidays, hourly grid, lags, audit
│   ├── features/traffic_features.py          # feature sets, scoring rows
│   ├── modeling/traffic_models.py            # naive, LightGBM, shuffled vs final year
│   ├── evaluation/traffic_evaluation.py      # MAE, WAPE, holidays, gaps, trace
│   └── visualization/mttrf_static_figures.py
├── notebooks/mttrf_interstate_traffic_study.ipynb
├── tests/
└── images/
```

---

## Scientific Conclusion

Hourly traffic on this road is mostly calendar and last week. LightGBM beats the naive forecast by 37% on a year it never saw. The largest gains come from data repair, not from extra inputs: one row per hour, and a holiday flag that covers the whole holiday.

---

## Roadmap

- Days around holidays (bridges, Friday after Thanksgiving) as their own flag.
- Weather forecasts instead of observations.
- Prediction intervals for event days.

---

## Author

**elm-as** · ElmasCore, "From Data to Systems" · part of the [DataScience hub](https://github.com/elm-as/DataScience)

Data: Hogue, J. (2019). *Metro Interstate Traffic Volume*. UCI Machine Learning Repository (id 492), CC BY 4.0.
