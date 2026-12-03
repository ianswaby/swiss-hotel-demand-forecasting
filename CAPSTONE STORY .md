# Forecasting Swiss Hotel Demand: When Does a Model Beat "Same as Last Year"?

*Capstone project, MSBA, Franklin University.*
*Code: [swiss_hotel_models_final.ipynb](swiss_hotel_models_final.ipynb), [swiss_hotel_forecasting.ipynb](swiss_hotel_forecasting.ipynb), and [build_visitor_features.py](build_visitor_features.py)*

## The Problem

Hotels and tourism boards commit to staffing, pricing, and capacity before they know how many guests will arrive. A forecast is only useful if it beats the easy alternative: assuming next month looks like the same month last year. My question is whether more advanced models actually improve on that baseline, and in which markets.

## The Data Journey

I used Swiss Federal Statistical Office (FSO) data on hotel supply and demand: monthly figures for 186 communes from January 2013 to September 2026. The file looked complete at first, but it wasn't.

- Several communes had long blank stretches that all ended in January of some year. The pattern looks like municipal mergers, where the new commune only exists from the merger date.
- Moutier appeared as two separate communes because it changed cantons, so I combined it into one series.
- I dropped six communes with under eight years of history and kept 179. I filled 80 short gaps by interpolation and flagged them.
- Demand fell sharply in 2020 and recovered by 2022, so I left March 2020 to March 2023 out of the training data.
- I added a second FSO table with visitors' country of residence. Its Swiss, neighboring country, and overseas shares come from a table whose totals matched the hotel file's overnight stays in every commune-month I compared, which gave me confidence the two tables line up.

## The Solution

I split the data by time: training through September 2024, validation from October 2024 to September 2025, and a final test year from October 2025 to September 2026. I scored every model with WAPE (forecast error as a percentage of actual demand), so large and small communes can be compared fairly. Both models predict the change from last year, so they start from the baseline and only add a correction. Every feature uses only information available 12 months earlier.

I tried four XGBoost settings on the validation year, and they all landed within 0.1 percentage point, so I kept the defaults before scoring the test year.

| Model | Validation median WAPE | Test median WAPE | Communes beating baseline (test) |
|---|---|---|---|
| Seasonal naive (same month last year) | 9.65% | 9.98% | n/a |
| Linear regression | 9.31% | 9.90% | 109 of 179 |
| XGBoost | 9.22% | 9.54% | 117 of 179 |

![Median forecast error by model](model_comparison.png)

## What I Found

**1. The models beat the baseline, but only by a little.** On the test year, XGBoost cut the median error from 9.98% to 9.54%, about 0.4 percentage points. It did better than the baseline in 117 of 179 communes.

**2. The median hides a split by market size.** On the test year, the models helped small communes and hurt large ones.

![Test year error by commune size](error_by_commune_size.png)

In the largest third of communes, the baseline had the lowest error (6.0%, vs 6.4% for XGBoost and 6.7% for regression). In Zürich, Zermatt, and Bern, the baseline was off by only 2.6% to 3.5%, and both models did worse. In the smallest third, regression cut error from 14.7% to 13.8%.

**3. The large market result is not stable.** In the validation year, the models had lower pooled error than the baseline (6.8% vs 7.4%). In the test year, the baseline came out ahead (6.9% vs 7.2% for XGBoost). With only one test year, I treat the size pattern as a lead to follow up, not a settled finding.

**4. Capacity changes explain some communes, but I could not show they explain the pattern.** In Horgen, the baseline missed after a large change in room count. But across all communes, the link between a commune's capacity change and where XGBoost did worse was weak (correlation of about -0.1), and only 11 of 179 communes had a large change. Capacity is a good explanation for a few communes, not a general rule.

**5. Adding visitors' country of residence did not help.** I added each commune's share of stays from Switzerland, neighboring countries, and overseas, lagged 12 months like every other feature. Across three random seeds, XGBoost's median error was slightly higher with these features in both years (9.78% vs 9.55% on the test year, 9.38% vs 9.24% on validation). A commune's visitor mix a year ago did not add useful information beyond its own demand history. This applies to these simple share features and one XGBoost setting, so it does not rule out other ways of using that data.

## Impact

For a revenue or planning team, the results point to four recommendations:

1. **Keep the seasonal baseline for large, stable markets.** In the biggest communes it was hard to beat, and the extra model added error.
2. **Use a model correction for small and medium markets,** where it reduced error in the test year, and monitor it across more years before relying on it.
3. **Be realistic about the gain.** A 0.4 point improvement in median error is modest, so a model is worth running only if it is cheap to maintain.
4. **Feed planned capacity changes into forecasts where hotels know them in advance,** since a baseline cannot see openings and closures. This is a practical step for individual properties like Horgen, but my data does not show it is a general fix.

**Limits:** one test year, models trained once and not refit, and September 2026 is the newest month and may be revised by the FSO. The visitor mix test used simple share features, so it does not settle whether visitor origin matters in other forecasting setups.

## Technical and Visual Artifacts

### Artifact 1: Demand and capacity plot (Python, matplotlib)

![Overnight stays and rooms available](capacity_vs_demand%20%282%29.png)

In Horgen, a capacity change shortly before the validation window explains most of the baseline's error. In Sierre, capacity shifts account for part of the long term swings, but not for the recent demand drop.

### Artifact 2: Model comparison charts (Python, matplotlib)

The two charts in "The Solution" and "What I Found" above, produced by `swiss_hotel_models_final.ipynb`.

### Artifact 3: Feature engineering code (Python)

These features use only information available 12 months ahead, so the forecast does not peek at the future.

```python
g = d.groupby("commune")
d["stays_lag12"] = g["stays"].shift(12)
d["stays_lag24"] = g["stays"].shift(24)
d["roll12_mean"] = g["stays"].transform(lambda s: s.shift(12).rolling(12).mean())
d["rooms_lag12"] = g["Rooms"].shift(12)
d["month_sin"] = np.sin(2 * np.pi * d["date"].dt.month / 12)
d["month_cos"] = np.cos(2 * np.pi * d["date"].dt.month / 12)
```

---

Data source: Swiss Federal Statistical Office (FSO), open data.
