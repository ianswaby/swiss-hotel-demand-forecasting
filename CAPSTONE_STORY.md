# Forecasting Swiss Hotel Demand: When Does a Model Beat "Same as Last Year"?

*Capstone project, MSBA, Franklin University. Work in progress.*
*Code: [swiss_hotel_forecasting.ipynb](swiss_hotel_forecasting.ipynb)*

## The Problem

Hotels and tourism boards commit to staffing, pricing, and capacity before they know how many guests will arrive. A forecast is only useful if it beats the easy alternative: assuming next month looks like the same month last year. My question is whether more advanced models actually improve on that baseline, and in which markets.

## The Data Journey

I used Swiss Federal Statistical Office (FSO) data on hotel supply and demand: monthly figures for 186 communes from January 2013 to September 2026. The file looked complete at first, but it wasn't.

- Several communes had long blank stretches that all ended in January of some year. The pattern looks like municipal mergers, where the new commune only exists from the merger date.
- Moutier appeared as two separate communes because it changed cantons, so I combined it into one series.
- I dropped six communes with under eight years of history and kept 179. I filled 80 short gaps by interpolation and flagged them.
- Demand fell sharply in 2020 and recovered by 2022, so I treated the pandemic period carefully when choosing training data.

## The Solution

I split the data by time: training through September 2024, validation from October 2024 to September 2025, and a final test year that I have not touched yet. I scored every model with WAPE (forecast error as a percentage of actual demand), so large and small communes can be compared fairly.

| Model | Median WAPE | Communes beating baseline |
|---|---|---|
| Seasonal naive (same month last year) | 9.65% | n/a |
| Linear regression on levels | 12.2% | 60 of 179 |
| Linear regression on change from last year | 9.31% | 126 of 179 |

The first regression did worse than the baseline. Predicting the change from last year instead, so the model only adds a correction to the baseline, gave a small but broad improvement.

## What I Found So Far

The median hides a split. The change model helped strongly seasonal communes like Saas-Grund (error down from 39.9% to 32.2%) but did worse in Sierre and Horgen, where hotel capacity changed during the forecast year. A model built on last year's room counts cannot see a capacity change coming. Whether capacity explains this pattern across all communes is the next thing I am testing.

## Impact (Preliminary)

Early results suggest three recommendations for a revenue or planning team:

1. Use the seasonal baseline as the default forecast, since it is simple and hard to beat.
2. Add a model correction only for strongly seasonal markets, where it showed the clearest gains.
3. Feed planned capacity changes, like hotel openings and closures, into the forecast, because that is where the models struggled most.

Next steps are XGBoost, scoring the final test year, and adding visitors' country of residence data.

## Technical and Visual Artifacts

### Artifact 1: Demand and capacity plot (Python, matplotlib)

![Overnight stays and rooms available](capacity_vs_demand%20%282%29.png)

In Horgen, a capacity change shortly before the validation window explains most of the baseline's error. In Sierre, capacity shifts account for part of the long term swings, but not for the recent demand drop.

### Artifact 2: Feature engineering code (Python)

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
