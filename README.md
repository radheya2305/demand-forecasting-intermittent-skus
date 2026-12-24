# Intermittent & Lumpy SKU Demand Forecasting (`Syntetos-Boylan ADI–CV² & FVA`)

### Executive Summary
Standard moving-average and exponential-smoothing forecasts fail on industrial spare parts and erratic SKUs because frequent zero-demand periods bias level estimates and cause `MAPE` to divide by zero. Across **1,200 multi-echelon SKUs** (24 months; 18-month training + 6-month out-of-sample holdout), routing **Smooth/Erratic SKUs to Holt-Winters ETS** and **Intermittent/Lumpy SKUs to bias-corrected Croston (`Syntetos-Boylan Approximation / SBA`)** improved portfolio **WAPE by `+19.3 pts` over Naive** (`84.1% → 64.8%`) and reduced required `97.5%`-service-level safety-stock working capital by **`9.9%` (`$1,491,073`)** vs. a blanket 3-month moving average.

![Syntetos-Boylan ADI vs CV2 & WAPE Benchmark](charts/adi_cv2_fva_dashboard.png)

---

## Forecast Value Added (FVA) & Safety-Stock Translation (6-Month Holdout)

> **Why `WAPE` instead of `MAPE`?** Over half of industrial/spare-part SKUs experience zero-demand months (`ADI ≥ 1.32`). `MAPE` is mathematically undefined whenever actual demand equals zero and heavily penalizes low-volume months; **Weighted Absolute Percentage Error (`WAPE = Σ|Actual − Forecast| / Σ Actual`)** weights errors proportionally to volume across all quadrants.

| Demand Quadrant (`ADI` / `CV²`) | SKUs | Naive WAPE | SMA-3 WAPE | ETS WAPE | Croston-SBA WAPE | **Segmented Policy WAPE** | **FVA vs. Naive** | SMA-3 Safety Stock ($) | **Segmented Safety Stock ($)** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Smooth** | 438 | 56.4% | 48.6% | 43.2% | 40.7% | **43.2%** | **+13.2 pts** | $3,840,338 | **$3,483,070** (-9.3%) |
| **Erratic** | 152 | 115.9% | 86.0% | 82.6% | 78.7% | **82.6%** | **+33.3 pts** | $2,807,993 | **$2,694,424** (-4.0%) |
| **Intermittent** | 427 | 145.2% | 129.4% | 122.2% | 119.5% | **119.5%** | **+25.7 pts** | $3,886,910 | **$3,397,973** (-12.6%) |
| **Lumpy** | 183 | 151.4% | 138.8% | 132.0% | 125.0% | **125.0%** | **+26.4 pts** | $4,537,490 | **$4,006,191** (-11.7%) |
| **ALL SKUs** | 1200 | 84.1% | 71.0% | 65.6% | 62.5% | **64.8%** | **+19.3 pts** | $15,072,731 | **$13,581,658** (-9.9%) |

---

## Methodology: Syntetos-Boylan (`ADI` vs. `CV²`) Routing Rules

1. **Demand Classification (Training Window $t = 1 dots 18$):**
   * **Average Demand Interval (`ADI`):** $T / N_{	ext{non-zero}}$ (average months between positive orders; cutoff `1.32`).
   * **Squared Coefficient of Variation (`CV²`):** $( igma_{	ext{non-zero}} / mu_{	ext{non-zero}})^2$ of non-zero order sizes (cutoff `0.49`).
2. **Model Assignment:**
   * **Smooth (`ADI < 1.32, CV² < 0.49`) & Erratic (`ADI < 1.32, CV² ≥ 0.49`):** Routed to damped **Exponential Smoothing (`ETS`)**.
   * **Intermittent (`ADI ≥ 1.32, CV² < 0.49`) & Lumpy (`ADI ≥ 1.32, CV² ≥ 0.49`):** Routed to **Syntetos-Boylan Approximation (`Croston-SBA`)**, applying the `(1 − α/2)` debiasing factor on separate demand-size ($hat{z}_t$) and inter-arrival interval ($hat{p}_t$) smoothers:
     $$\hat{y}_{t+h} = \left(1 - \frac{\alpha}{2}\right) \frac{\hat{z}_t}{\hat{p}_t}$$
3. **Safety-Stock Working-Capital Translation (`97.5%` Cycle Service Level, $Z = 1.96$, Replenishment Lead Time $L = 1.5$ months):**
   $$SS_{\text{USD}} = Z(0.975) \times \sqrt{L} \times \text{RMSE}_{\text{holdout}} \times \text{Unit Cost}$$

---

## Reproducibility (3 Commands)

```bash
git clone https://github.com/radheya2305/demand-forecasting-intermittent-skus.git
cd demand-forecasting-intermittent-skus && pip install -r requirements.txt
python src/run_forecast.py
```

### Repository Structure
* `data/sku_monthly_demand.csv` — 28,800 monthly SKU demand records (`1,200 SKUs × 24 months`).
* `outputs/01_sku_adi_cv2_classification.csv` — SKU-level `ADI`, `CV²`, quadrant assignment, and safety-stock requirements.
* `outputs/02_model_benchmark_fva_and_safety_stock.csv` — Quadrant-level `WAPE`, `Bias (%)`, `FVA`, and working-capital comparison.
* `src/run_forecast.py` — End-to-end classification, forecasting, and FVA evaluation script.
