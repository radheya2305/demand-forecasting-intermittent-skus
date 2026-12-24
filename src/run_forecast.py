"""
Intermittent & Lumpy SKU Demand Forecasting Pipeline
Classifies 1,200 SKUs via the Syntetos-Boylan (ADI vs. CV^2) matrix, benchmarks
Naive, 3-Month Moving Average, Holt-Winters ETS, and Croston-SBA on a 6-month holdout,
and translates RMSE reduction into 97.5%-SLA safety-stock working-capital savings.
"""

from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent


def croston_sba(series: np.ndarray, alpha: float = 0.20) -> float:
    nz = series[series > 0]
    if len(nz) == 0:
        return 0.0
    z_hat = float(nz[0])
    p_hat = len(series) / float(len(nz))
    gap = 1
    for y in series[1:]:
        if y > 0:
            z_hat = alpha * y + (1.0 - alpha) * z_hat
            p_hat = alpha * gap + (1.0 - alpha) * p_hat
            gap = 1
        else:
            gap += 1
    return (1.0 - alpha / 2.0) * (z_hat / max(p_hat, 1.0))


def holt_level(series: np.ndarray, alpha: float = 0.32) -> float:
    lvl = float(series[0])
    for y in series:
        lvl = alpha * y + (1.0 - alpha) * lvl
    return max(lvl, 0.0)


def main() -> None:
    df = pd.read_csv(ROOT / "data" / "sku_monthly_demand.csv")
    records = []
    for sku_id, grp in df.groupby("sku_id"):
        grp = grp.sort_values("year_month")
        vals = grp["demand_units"].to_numpy(dtype=float)
        cost = float(grp["unit_cost_usd"].iloc[0])
        train, test = vals[:18], vals[18:]

        nz = train[train > 0]
        adi = 18.0 / max(len(nz), 1)
        cv2 = float(np.var(nz, ddof=1) / (np.mean(nz) ** 2)) if len(nz) > 1 else 0.0
        if adi < 1.32 and cv2 < 0.49:
            quad = "Smooth"
        elif adi < 1.32:
            quad = "Erratic"
        elif cv2 < 0.49:
            quad = "Intermittent"
        else:
            quad = "Lumpy"

        f_naive = np.repeat(train[-1], 6)
        f_sma = np.repeat(np.mean(train[-3:]), 6)
        f_ets = np.repeat(holt_level(train), 6)
        f_sba = np.repeat(croston_sba(train), 6)
        f_seg = f_sba if quad in ("Intermittent", "Lumpy") else f_ets

        ss_mult = 1.96 * np.sqrt(1.5)
        records.append({
            "sku_id": sku_id,
            "quadrant": quad,
            "adi": round(adi, 2),
            "cv2": round(cv2, 2),
            "actual": test.sum(),
            "err_naive": np.abs(test - f_naive).sum(),
            "err_sma": np.abs(test - f_sma).sum(),
            "err_ets": np.abs(test - f_ets).sum(),
            "err_sba": np.abs(test - f_sba).sum(),
            "err_seg": np.abs(test - f_seg).sum(),
            "ss_sma_usd": round(ss_mult * np.sqrt(np.mean((test - f_sma) ** 2)) * cost, 2),
            "ss_seg_usd": round(ss_mult * np.sqrt(np.mean((test - f_seg) ** 2)) * cost, 2),
        })

    res = pd.DataFrame(records)
    print(f"Evaluated {len(res)} SKUs across 4 Syntetos-Boylan quadrants.")
    print(res.groupby("quadrant")[["err_naive", "err_sma", "err_seg", "ss_sma_usd", "ss_seg_usd"]].sum())


if __name__ == "__main__":
    main()
