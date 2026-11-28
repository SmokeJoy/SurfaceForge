"""Automatic optical parameter fitting (Beer-Lambert TD & Kubelka-Munk K, S) from Coupon V1 CSV."""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
import numpy as np
from scipy.optimize import least_squares

from engine.optics.beer_lambert import (
    Filament,
    linear_rgb_to_lab,
    predict_stack_linear_rgb,
    srgb_to_linear,
)
from engine.optics.kubelka_munk import KMFilament, layer_rt, over_background


def parse_hex_srgb(hex_str: str) -> np.ndarray:
    s = hex_str.strip().lstrip("#")
    if len(s) != 6:
        raise ValueError(f"Invalid hex color: {hex_str!r}")
    return np.array([int(s[0:2], 16), int(s[2:4], 16), int(s[4:6], 16)], dtype=np.float64) / 255.0


def load_coupon_measurements(csv_path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read (thickness_mm, measured_Lab) pairs from measurement_template.csv."""
    ts: list[float] = []
    labs: list[list[float]] = []
    with Path(csv_path).open(encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            t_str = (row.get("modeled_white_mm") or "").strip()
            if not t_str:
                continue
            t_val = float(t_str)
            l_s = (row.get("measured_L_star") or "").strip()
            a_s = (row.get("measured_a_star") or "").strip()
            b_s = (row.get("measured_b_star") or "").strip()
            hx = (row.get("measured_hex") or "").strip()
            if l_s and a_s and b_s:
                labs.append([float(l_s), float(a_s), float(b_s)])
                ts.append(t_val)
            elif hx:
                lin = srgb_to_linear(parse_hex_srgb(hx))
                lab = linear_rgb_to_lab(lin)
                labs.append(lab.tolist())
                ts.append(t_val)
    if len(ts) < 3:
        raise ValueError("Need at least 3 measured patches in CSV to fit optical parameters.")
    return np.asarray(ts, dtype=np.float64), np.asarray(labs, dtype=np.float64)


def fit_beer_lambert_td(
    thickness_mm: np.ndarray,
    measured_lab: np.ndarray,
    base_rgb: tuple[int, int, int] = (24, 24, 26),
    top_rgb: tuple[int, int, int] = (242, 240, 234),
) -> dict[str, object]:
    """Fit effective Beer-Lambert TD (mm) and substrate/top reflectance scaling against Lab measurements."""
    base_f = Filament("Base", base_rgb, td_mm=0.35)

    def residuals(params: np.ndarray) -> np.ndarray:
        td, r_scale = params
        top_adj = tuple(int(np.clip(round(c * r_scale), 1, 255)) for c in top_rgb)
        top_f = Filament("Top", top_adj, td_mm=float(td))
        pred_lin = predict_stack_linear_rgb([(top_f, thickness_mm)], base_f)
        pred_lab = linear_rgb_to_lab(pred_lin)
        return (pred_lab - measured_lab).ravel()

    res = least_squares(residuals, x0=[2.20, 1.0], bounds=([0.2, 0.7], [15.0, 1.08]))
    td_fit, r_scale_fit = float(res.x[0]), float(res.x[1])
    rmse_de76 = float(np.sqrt(np.mean(res.fun.reshape(-1, 3) ** 2) * 3.0))
    return {
        "model": "beer_lambert",
        "fitted_td_mm": round(td_fit, 4),
        "fitted_top_rgb_scale": round(r_scale_fit, 4),
        "rmse_delta_e_76": round(rmse_de76, 4),
        "n_samples": int(len(thickness_mm)),
    }


def fit_kubelka_munk_ks(
    thickness_mm: np.ndarray,
    measured_lab: np.ndarray,
    base_rgb: tuple[int, int, int] = (24, 24, 26),
    top_rgb: tuple[int, int, int] = (242, 240, 234),
) -> dict[str, object]:
    """Fit scalar Kubelka-Munk (K, S) (for neutral grayscale) against Lab measurements."""
    base_lin = srgb_to_linear(np.asarray(base_rgb, dtype=np.float64) / 255.0)
    top_f = Filament("Top", top_rgb, td_mm=2.2)
    km_init = KMFilament.from_filament(top_f)
    k0 = float(np.mean(km_init.K))
    s0 = float(np.mean(km_init.S))

    def residuals(params: np.ndarray) -> np.ndarray:
        k_val, s_val = params
        r0, t_pass = layer_rt(np.full(3, k_val), np.full(3, s_val), thickness_mm[:, None])
        rg = np.broadcast_to(base_lin, (len(thickness_mm), 3))
        pred_lin = np.where(thickness_mm[:, None] > 0.0, over_background(rg, r0, t_pass), rg)
        pred_lab = linear_rgb_to_lab(pred_lin)
        return (pred_lab - measured_lab).ravel()

    res = least_squares(residuals, x0=[max(k0, 1e-4), max(s0, 0.1)], bounds=([1e-5, 0.05], [20.0, 25.0]))
    k_fit, s_fit = float(res.x[0]), float(res.x[1])
    rmse_de76 = float(np.sqrt(np.mean(res.fun.reshape(-1, 3) ** 2) * 3.0))
    return {
        "model": "kubelka_munk",
        "fitted_K_per_mm": round(k_fit, 5),
        "fitted_S_per_mm": round(s_fit, 5),
        "rmse_delta_e_76": round(rmse_de76, 4),
        "n_samples": int(len(thickness_mm)),
    }


def evaluate_holdout_validation(
    thickness_mm: np.ndarray,
    measured_lab: np.ndarray,
    base_rgb: tuple[int, int, int] = (24, 24, 26),
    top_rgb: tuple[int, int, int] = (242, 240, 234),
) -> dict[str, object]:
    """Deterministic odd/even hold-out cross-validation of Beer-Lambert and Kubelka-Munk optical fits."""
    if len(thickness_mm) < 6:
        raise ValueError("Need at least 6 measured patches for hold-out validation.")

    order = np.argsort(thickness_mm)
    ts_s = thickness_mm[order]
    lab_s = measured_lab[order]

    train_idx = np.arange(0, len(ts_s), 2)
    test_idx = np.arange(1, len(ts_s), 2)

    bl_train = fit_beer_lambert_td(ts_s[train_idx], lab_s[train_idx], base_rgb=base_rgb, top_rgb=top_rgb)
    km_train = fit_kubelka_munk_ks(ts_s[train_idx], lab_s[train_idx], base_rgb=base_rgb, top_rgb=top_rgb)

    # Evaluate on held-out thicknesses without refitting
    base_f = Filament("Base", base_rgb, td_mm=0.35)
    top_adj = tuple(int(np.clip(round(c * float(bl_train["fitted_top_rgb_scale"])), 1, 255)) for c in top_rgb)
    top_f = Filament("Top", top_adj, td_mm=float(bl_train["fitted_td_mm"]))
    pred_bl_test = linear_rgb_to_lab(predict_stack_linear_rgb([(top_f, ts_s[test_idx])], base_f))
    bl_holdout_de76 = np.linalg.norm(pred_bl_test - lab_s[test_idx], axis=-1)

    base_lin = srgb_to_linear(np.asarray(base_rgb, dtype=np.float64) / 255.0)
    r0, t_pass = layer_rt(
        np.full(3, float(km_train["fitted_K_per_mm"])),
        np.full(3, float(km_train["fitted_S_per_mm"])),
        ts_s[test_idx][:, None],
    )
    rg = np.broadcast_to(base_lin, (len(test_idx), 3))
    pred_km_test = linear_rgb_to_lab(np.where(ts_s[test_idx][:, None] > 0.0, over_background(rg, r0, t_pass), rg))
    km_holdout_de76 = np.linalg.norm(pred_km_test - lab_s[test_idx], axis=-1)

    return {
        "n_train": int(len(train_idx)),
        "n_holdout": int(len(test_idx)),
        "beer_lambert": {
            **bl_train,
            "holdout_rmse_de76": round(float(np.sqrt(np.mean(bl_holdout_de76 ** 2))), 4),
            "holdout_max_de76": round(float(np.max(bl_holdout_de76)), 4),
        },
        "kubelka_munk": {
            **km_train,
            "holdout_rmse_de76": round(float(np.sqrt(np.mean(km_holdout_de76 ** 2))), 4),
            "holdout_max_de76": round(float(np.max(km_holdout_de76)), 4),
        },
    }


def update_optics_database(
    db_path: str | Path,
    filament_id: str,
    fit_result: dict[str, object],
    *,
    source: str = "measured",
    measured_date: str | None = None,
) -> dict[str, object]:
    """Update filament_optics_db.json with newly fitted optical parameters while preserving source provenance."""
    if source not in ("simulated", "measured"):
        raise ValueError(f"source must be 'simulated' or 'measured', got {source!r}")
    p = Path(db_path)
    db = json.loads(p.read_text(encoding="utf-8"))
    updated = False
    for entry in db.get("filaments", []):
        if entry.get("id") == filament_id:
            if "fitted_td_mm" in fit_result:
                entry["beer_lambert_td_mm"] = fit_result["fitted_td_mm"]
            if "holdout_rmse_de76" in fit_result:
                entry["holdout_rmse_de76"] = fit_result["holdout_rmse_de76"]
            entry["calibration_source"] = source
            entry["measured_date"] = measured_date
            updated = True
            break
    if not updated:
        raise KeyError(f"Filament id {filament_id!r} not found in {p}")
    all_measured = all(f.get("calibration_source") == "measured" for f in db.get("filaments", []))
    db["calibration_status"] = "measured" if all_measured else ("partially_measured" if any(f.get("calibration_source") == "measured" for f in db.get("filaments", [])) else "simulated")
    p.write_text(json.dumps(db, indent=2), encoding="utf-8")
    return db


def fit_from_csv(csv_path: str | Path, out_json: str | Path | None = None, holdout: bool = False) -> dict[str, object]:
    """Run both Beer-Lambert and Kubelka-Munk fits on a Coupon V1/V2 measurement CSV."""
    ts, labs = load_coupon_measurements(csv_path)
    if holdout:
        out = {"csv": str(csv_path), **evaluate_holdout_validation(ts, labs)}
    else:
        out = {
            "csv": str(csv_path),
            "beer_lambert": fit_beer_lambert_td(ts, labs),
            "kubelka_munk": fit_kubelka_munk_ks(ts, labs),
        }
    if out_json is not None:
        Path(out_json).write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser(description="Fit Beer-Lambert TD and Kubelka-Munk K/S from Coupon CSV.")
    ap.add_argument("csv_path", help="Path to filled measurement CSV")
    ap.add_argument("--holdout", action="store_true", help="Run odd/even hold-out validation")
    ap.add_argument("-o", "--output", help="Optional JSON output path")
    args = ap.parse_args()
    print(json.dumps(fit_from_csv(args.csv_path, args.output, holdout=args.holdout), indent=2))
