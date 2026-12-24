"""FastAPI backend for the model comparison dashboard.

Run from the project folder (D:\\ML_LAB):
    uvicorn webapp.server:app --port 8000
"""

from __future__ import annotations

import io
import math
import threading
import time
import uuid
from collections import OrderedDict
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import plotly
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from sklearn.metrics import (
    auc, average_precision_score, confusion_matrix, precision_recall_curve,
    precision_recall_fscore_support, roc_curve,
)

from ml_core.data import (
    ROLE_LABELS, DataError, detect_task, excel_sheet_names, load_table,
    profile_columns, suggest_drops, suggest_target,
)
from ml_core.models import MODEL_SPECS, SPECS_BY_KEY
from ml_core.training import Config, class_balance_warning, run_experiment

STATIC_DIR = Path(__file__).parent / "static"
PLOTLY_JS = Path(plotly.__file__).parent / "package_data" / "plotly.min.js"
MAX_DATASETS = 5
MAX_JOBS = 5
CURVE_POINTS = 250
REG_POINTS = 3000

app = FastAPI(title="Model Compare Studio")

DATASETS: "OrderedDict[str, dict]" = OrderedDict()
JOBS: "OrderedDict[str, dict]" = OrderedDict()
LOCK = threading.Lock()


# --------------------------------------------------------------------------- #
# JSON helpers
# --------------------------------------------------------------------------- #
def clean(obj):
    """Make numpy / pandas values JSON-safe (NaN and inf become null)."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return clean(obj.tolist())
    if isinstance(obj, (np.integer,)):
        return int(obj)
    if isinstance(obj, (np.floating, float)):
        v = float(obj)
        return v if math.isfinite(v) else None
    if isinstance(obj, (np.bool_,)):
        return bool(obj)
    if isinstance(obj, (pd.Timestamp,)):
        return None if pd.isna(obj) else obj.isoformat()
    if obj is pd.NaT or obj is pd.NA:
        return None
    return obj


def _cell(v):
    if v is None or (isinstance(v, float) and math.isnan(v)) or v is pd.NaT:
        return None
    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(v, pd.Timestamp):
        return v.strftime("%Y-%m-%d %H:%M:%S").replace(" 00:00:00", "")
    if isinstance(v, (np.floating, float)):
        return round(float(v), 6)
    if isinstance(v, np.integer):
        return int(v)
    return str(v)


def _remember(store: OrderedDict, key: str, value: dict, limit: int):
    with LOCK:
        store[key] = value
        while len(store) > limit:
            store.popitem(last=False)


def _dataset(dataset_id: str) -> dict:
    ds = DATASETS.get(dataset_id)
    if ds is None:
        raise HTTPException(404, "This dataset is no longer in memory. Please upload the file again.")
    return ds


def _thin(x: np.ndarray, y: np.ndarray, n: int = CURVE_POINTS):
    if len(x) <= n:
        return x, y
    idx = np.unique(np.linspace(0, len(x) - 1, n).round().astype(int))
    return x[idx], y[idx]


# --------------------------------------------------------------------------- #
# Upload and preview
# --------------------------------------------------------------------------- #
@app.post("/api/upload")
def upload(file: UploadFile = File(...), sheet: str | None = Form(None)):
    data = file.file.read()
    name = file.filename or "data.csv"
    try:
        if name.lower().endswith((".xlsx", ".xls", ".xlsm")) and not sheet:
            sheets = excel_sheet_names(data)
            if not sheets:
                raise DataError("The Excel file has no sheets.")
            if len(sheets) > 1:
                return {"needs_sheet": True, "sheets": sheets}
            sheet = sheets[0]
        df, notes = load_table(name, data, sheet)
    except DataError as exc:
        raise HTTPException(400, str(exc)) from exc
    except Exception as exc:  # noqa: BLE001
        raise HTTPException(400, f"This file could not be read: {exc}") from exc

    profile = profile_columns(df)
    dataset_id = uuid.uuid4().hex[:12]
    _remember(DATASETS, dataset_id, {"df": df, "profile": profile, "name": name}, MAX_DATASETS)

    roles = profile["role"]
    numeric = df.select_dtypes("number")
    numeric = numeric.loc[:, numeric.nunique() > 1]
    corr = None
    if numeric.shape[1] >= 2:
        if numeric.shape[1] > 25:
            numeric = numeric[numeric.var().sort_values(ascending=False).index[:25]]
        sample = numeric if len(numeric) <= 50_000 else numeric.sample(50_000, random_state=42)
        c = sample.corr().round(3)
        corr = {"columns": list(c.columns), "matrix": c.to_numpy()}

    target = suggest_target(df, profile)
    head = df.head(20)
    return clean({
        "dataset_id": dataset_id,
        "name": name,
        "sheet": sheet,
        "n_rows": len(df),
        "n_cols": df.shape[1],
        "notes": notes,
        "kpis": {
            "numeric": int((roles == "numeric").sum()),
            "categorical": int(roles.isin(["category", "high_card"]).sum()),
            "text": int((roles == "text").sum()),
            "date": int((roles == "date").sum()),
            "missing_pct": float(df.isna().mean().mean() * 100),
        },
        "head": {"columns": list(head.columns),
                 "rows": [[_cell(v) for v in row] for row in head.itertuples(index=False)]},
        "profile": [
            {"column": r["Column"], "type": r["Detected type"], "role": r["role"], "dtype": r["Data type"],
             "missing": r["Missing"], "missing_pct": r["Missing %"], "unique": r["Unique values"],
             "unique_pct": r["Unique %"], "example": r["Example"]}
            for _, r in profile.iterrows()
        ],
        "suggested_target": target,
        "correlation": corr,
        "role_labels": ROLE_LABELS,
    })


@app.get("/api/datasets/{dataset_id}/column")
def column_data(dataset_id: str, name: str, by: str | None = None, as_category: bool = False):
    ds = _dataset(dataset_id)
    df, profile = ds["df"], ds["profile"]
    if name not in df.columns:
        raise HTTPException(404, f"Column '{name}' not found.")
    s = df[name]
    role = dict(zip(profile["Column"], profile["role"]))[name]
    if role == "numeric" and not as_category:
        nonnull = s.dropna()
        sample = nonnull if len(nonnull) <= 5000 else nonnull.sample(5000, random_state=42)
        out = {"kind": "numeric", "values": sample.to_numpy()}
        if by and by in df.columns and by != name and df[by].nunique() <= 8:
            d = df[[name, by]].dropna()
            d = d if len(d) <= 5000 else d.sample(5000, random_state=42)
            out["groups"] = {str(g): v[name].to_numpy() for g, v in d.groupby(d[by].astype(str))}
        return clean(out)
    if role == "date":
        nonnull = s.dropna()
        sample = nonnull if len(nonnull) <= 5000 else nonnull.sample(5000, random_state=42)
        return clean({"kind": "date", "values": [t.isoformat() for t in sample]})
    counts = s.astype("object").where(s.notna(), "(missing)").astype(str).value_counts()
    top = counts.head(20)
    labels, values = list(top.index), [int(v) for v in top.values]
    if len(counts) > 20:
        labels.append("(all others)")
        values.append(int(counts.iloc[20:].sum()))
    return {"kind": "category", "labels": labels, "counts": values, "n_unique": int(len(counts))}


@app.get("/api/datasets/{dataset_id}/suggest")
def suggest(dataset_id: str, target: str, task: str | None = None):
    ds = _dataset(dataset_id)
    df, profile = ds["df"], ds["profile"]
    if target not in df.columns:
        raise HTTPException(404, f"Column '{target}' not found.")
    detected, reason = detect_task(df[target])
    task = task or detected
    drops = suggest_drops(df, profile, target, task)
    warning = None
    n_classes = int(df[target].nunique())
    if task == "classification":
        warning = class_balance_warning(df[target].dropna().astype(str).value_counts())
        if n_classes > 50:
            warning = (f"The target has {n_classes:,} different values. If it is a number, "
                       "Regression is probably the right choice.")
    return clean({"detected_task": detected, "reason": reason, "task": task, "drops": drops,
                  "warning": warning, "n_classes": n_classes})


@app.get("/api/models")
def models():
    out = []
    for s in MODEL_SPECS:
        ok, why = s.available()
        out.append({"key": s.key, "clf_name": s.clf_name, "reg_name": s.reg_name,
                    "description": s.description, "max_rows": s.max_rows,
                    "available": ok, "reason": why})
    return out


# --------------------------------------------------------------------------- #
# Training jobs
# --------------------------------------------------------------------------- #
class TrainRequest(BaseModel):
    dataset_id: str
    target: str
    task: str
    date_col: str | None = None
    group_col: str | None = None
    drop_cols: list[str] = []
    speed: str = "full"
    quick_rows: int = 5000
    models: list[str]


@app.post("/api/train")
def train(req: TrainRequest):
    ds = _dataset(req.dataset_id)
    models_ok = [k for k in req.models if k in SPECS_BY_KEY]
    if not models_ok:
        raise HTTPException(400, "Select at least one algorithm.")
    if req.task not in ("classification", "regression"):
        raise HTTPException(400, "Task must be classification or regression.")
    cfg = Config(target=req.target, task=req.task, date_col=req.date_col or None,
                 group_col=req.group_col or None, drop_cols=req.drop_cols,
                 speed=req.speed, quick_rows=max(500, int(req.quick_rows)), models=models_ok)
    job_id = uuid.uuid4().hex[:12]
    job = {"status": "running", "progress": 0.0, "message": "Starting...", "events": [],
           "error": None, "payload": None, "raw": None, "started": time.time(), "finished": None}
    _remember(JOBS, job_id, job, MAX_JOBS)

    def work():
        def progress(frac, text):
            job["progress"] = float(min(max(frac, 0.0), 1.0))
            job["message"] = text

        try:
            res = run_experiment(ds["df"], cfg, progress, on_event=job["events"].append)
            job["raw"] = res
            job["payload"] = build_payload(res)
            job["status"] = "done"
        except DataError as exc:
            job["error"] = str(exc)
            job["status"] = "error"
        except Exception as exc:  # noqa: BLE001
            job["error"] = f"Something unexpected went wrong: {type(exc).__name__}: {exc}"
            job["status"] = "error"
        finally:
            job["finished"] = time.time()

    threading.Thread(target=work, daemon=True).start()
    return {"job_id": job_id, "total_models": len(models_ok)}


def _job(job_id: str) -> dict:
    job = JOBS.get(job_id)
    if job is None:
        raise HTTPException(404, "This training run is no longer in memory. Please train again.")
    return job


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str, since: int = 0):
    job = _job(job_id)
    end = job["finished"] or time.time()
    out = {"status": job["status"], "progress": job["progress"], "message": job["message"],
           "events": job["events"][since:], "n_events": len(job["events"]),
           "elapsed": end - job["started"], "error": job["error"]}
    if job["status"] == "done":
        out["results"] = job["payload"]
    return JSONResponse(clean(out))


@app.get("/api/jobs/{job_id}/results.csv")
def results_csv(job_id: str):
    job = _job(job_id)
    res = job.get("raw")
    if not res or res["table"].empty:
        raise HTTPException(404, "No results to download.")
    table = res["table"].drop(columns=["key"])
    failed = pd.DataFrame([{"Model": f["Model"], "Trained on": "FAILED: " + f["Reason"]} for f in res["failures"]])
    csv = pd.concat([table, failed], ignore_index=True).to_csv(index=False)
    return Response(csv, media_type="text/csv",
                    headers={"Content-Disposition": 'attachment; filename="model_results.csv"'})


@app.get("/api/jobs/{job_id}/model")
def best_model(job_id: str):
    job = _job(job_id)
    res = job.get("raw")
    if not res or not res.get("best_key"):
        raise HTTPException(404, "No trained model to download.")
    table = res["table"]
    row = table[table["key"] == res["best_key"]].iloc[0]
    metric_cols = [c for c in table.columns if c not in ("key", "Rank", "Model", "Trained on", "Rows used", "Train time (s)")]
    bundle = {
        "pipeline": res["best_pipeline"],
        "label_encoder": res["prep"].label_encoder,
        "task": res["config"].task,
        "target": res["config"].target,
        "input_columns": res["prep"].features,
        "model_name": row["Model"],
        "test_metrics": {m: float(row[m]) for m in metric_cols},
    }
    buf = io.BytesIO()
    joblib.dump(bundle, buf, compress=3)
    return Response(buf.getvalue(), media_type="application/octet-stream",
                    headers={"Content-Disposition": f'attachment; filename="best_model_{res["best_key"]}.joblib"'})


# --------------------------------------------------------------------------- #
# Results payload
# --------------------------------------------------------------------------- #
def explain(res: dict) -> str:
    cfg, table, base = res["config"], res["table"], res["baseline"]
    metric = res["metric"]
    row = table[table["key"] == res["best_key"]].iloc[0]
    spec = SPECS_BY_KEY[res["best_key"]]
    name = row["Model"]
    parts = [f"{name} gave the best results. It {spec.description}"]
    if cfg.task == "classification":
        parts.append(
            f"On rows it had never seen, it predicted the right class {row['Accuracy']:.0%} of the time, with a "
            f"macro F1 score of {row['F1 (macro)']:.3f} (1.0 is perfect; macro F1 treats every class equally). "
            f"Always guessing the most common class would give an F1 of {base['F1 (macro)']:.3f}."
        )
        if pd.notna(row["ROC-AUC"]):
            parts.append(f"Its ROC-AUC is {row['ROC-AUC']:.3f}, which measures how well it ranks rows "
                         "(0.5 is guessing, 1.0 is perfect).")
    else:
        parts.append(
            f"On rows it had never seen, its predictions were off by {row['MAE']:.4g} on average (MAE), with an "
            f"RMSE of {row['RMSE']:.4g} (RMSE punishes big mistakes more). It explains {row['R²']:.0%} of the "
            f"variation in '{cfg.target}' (R²). Always predicting the average would give an RMSE of {base['RMSE']:.4g}."
        )
    sampled = str(row["Trained on"]).startswith("sample")
    parts.append(f"It took {row['Train time (s)']:.2f} seconds to train"
                 + (f" on a sample of {int(row['Rows used']):,} rows." if sampled else "."))
    if len(table) > 1:
        second = table[table["key"] != res["best_key"]].iloc[0]
        if abs(second[metric] - row[metric]) / max(abs(row[metric]), 1e-12) < 0.01:
            parts.append(f"{second['Model']} was almost as good ({metric} {second[metric]:.4g}), so either is a fine choice.")
    if (cfg.task == "classification" and row["F1 (macro)"] >= 0.995) or (cfg.task == "regression" and row["R²"] >= 0.995):
        parts.append("Warning: a near-perfect score is suspicious. Check that no remaining column gives away the answer.")
    return " ".join(parts)


def build_payload(res: dict) -> dict:
    cfg, prep = res["config"], res["prep"]
    table: pd.DataFrame = res["table"]
    payload = {
        "task": cfg.task,
        "target": cfg.target,
        "failures": [{"model": f["Model"], "reason": f["Reason"]} for f in res["failures"]],
        "prep": {
            "split_method": prep.split_method, "notes": prep.notes, "warnings": prep.warnings,
            "roles": {k: len(v) for k, v in prep.roles.items()}, "n_features": len(prep.features),
            "n_train": len(prep.X_train), "n_test": len(prep.X_test),
        },
    }
    if table.empty:
        payload["rows"] = []
        return payload

    metric_cols = [c for c in table.columns if c not in ("key", "Rank", "Model", "Trained on", "Rows used", "Train time (s)")]
    payload.update({
        "metric": res["metric"], "lower_better": res["lower_better"], "metric_names": metric_cols,
        "best_key": res["best_key"],
        "best_name": table.loc[table["key"] == res["best_key"], "Model"].iloc[0],
        "explanation": explain(res),
        "baseline": res["baseline"],
        "rows": [
            {"rank": int(r["Rank"]), "key": r["key"], "model": r["Model"],
             "metrics": {m: r[m] for m in metric_cols}, "time": r["Train time (s)"],
             "rows_used": int(r["Rows used"]), "trained_on": r["Trained on"],
             "sampled": str(r["Trained on"]).startswith("sample")}
            for _, r in table.iterrows()
        ],
        "cv": [{"model": m, "scores": v.get("scores", []), "rows": v.get("rows"), "method": v.get("method"),
                "error": v.get("error")} for m, v in res["cv"].items()],
        "cv_note": res.get("cv_note", ""),
        "importance": ({"names": [str(i) for i in res["importance"]["values"].index],
                        "values": res["importance"]["values"].to_numpy(), "kind": res["importance"]["kind"]}
                       if "values" in res["importance"] else {"error": res["importance"].get("error")}),
    })
    lc = res["learning_curve"]
    if lc and "sizes" in lc:
        payload["learning_curve"] = {
            "sizes": lc["sizes"], "rows": lc["rows"],
            "train_mean": np.nanmean(lc["train"], axis=1), "train_std": np.nanstd(lc["train"], axis=1),
            "valid_mean": np.nanmean(lc["valid"], axis=1), "valid_std": np.nanstd(lc["valid"], axis=1),
        }
    else:
        payload["learning_curve"] = {"error": (lc or {}).get("error", "Not enough groups for cross-validation.")}

    y = prep.y_test
    keys = list(table["key"])
    if cfg.task == "classification":
        classes = prep.class_names
        k = len(classes)
        labels = list(range(k))
        support = np.bincount(y, minlength=k)
        curve_classes = [int(c) for c in np.argsort(-support)[:8] if 0 < support[c] < len(y)]
        per_model = {}
        for key in keys:
            pred = res["preds"][key]
            p, r, f, s = precision_recall_fscore_support(y, pred, labels=labels, zero_division=0)
            entry = {
                "confusion": confusion_matrix(y, pred, labels=labels),
                "per_class": [{"class": classes[i], "precision": p[i], "recall": r[i], "f1": f[i], "support": int(s[i])}
                              for i in range(k)],
                "curves": None,
            }
            sc = res["scores"].get(key)
            if sc is not None:
                try:
                    if k == 2:
                        fpr, tpr, _ = roc_curve(y, sc)
                        pr, rc, _ = precision_recall_curve(y, sc)
                        fx, ty = _thin(fpr, tpr)
                        rx, py = _thin(rc[::-1], pr[::-1])
                        entry["curves"] = [{"label": classes[1], "roc": {"x": fx, "y": ty, "auc": auc(fpr, tpr)},
                                            "pr": {"x": rx, "y": py, "ap": average_precision_score(y, sc)}}]
                    else:
                        curves = []
                        for c in curve_classes:
                            yt = (y == c).astype(int)
                            fpr, tpr, _ = roc_curve(yt, sc[:, c])
                            pr, rc, _ = precision_recall_curve(yt, sc[:, c])
                            fx, ty = _thin(fpr, tpr)
                            rx, py = _thin(rc[::-1], pr[::-1])
                            curves.append({"label": classes[c], "roc": {"x": fx, "y": ty, "auc": auc(fpr, tpr)},
                                           "pr": {"x": rx, "y": py, "ap": average_precision_score(yt, sc[:, c])}})
                        entry["curves"] = curves
                except Exception:  # noqa: BLE001
                    entry["curves"] = None
            per_model[key] = entry
        payload.update({"class_names": classes, "support": support, "per_model": per_model,
                        "positive_class": classes[1] if k == 2 else None})
    else:
        n = len(y)
        idx = np.sort(np.random.default_rng(42).choice(n, min(n, REG_POINTS), replace=False))
        payload.update({
            "actual": y[idx],
            "predicted": {key: res["preds"][key][idx] for key in keys},
            "points_note": (f"Graphs use a random sample of {len(idx):,} of the {n:,} test rows."
                            if len(idx) < n else f"All {n:,} test rows are shown."),
        })
    return payload


# --------------------------------------------------------------------------- #
# Static files (frontend)
# --------------------------------------------------------------------------- #
@app.get("/vendor/plotly.min.js")
def plotly_js():
    return FileResponse(PLOTLY_JS, media_type="application/javascript")


app.mount("/", StaticFiles(directory=STATIC_DIR, html=True), name="static")
