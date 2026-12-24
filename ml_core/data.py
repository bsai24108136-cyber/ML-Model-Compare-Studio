"""Loading, cleaning and profiling of uploaded tabular files.

Nothing here knows about any particular dataset: every decision is made from
the column values themselves.
"""

from __future__ import annotations

import csv
import io
import re
import warnings

import numpy as np
import pandas as pd
from pandas.api import types as ptypes

MIN_ROWS = 20
LOW_CARD_MAX = 30          # up to this many categories -> one-hot encoding
NA_TOKENS = ["?", "NA", "N/A", "n/a", "na", "null", "NULL", "None", "none", "NaN", "nan", ""]


class DataError(Exception):
    """An error with a message that is safe and useful to show to the user."""


# --------------------------------------------------------------------------- #
# Loading
# --------------------------------------------------------------------------- #
def excel_sheet_names(data: bytes) -> list[str]:
    try:
        with pd.ExcelFile(io.BytesIO(data)) as xls:
            return [str(s) for s in xls.sheet_names]
    except Exception as exc:  # noqa: BLE001
        raise DataError(
            "This Excel file could not be opened. It may be damaged, password "
            f"protected, or not really an Excel file. (Details: {exc})"
        ) from exc


def _read_csv(data: bytes) -> pd.DataFrame:
    last_error: Exception | None = None
    for encoding in ("utf-8-sig", "latin-1"):
        try:
            text_head = data[:50_000].decode(encoding, errors="strict")
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        # Guess the separator from the first lines.
        sep = ","
        try:
            sep = csv.Sniffer().sniff(text_head, delimiters=",;\t|").delimiter
        except csv.Error:
            pass
        try:
            return pd.read_csv(
                io.BytesIO(data), sep=sep, encoding=encoding,
                na_values=NA_TOKENS, keep_default_na=True, low_memory=False,
            )
        except pd.errors.EmptyDataError as exc:
            raise DataError("The file is empty: it has no rows or columns.") from exc
        except Exception as exc:  # noqa: BLE001
            last_error = exc
    raise DataError(
        "This file could not be read as a CSV file. Check that it is a plain "
        f"text table with one row per line. (Details: {last_error})"
    )


def load_table(name: str, data: bytes, sheet: str | None = None) -> tuple[pd.DataFrame, list[str]]:
    """Read an uploaded CSV/Excel file, clean it, and return (df, notes)."""
    if not data:
        raise DataError("The file is empty (0 bytes).")
    ext = name.lower().rsplit(".", 1)[-1] if "." in name else ""
    if ext in ("xlsx", "xlsm", "xls"):
        try:
            df = pd.read_excel(io.BytesIO(data), sheet_name=sheet or 0, na_values=NA_TOKENS)
        except Exception as exc:  # noqa: BLE001
            raise DataError(
                "This Excel file could not be read. It may be damaged or password "
                f"protected. (Details: {exc})"
            ) from exc
    elif ext in ("csv", "txt", "tsv", ""):
        df = _read_csv(data)
    else:
        raise DataError(f"Files of type '.{ext}' are not supported. Upload a CSV or Excel file.")
    return clean_dataframe(df)


# --------------------------------------------------------------------------- #
# Cleaning
# --------------------------------------------------------------------------- #
def _dedupe_columns(cols) -> list[str]:
    seen: dict[str, int] = {}
    out = []
    for i, c in enumerate(cols):
        c = str(c).strip() or f"column_{i + 1}"
        if c in seen:
            seen[c] += 1
            c = f"{c}_{seen[c]}"
        else:
            seen[c] = 0
        out.append(c)
    return out


def _is_text_like(s: pd.Series) -> bool:
    return not (
        ptypes.is_numeric_dtype(s) or ptypes.is_datetime64_any_dtype(s)
        or ptypes.is_bool_dtype(s) or isinstance(s.dtype, pd.CategoricalDtype)
    )


def parse_dates(s: pd.Series) -> pd.Series:
    """Parse a column into naive datetimes; unparseable values become NaT."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if ptypes.is_datetime64_any_dtype(s):
            out = s
        else:
            out = pd.to_datetime(s, errors="coerce", format="mixed")
    if getattr(out.dt, "tz", None) is not None:
        out = out.dt.tz_convert(None)
    return out.astype("datetime64[ns]")


def _looks_numeric(s: pd.Series) -> pd.Series | None:
    nonnull = s.dropna()
    if nonnull.empty:
        return None
    as_str = nonnull.astype(str).str.strip()
    cleaned = as_str.str.replace(r"[,\s$€£%]", "", regex=True)
    parsed = pd.to_numeric(cleaned, errors="coerce")
    if parsed.notna().mean() >= 0.95:
        full = pd.to_numeric(
            s.astype("object").where(s.notna()).astype(str).str.strip()
            .str.replace(r"[,\s$€£%]", "", regex=True),
            errors="coerce",
        )
        return full.astype("float64")
    return None


def _looks_like_date(s: pd.Series) -> bool:
    nonnull = s.dropna().astype(str)
    if nonnull.empty:
        return False
    sample = nonnull.sample(min(300, len(nonnull)), random_state=0)
    # Require a separator or month name, so plain codes are not taken as dates.
    if sample.str.contains(r"[-/:.]|\b[A-Za-z]{3,9}\b", regex=True).mean() < 0.9:
        return False
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        parsed = pd.to_datetime(sample, errors="coerce", format="mixed")
    return parsed.notna().mean() >= 0.9


def clean_dataframe(df: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    notes: list[str] = []
    if df is None or df.shape[1] == 0:
        raise DataError("The file has no columns.")
    df = df.copy()
    df.columns = _dedupe_columns(df.columns)

    # Empty strings and whitespace-only cells count as missing.
    for c in df.columns:
        if _is_text_like(df[c]):
            stripped = df[c].astype("object").where(df[c].isna(), df[c].astype(str).str.strip())
            df[c] = stripped.replace("", np.nan)

    n_rows0, n_cols0 = df.shape
    df = df.dropna(axis=1, how="all").dropna(axis=0, how="all").reset_index(drop=True)
    if df.shape[1] < n_cols0:
        notes.append(f"Removed {n_cols0 - df.shape[1]} completely empty column(s).")
    if df.shape[0] < n_rows0:
        notes.append(f"Removed {n_rows0 - df.shape[0]} completely empty row(s).")

    if df.empty:
        raise DataError("The file has no data: every cell is empty.")
    if df.shape[1] < 2:
        raise DataError(
            "The file has only one column. You need at least one input column "
            "and one column to predict."
        )
    if len(df) < MIN_ROWS:
        raise DataError(
            f"The file has only {len(df)} rows of data. At least {MIN_ROWS} rows "
            "are needed to train and test models."
        )

    for c in df.columns:
        s = df[c]
        if ptypes.is_bool_dtype(s):
            df[c] = s.astype("object")
        elif ptypes.is_numeric_dtype(s):
            if ptypes.is_extension_array_dtype(s.dtype):
                df[c] = s.astype("float64")
        elif ptypes.is_datetime64_any_dtype(s):
            df[c] = parse_dates(s)
        elif _is_text_like(s):
            num = _looks_numeric(s)
            if num is not None:
                df[c] = num
                notes.append(f"Column '{c}' contained numbers stored as text; converted to numbers.")
            elif _looks_like_date(s):
                df[c] = parse_dates(s)
                notes.append(f"Column '{c}' looks like dates; converted to a date column.")
            else:
                df[c] = s.astype("object")
    return df, notes


# --------------------------------------------------------------------------- #
# Profiling
# --------------------------------------------------------------------------- #
def column_role(s: pd.Series) -> str:
    """Return one of: numeric, category, high_card, text, date, empty."""
    nonnull = s.dropna()
    if nonnull.empty:
        return "empty"
    if ptypes.is_datetime64_any_dtype(s):
        return "date"
    if ptypes.is_numeric_dtype(s) and not ptypes.is_bool_dtype(s):
        return "numeric"
    nunique = nonnull.nunique()
    if nunique <= LOW_CARD_MAX:
        return "category"
    as_str = nonnull.astype(str)
    sample = as_str.sample(min(2000, len(as_str)), random_state=0)
    avg_len = sample.str.len().mean()
    avg_words = sample.str.split().str.len().mean()
    if avg_len >= 25 and avg_words >= 3:
        return "text"
    return "high_card"


ROLE_LABELS = {
    "numeric": "Number",
    "category": "Category",
    "high_card": "Category (many values)",
    "text": "Free text",
    "date": "Date/time",
    "empty": "Empty",
}


def profile_columns(df: pd.DataFrame) -> pd.DataFrame:
    rows = []
    n = len(df)
    for c in df.columns:
        s = df[c]
        nonnull = s.dropna()
        example = "" if nonnull.empty else str(nonnull.iloc[0])[:40]
        role = column_role(s)
        rows.append({
            "Column": c,
            "Detected type": ROLE_LABELS[role],
            "role": role,
            "Data type": str(s.dtype),
            "Missing": int(s.isna().sum()),
            "Missing %": round(100 * s.isna().mean(), 1),
            "Unique values": int(nonnull.nunique()),
            "Example": example,
        })
    prof = pd.DataFrame(rows)
    prof["Unique %"] = (100 * prof["Unique values"] / max(n, 1)).round(1)
    return prof


_ID_NAME = re.compile(
    r"(^|[_\s.\-])(id|uuid|guid|key|code)$|^id([_\s.\-]|$)|^(index|unnamed:?\s*\d*|"
    r"row|rownum|row_?number|serial|serial_?no|record|record_?id|sno|s_?no|no)$",
    re.IGNORECASE,
)

_TARGET_NAMES = [
    "target", "label", "labels", "class", "y", "outcome", "output", "result",
    "response", "churn", "churned", "exited", "survived", "default", "fraud",
    "is_fraud", "diagnosis", "species", "quality", "price", "saleprice",
    "sale_price", "salary", "income", "charges", "revenue", "sales", "status",
    "grade", "score", "rating", "approved", "purchased", "attrition",
]


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


def is_id_like(s: pd.Series, name: str) -> str | None:
    """Return a reason if the column looks like a row identifier."""
    nonnull = s.dropna()
    n = len(nonnull)
    if n == 0:
        return None
    ratio = nonnull.nunique() / n
    if _ID_NAME.search(str(name).strip()) and ratio > 0.5:
        return "Name and values look like an ID (a label for each row, not a real feature)."
    if ptypes.is_datetime64_any_dtype(s):
        return None
    if ptypes.is_numeric_dtype(s):
        is_int = np.all(np.mod(nonnull.to_numpy(dtype=float), 1) == 0)
        if is_int and ratio >= 0.98 and (nonnull.is_monotonic_increasing or nonnull.is_monotonic_decreasing):
            return "Whole numbers that are all different and in order, like a row number."
        return None
    if ratio >= 0.98 and column_role(s) == "high_card":
        return "Almost every value is different, like an ID or name."
    return None


def suggest_target(df: pd.DataFrame, profile: pd.DataFrame) -> str:
    roles = dict(zip(profile["Column"], profile["role"]))
    eligible = [
        c for c in df.columns
        if roles[c] in ("numeric", "category", "high_card")
        and df[c].nunique(dropna=True) > 1
        and not is_id_like(df[c], c)
    ]
    if not eligible:
        return df.columns[-1]
    names = {c: _norm(c) for c in eligible}
    for wanted in _TARGET_NAMES:
        for c in eligible:
            if names[c] == wanted:
                return c
    for wanted in _TARGET_NAMES:
        for c in eligible:
            if names[c].startswith(wanted) or names[c].endswith(wanted):
                return c
    return eligible[-1]


def detect_task(s: pd.Series) -> tuple[str, str]:
    """Return (task, reason) for a target column."""
    nonnull = s.dropna()
    if nonnull.empty:
        return "classification", "the column is empty"
    if not ptypes.is_numeric_dtype(nonnull) or ptypes.is_bool_dtype(nonnull):
        return "classification", "the values are words or categories, not numbers"
    nunique = nonnull.nunique()
    is_int = np.all(np.mod(nonnull.to_numpy(dtype=float), 1) == 0)
    if nunique <= 2:
        return "classification", f"the column has only {nunique} different values"
    if is_int and nunique <= 20:
        return "classification", f"the values are whole numbers with only {nunique} different values"
    return "regression", f"the values are numbers with {nunique:,} different values"


def suggest_drops(df: pd.DataFrame, profile: pd.DataFrame, target: str, task: str) -> list[dict]:
    """Columns that should probably not be used as inputs, with reasons.

    Each item: {"column", "reason", "preselect"}.
    """
    out: list[dict] = []
    roles = dict(zip(profile["Column"], profile["role"]))
    y = df[target]
    mask = y.notna()
    sample_idx = df.index[mask]
    if len(sample_idx) > 20_000:
        sample_idx = pd.Index(np.random.default_rng(0).choice(sample_idx, 20_000, replace=False))
    ys = y.loc[sample_idx]
    n = len(ys)
    base_share = ys.value_counts(normalize=True).iloc[0] if n else 1.0

    for c in df.columns:
        if c == target:
            continue
        s = df[c]
        role = roles[c]
        if role == "empty":
            out.append({"column": c, "reason": "The column is empty.", "preselect": True})
            continue
        if s.nunique(dropna=True) <= 1:
            out.append({"column": c, "reason": "Every row has the same value, so it carries no information.", "preselect": True})
            continue
        id_reason = is_id_like(s, c)
        if id_reason:
            out.append({"column": c, "reason": id_reason, "preselect": True})
            continue
        if n < 10:
            continue

        xs = s.loc[sample_idx]
        leak = None
        try:
            if xs.astype(str).eq(ys.astype(str)).mean() >= 0.995:
                leak = "It is a copy of the target column."
            elif task == "regression" and role == "numeric":
                yn = pd.to_numeric(ys, errors="coerce")
                corr = xs.corr(yn)
                if pd.notna(corr) and abs(corr) >= 0.98:
                    leak = f"It moves almost exactly with the target (correlation {corr:.3f}), so it probably contains the answer."
            elif task == "regression" and role in ("category", "high_card"):
                yn = pd.to_numeric(ys, errors="coerce")
                if xs.nunique() <= 0.5 * n and yn.var() > 0:
                    group_mean = yn.groupby(xs.astype(str)).transform("mean")
                    r2 = 1 - ((yn - group_mean) ** 2).sum() / ((yn - yn.mean()) ** 2).sum()
                    if r2 >= 0.98:
                        leak = "Knowing this column gives the target almost exactly, so it probably contains the answer."
            elif task == "classification" and base_share <= 0.9:
                if role in ("category", "high_card") and xs.nunique() <= 0.5 * n:
                    key = xs.astype(str)
                    purity = ys.astype(str).groupby(key).agg(lambda v: v.value_counts().iloc[0]).sum() / n
                    if purity >= 0.99:
                        leak = "Each value of this column points to one class almost every time, so it probably contains the answer."
                elif role == "numeric":
                    from sklearn.tree import DecisionTreeClassifier

                    xv = xs.fillna(xs.median()).to_numpy().reshape(-1, 1)
                    tree = DecisionTreeClassifier(max_depth=3, random_state=0).fit(xv, ys.astype(str))
                    if tree.score(xv, ys.astype(str)) >= 0.995:
                        leak = "This single column separates the classes almost perfectly, so it probably contains the answer."
        except Exception:  # noqa: BLE001 - suggestions are best-effort only
            leak = None
        if leak:
            out.append({"column": c, "reason": "Possible answer leak: " + leak, "preselect": True})
            continue

        tn = _norm(target)
        if len(tn) >= 3 and tn in _norm(c):
            out.append({
                "column": c,
                "reason": "Its name looks related to the target. Keep it only if it is known before the outcome.",
                "preselect": False,
            })
    return out


def eda_sample(df: pd.DataFrame, max_rows: int = 50_000) -> pd.DataFrame:
    if len(df) <= max_rows:
        return df
    return df.sample(max_rows, random_state=42)
