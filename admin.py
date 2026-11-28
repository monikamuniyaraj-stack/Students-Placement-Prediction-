
import importlib
import os
import subprocess
import sys
import warnings

from tkinter import *
import tkinter as tk
from tkinter import ttk, messagebox
from tkinter.filedialog import askopenfilename

import joblib
import numpy as np
import pandas as pd
import pymysql

from matplotlib.figure import Figure
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import (
    StratifiedKFold,
    cross_val_predict,
    cross_val_score
)
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

warnings.filterwarnings("ignore")


# Shared Colour Palette

COLOR_BG = "#EEF2F6"
COLOR_CARD = "#FFFFFF"
COLOR_PANEL = "#F7F9FB"
COLOR_PRIMARY = "#1B4F72"
COLOR_PRIMARY_DARK = "#123A57"
COLOR_ACCENT = "#2E86AB"
COLOR_TEXT = "#2C3E50"
COLOR_MUTED = "#6B7B8C"
COLOR_BORDER = "#DCE3EA"
COLOR_NOT_PLACED = "#C0392B"
COLOR_PLACED = "#1E8449"
COLOR_HEADER_ROW = "#1B4F72"
COLOR_EMPTY_ROW = "#FFF3C4"
COLOR_FILLED_ROW = "#E3F4E6"


# Database and Dataset Configuration

DB_HOST = "localhost"
DB_USER = "root"
DB_PASSWORD = "root"
DB_NAME = "placementprediction"

TABLE = "studentdata"
TARGET = "Placement_Status"

COLUMNS = (
    "Student_ID", "Gender", "Age", "Branch", "10th_Percentage",
    "12th_Percentage", "CGPA", "Backlogs", "Attendance_Percentage",
    "Internship", "Internship_Months", "Technical_Skills", "Coding_Score",
    "Communication_Score", "Aptitude_Score", "Projects_Count",
    "Certifications", "Extracurricular", "Placement_Training",
    "Placement_Status"
)

NUMERIC_COLS = [
    "Age", "10th_Percentage", "12th_Percentage", "CGPA", "Backlogs",
    "Attendance_Percentage", "Internship_Months", "Technical_Skills",
    "Coding_Score", "Communication_Score", "Aptitude_Score",
    "Projects_Count", "Certifications"
]

CATEGORICAL_COLS = [
    "Gender", "Branch", "Internship", "Extracurricular",
    "Placement_Training"
]

FEATURE_COLS = [
    "Gender", "Age", "Branch", "10th_Percentage", "12th_Percentage",
    "CGPA", "Backlogs", "Attendance_Percentage", "Internship",
    "Internship_Months", "Technical_Skills", "Coding_Score",
    "Communication_Score", "Aptitude_Score", "Projects_Count",
    "Certifications", "Extracurricular", "Placement_Training"
]

DECIMAL_COLS = [
    "10th_Percentage", "12th_Percentage", "CGPA"
]

LABELS = {"Not Placed": 0, "Placed": 1}


# Model Path and SQL Configuration

MODEL_PATH = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "placement_model.pkl"
)

COLUMN_TYPES = {
    "Student_ID": "VARCHAR(20)",
    "Gender": "VARCHAR(10)",
    "Age": "DOUBLE",
    "Branch": "VARCHAR(30)",
    "10th_Percentage": "DOUBLE",
    "12th_Percentage": "DOUBLE",
    "CGPA": "DOUBLE",
    "Backlogs": "DOUBLE",
    "Attendance_Percentage": "DOUBLE",
    "Internship": "VARCHAR(10)",
    "Internship_Months": "DOUBLE",
    "Technical_Skills": "DOUBLE",
    "Coding_Score": "DOUBLE",
    "Communication_Score": "DOUBLE",
    "Aptitude_Score": "DOUBLE",
    "Projects_Count": "DOUBLE",
    "Certifications": "DOUBLE",
    "Extracurricular": "VARCHAR(10)",
    "Placement_Training": "VARCHAR(10)",
    "Placement_Status": "VARCHAR(20) NOT NULL",
}

CREATE_TABLE_SQL = (
    f"CREATE TABLE {TABLE} (id INT AUTO_INCREMENT PRIMARY KEY, "
    + ", ".join(
        f"`{c}` {COLUMN_TYPES[c]}" for c in COLUMNS
    ) + ")"
)

COLUMN_LIST_SQL = ", ".join(f"`{c}`" for c in COLUMNS)

INSERT_SQL = (
    f"INSERT INTO {TABLE} ({COLUMN_LIST_SQL}) "
    f"VALUES ({', '.join(['%s'] * len(COLUMNS))})"
)


# Database / Data Helper Functions

def get_connection():
    return pymysql.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        database=DB_NAME,
        charset="utf8"
    )


def ensure_database():
    """Create the database if it does not exist."""
    con = pymysql.connect(
        host=DB_HOST,
        user=DB_USER,
        password=DB_PASSWORD,
        charset="utf8"
    )
    try:
        con.cursor().execute(
            f"CREATE DATABASE IF NOT EXISTS `{DB_NAME}`"
        )
        con.commit()
    finally:
        con.close()


def to_py(v):
    """Convert pandas/numpy values to Python values for MySQL."""
    if v is None:
        return None

    try:
        if pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass

    return v.item() if hasattr(v, "item") else v


def clean_text(series):
    """Convert blank and null-like text into missing values."""

    def _clean(v):
        if v is None:
            return np.nan

        try:
            if pd.isna(v):
                return np.nan
        except (TypeError, ValueError):
            pass

        s = str(v).strip()

        if s == "" or s.lower() in ("nan", "none", "null"):
            return np.nan

        return s

    return series.map(_clean)


def norm_status(v):
    """Convert placement status into standard labels."""
    if v is None or (not isinstance(v, str) and pd.isna(v)):
        return np.nan

    s = str(v).strip().lower().replace("_", " ")

    if s in ("placed", "1", "yes", "p"):
        return "Placed"

    if s in ("not placed", "notplaced", "0", "no", "np"):
        return "Not Placed"

    return np.nan


def fmt_cell(v):
    """Display missing values as empty cells."""
    if v is None:
        return ""

    try:
        if pd.isna(v):
            return ""
    except (TypeError, ValueError):
        pass

    if isinstance(v, (float, np.floating)):
        return (
            str(int(v))
            if float(v).is_integer()
            else f"{v:.2f}".rstrip("0").rstrip(".")
        )

    return str(v)


def write_dataframe(df, recreate=False):
    """Store a dataframe in MySQL."""

    if recreate:
        ensure_database()

    con = get_connection()

    try:
        cur = con.cursor()

        if recreate:
            cur.execute(f"DROP TABLE IF EXISTS {TABLE}")
            cur.execute(CREATE_TABLE_SQL)
        else:
            cur.execute(f"DELETE FROM {TABLE}")

        records = [
            tuple(to_py(v) for v in row)
            for row in df[list(COLUMNS)].itertuples(
                index=False, name=None
            )
        ]

        cur.executemany(INSERT_SQL, records)
        con.commit()

        return len(records)

    except Exception:
        con.rollback()
        raise

    finally:
        con.close()


def fetch_raw_dataframe():
    """Read student records from MySQL."""

    con = get_connection()

    try:
        cur = con.cursor()

        try:
            cur.execute(
                f"SELECT {COLUMN_LIST_SQL} FROM {TABLE} ORDER BY id"
            )
        except pymysql.MySQLError:
            cur.execute(
                f"SELECT {COLUMN_LIST_SQL} FROM {TABLE}"
            )

        rows = cur.fetchall()

    finally:
        con.close()

    df = pd.DataFrame(list(rows), columns=list(COLUMNS))

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    for col in ["Student_ID", TARGET] + CATEGORICAL_COLS:
        df[col] = clean_text(df[col])

    if df.empty:
        raise ValueError(
            "The dataset table is empty.\n"
            "Please use 'Dataset Upload' first."
        )

    return df


def impute_dataframe(df):
    """Fill numeric missing values with mean and categorical with mode."""

    df = df.copy()

    info = {"missing": {}, "fill": {}, "cells": []}

    ids = df["Student_ID"].fillna("-").astype(str).tolist()

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(df[col], errors="coerce")

        mask = df[col].isna()
        n = int(mask.sum())

        info["missing"][col] = n

        if n:
            mean = float(df[col].mean())

            mean = (
                round(mean, 2)
                if col in DECIMAL_COLS
                else float(round(mean))
            )

            info["fill"][col] = mean

            for i in np.where(mask.values)[0]:
                info["cells"].append(
                    (ids[i], col, mean, "Mean")
                )

            df[col] = df[col].fillna(mean)

    for col in CATEGORICAL_COLS:
        mask = df[col].isna()
        n = int(mask.sum())

        info["missing"][col] = n

        if n:
            modes = df[col].mode()
            mode = modes.iloc[0] if len(modes) else "Unknown"

            info["fill"][col] = mode

            for i in np.where(mask.values)[0]:
                info["cells"].append(
                    (ids[i], col, mode, "Most frequent")
                )

            df[col] = df[col].fillna(mode)

    return df, info


# ---------------------------------------------------------
# Feature Transformation and Model Training
# ---------------------------------------------------------

def build_encoders(df):
    return {
        c: {
            v: i for i, v in enumerate(
                sorted(df[c].astype(str).unique())
            )
        }
        for c in CATEGORICAL_COLS
    }


def build_scale_params(df):
    return {
        c: (float(df[c].min()), float(df[c].max()))
        for c in NUMERIC_COLS
    }


def transform_dataframe(df, encoders, scale_params):
    """Convert categories to numbers and scale numeric values."""

    out = df.copy()

    for col in CATEGORICAL_COLS:
        mapping = encoders[col]
        out[col] = (
            out[col].astype(str).str.strip()
            .map(lambda v: mapping.get(v, len(mapping)))
        )

    for col in NUMERIC_COLS:
        lo, hi = scale_params[col]
        out[col] = (
            (out[col] - lo) / (hi - lo)
            if hi > lo else 0.0
        )

    return out


def get_model_data():
    """Load, clean and transform student data."""

    raw = fetch_raw_dataframe()

    filled, _ = impute_dataframe(raw)

    filled = filled.dropna(
        subset=FEATURE_COLS + [TARGET]
    ).reset_index(drop=True)

    if filled.empty:
        raise ValueError(
            "No usable records found. Please check the dataset."
        )

    encoders = build_encoders(filled)
    scale_params = build_scale_params(filled)

    encoded = transform_dataframe(
        filled, encoders, scale_params
    )

    y = filled[TARGET].map(LABELS).astype(int)

    return {
        "filled": filled,
        "encoded": encoded,
        "y": y,
        "encoders": encoders,
        "scale_params": scale_params
    }


def new_forest():
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=6,
        class_weight="balanced",
        random_state=42
    )


def rank_features(X, y):
    """Calculate feature importance."""

    forest = new_forest().fit(X, y)

    return pd.Series(
        forest.feature_importances_,
        index=X.columns
    ).sort_values(ascending=False)


def select_features(importances):
    """Select important student attributes."""

    threshold = float(importances.mean())

    selected = importances[
        importances >= threshold
    ].index.tolist()

    if len(selected) < 3:
        selected = importances.index[:3].tolist()

    return selected, threshold


def train_model():
    """Train and evaluate the Random Forest model."""

    data = get_model_data()

    X_all = data["encoded"][FEATURE_COLS]
    y = data["y"]

    if y.nunique() < 2 or y.value_counts().min() < 5:
        raise ValueError(
            "The dataset needs at least 5 Placed and "
            "5 Not Placed students."
        )

    importances = rank_features(X_all, y)

    selected, _ = select_features(importances)

    X = X_all[selected]

    cv = StratifiedKFold(
        n_splits=5,
        shuffle=True,
        random_state=42
    )

    y_pred = cross_val_predict(
        new_forest(), X, y, cv=cv
    )

    fold_scores = cross_val_score(
        new_forest(), X, y, cv=cv
    )

    accuracy = accuracy_score(y, y_pred) * 100

    cm = confusion_matrix(y, y_pred, labels=[0, 1])

    names = ["Not Placed", "Placed"]

    report_text = classification_report(
        y, y_pred,
        labels=[0, 1],
        target_names=names,
        zero_division=0
    )

    report_dict = classification_report(
        y, y_pred,
        labels=[0, 1],
        target_names=names,
        zero_division=0,
        output_dict=True
    )

    model = new_forest().fit(X, y)

    bundle = {
        "model": model,
        "features": selected,
        "encoders": data["encoders"],
        "scale_params": data["scale_params"],
        "accuracy": accuracy,
        "importances": {
            f: float(v)
            for f, v in zip(
                selected, model.feature_importances_
            )
        },
        "all_importances": {
            f: float(v)
            for f, v in importances.items()
        },
        "evaluation": {
            "cm": cm.tolist(),
            "report_text": report_text,
            "report": report_dict,
            "fold_scores": [
                float(s) * 100 for s in fold_scores
            ],
            "records": int(len(y)),
            "placed": int((y == 1).sum()),
            "not_placed": int((y == 0).sum())
        }
    }

    joblib.dump(bundle, MODEL_PATH)

    return bundle


# ---------------------------------------------------------
# Dataset File Reading
# ---------------------------------------------------------

def ensure_excel_support():
    """Check whether openpyxl is installed."""

    try:
        import openpyxl
        return True

    except ImportError:
        pass

    if not messagebox.askyesno(
        "Missing package: openpyxl",
        "Reading .xlsx files needs the 'openpyxl' package. "
        "Install it now?"
    ):
        return False

    try:
        subprocess.check_call([
            sys.executable, "-m", "pip", "install", "openpyxl"
        ])

        importlib.invalidate_caches()
        import openpyxl

        return True

    except Exception:
        messagebox.showerror(
            "Install failed",
            "Could not install openpyxl automatically.\n\n"
            "Please open a terminal and run:\n\n"
            "pip install openpyxl"
        )
        return False


def read_dataset_file(path):

    ext = os.path.splitext(path)[1].lower()

    if ext == ".csv":
        return pd.read_csv(path)

    if ext in (".xlsx", ".xlsm"):
        return pd.read_excel(path, engine="openpyxl")

    raise ValueError(
        "Unsupported file type. Please choose a .csv or .xlsx file."
    )


def prepare_upload_frame(raw):
    """Validate the columns and prepare the uploaded dataset."""

    raw = raw.copy()

    raw.columns = [str(c).strip() for c in raw.columns]

    lookup = {c.lower(): c for c in raw.columns}

    missing_cols = [
        c for c in COLUMNS if c.lower() not in lookup
    ]

    if missing_cols:
        raise ValueError(
            "These columns are missing in the file:\n"
            + ", ".join(missing_cols)
            + "\n\nExpected columns:\n"
            + ", ".join(COLUMNS)
        )

    df = pd.DataFrame({
        c: raw[lookup[c.lower()]] for c in COLUMNS
    })

    df["Student_ID"] = clean_text(df["Student_ID"])

    for col in CATEGORICAL_COLS:
        df[col] = clean_text(df[col])

    for col in NUMERIC_COLS:
        df[col] = pd.to_numeric(
            df[col], errors="coerce"
        )

    df[TARGET] = clean_text(df[TARGET]).map(norm_status)

    before = len(df)

    df = df.dropna(
        subset=[TARGET]
    ).reset_index(drop=True)

    skipped = before - len(df)

    if df.empty:
        raise ValueError("No valid records found in the file.")

    return df, skipped
