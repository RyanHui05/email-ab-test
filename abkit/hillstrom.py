"""Loader for the Hillstrom MineThatData email experiment."""
from __future__ import annotations

import os
import numpy as np
import pandas as pd

ARMS = ["No E-Mail", "Mens E-Mail", "Womens E-Mail"]
SHORT = {"No E-Mail": "control", "Mens E-Mail": "mens", "Womens E-Mail": "womens"}
PRE_COLS = ["recency", "history", "mens", "womens", "newbie", "zip_code", "channel", "history_segment"]


def load(path=None):
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "hillstrom_email.csv")
    df = pd.read_csv(path).rename(columns={"segment": "arm_name"})
    df["arm"] = df["arm_name"].map(SHORT)
    df["zip_code"] = df["zip_code"].replace({"Surburban": "Suburban"})   # typo in the source file
    return df


def covariates(df):
    """Pre-treatment covariates as a numeric matrix (one-hot for categories). All are measured before
    the email was sent, so adjusting for them cannot bias the treatment effect."""
    X = pd.get_dummies(df[PRE_COLS], columns=["zip_code", "channel", "history_segment"], drop_first=True, dtype=float)
    X["log_history"] = np.log1p(df["history"])
    return X
