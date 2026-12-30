"""Load freMTPL2, repair its claim labels, and build cross-validation folds.

Two tables describe the same portfolio. `freq` has one row per policy with a
claim count. `sev` has one row per claim with its amount. They do not agree:
9'116 policies have a claim count but no claim amount. Nearly all of them sit in
one block at the start of the file where every policy has a claim.
"""

from pathlib import Path

import numpy as np
import pandas as pd

URL = "https://data.openml.org/datasets/0004/{id}/dataset_{id}.pq"
CACHE = Path(__file__).resolve().parents[2] / "data" / "raw"

NUMERIC = ["VehPower", "VehAge", "DrivAge", "BonusMalus", "LogDensity"]
CATEGORICAL = ["VehBrand", "VehGas", "Region"]
FEATURES = NUMERIC + CATEGORICAL
N_FOLDS = 5
SEED = 42


def load_tables(folder: Path = CACHE) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Policies (`freq`) and single claims (`sev`) from OpenML, cached on disk."""
    folder.mkdir(parents=True, exist_ok=True)
    tables = []
    for data_id in (41214, 41215):
        file = folder / f"{data_id}.parquet"
        if not file.exists():
            pd.read_parquet(URL.format(id=data_id)).to_parquet(file)
        tables.append(pd.read_parquet(file))
    freq, sev = tables
    return freq.astype({"IDpol": int}), sev.astype({"IDpol": int})


def leading_claim_block(freq: pd.DataFrame) -> int:
    """Length of the run of policies with a claim at the start of the file.

    In a portfolio where 4% of policies have a claim, a run of more than a few
    is not chance. The published file starts with 9'387 in a row.
    """
    no_claim = freq.sort_values("IDpol")["ClaimNb"].to_numpy() == 0
    return int(np.argmax(no_claim)) if no_claim.any() else len(freq)


def build_policies(freq: pd.DataFrame, sev: pd.DataFrame) -> pd.DataFrame:
    """One row per policy with repaired labels.

    ClaimNb        published count, kept for comparison only
    Claims         number of claims that have an amount
    Amount         sum of these amounts
    in_block       policy belongs to the leading block, excluded from modelling
    """
    df = freq.sort_values("IDpol").reset_index(drop=True)
    per_policy = sev.groupby("IDpol")["ClaimAmount"].agg(["size", "sum"])
    df["Claims"] = df["IDpol"].map(per_policy["size"]).fillna(0).astype(int)
    df["Amount"] = df["IDpol"].map(per_policy["sum"]).fillna(0.0)
    df["in_block"] = np.arange(len(df)) < leading_claim_block(df)
    df["Exposure"] = df["Exposure"].clip(upper=1.0)  # a policy year has at most one year
    df["LogDensity"] = np.log(df["Density"].astype(float))
    df[NUMERIC] = df[NUMERIC].astype(float)
    df[CATEGORICAL] = df[CATEGORICAL].astype(str).astype("category")
    return df


def clean(policies: pd.DataFrame) -> pd.DataFrame:
    """Policies outside the block, with fold numbers."""
    df = policies[~policies["in_block"]].reset_index(drop=True)
    df["fold"] = profile_folds(df)
    return df


def profile_folds(df: pd.DataFrame, n_folds: int = N_FOLDS, seed: int = SEED) -> np.ndarray:
    """Random folds that keep policies with identical features together.

    Many rows look like the same policy in different periods. Splitting them
    would let a flexible model recognise a policy.
    """
    profile = df.groupby(FEATURES, observed=True, sort=False).ngroup().to_numpy()
    fold_of_profile = np.random.default_rng(seed).integers(0, n_folds, profile.max() + 1)
    return fold_of_profile[profile]


def claims_table(policies: pd.DataFrame, sev: pd.DataFrame) -> pd.DataFrame:
    """One row per claim of the given policies, with the policy features and fold."""
    columns = ["IDpol", *FEATURES, *[c for c in ("fold",) if c in policies]]
    return sev.merge(policies[columns], on="IDpol", how="inner").reset_index(drop=True)
