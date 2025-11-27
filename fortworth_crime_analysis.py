"""
Fort Worth crime analytics toolkit.

This script builds a transparent, reproducible pipeline that:
- Cleans and engineers features from the provided CFW_Police_Crime_Data_Points.csv
- Computes CompStat-style metrics (Poisson z-score / Crime Decoder variant)
- Produces accountability tables (share of total by beat/division/council district)
- Generates trend visualizations
- Runs link analysis with NetworkX
- Trains baseline ML models (classification + unsupervised clustering/anomaly spotting)

Run:
    python fortworth_crime_analysis.py --input CFW_Police_Crime_Data_Points.csv

Optional speed controls:
    --sample 200000   # limit rows for quicker ML experiments
    --skip-ml         # run only descriptive and network analysis
"""

from __future__ import annotations

import argparse
import json
import itertools
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple

import matplotlib
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

matplotlib.use("Agg")
sns.set_style("whitegrid")


# -----------------------
# Data loading & cleaning
# -----------------------


DATE_COLS = ["Reported_Date", "From_Date", "LastUpdated"]


@dataclass
class PreparedData:
    df: pd.DataFrame
    categorical_cols: List[str]
    numeric_cols: List[str]


def load_data(path: Path, sample: int | None = None) -> pd.DataFrame:
    """Load the CSV, optionally subsample rows for speed."""
    df = pd.read_csv(
        path,
        parse_dates=DATE_COLS,
        low_memory=False,
        nrows=sample,
    )
    return df


def preprocess(df: pd.DataFrame) -> PreparedData:
    """Basic cleaning and feature engineering."""
    # Normalize timestamps to naive UTC to avoid tz headaches downstream.
    for col in DATE_COLS:
        if col in df.columns:
            df[col] = pd.to_datetime(df[col], errors="coerce", utc=True).dt.tz_convert(
                "UTC"
            )
            df[col] = df[col].dt.tz_localize(None)

    df = df.rename(columns={"CouncilDistrict": "Council_District"})

    # Derive calendar features.
    df["year"] = df["Reported_Date"].dt.year
    df["month"] = df["Reported_Date"].dt.to_period("M")
    df["week"] = df["Reported_Date"].dt.to_period("W")
    df["dow"] = df["Reported_Date"].dt.dayofweek  # Monday=0
    df["hour"] = df["Reported_Date"].dt.hour
    df["is_weekend"] = df["dow"] >= 5

    # Basic QC flags.
    df["has_geo"] = df["Latitude"].notna() & df["Longitude"].notna()
    df["location_tuple"] = list(zip(df["Latitude"], df["Longitude"]))

    # Columns for ML.
    cat_cols = [
        c
        for c in ["Beat", "Division", "Council_District", "Offense"]
        if c in df.columns
    ]
    num_cols = [c for c in ["Latitude", "Longitude", "hour", "dow", "year"] if c in df.columns]

    return PreparedData(df=df, categorical_cols=cat_cols, numeric_cols=num_cols)


# -----------------------
# Accountability metrics
# -----------------------


def share_of_total(df: pd.DataFrame, group: str) -> pd.DataFrame:
    """Percent share of total incidents by a grouping column."""
    table = (
        df.groupby(group)
        .size()
        .rename("count")
        .reset_index()
        .sort_values("count", ascending=False)
    )
    total = table["count"].sum()
    table["pct_total"] = (table["count"] / total * 100).round(2)
    return table


def compstat_zscore(new: pd.Series, old: pd.Series) -> pd.Series:
    """
    Wheeler/Crime Decoder style Poisson z-score:
    2 * (sqrt(new) - sqrt(old))
    """
    return 2 * (np.sqrt(new) - np.sqrt(old))


def compstat_table(
    df: pd.DataFrame,
    group_col: str,
    recent_days: int = 28,
    prior_days: int = 28,
    date_col: str = "Reported_Date",
) -> pd.DataFrame:
    """Compare recent vs prior period counts with percent change and Poisson z-score."""
    end_date = df[date_col].max()
    recent_start = end_date - pd.Timedelta(days=recent_days)
    prior_start = recent_start - pd.Timedelta(days=prior_days)

    recent = (
        df[(df[date_col] > recent_start) & (df[date_col] <= end_date)]
        .groupby(group_col)
        .size()
        .rename("recent")
    )
    prior = (
        df[(df[date_col] > prior_start) & (df[date_col] <= recent_start)]
        .groupby(group_col)
        .size()
        .rename("prior")
    )
    table = pd.concat([recent, prior], axis=1).fillna(0)
    table["abs_change"] = table["recent"] - table["prior"]
    table["pct_change"] = np.where(
        table["prior"] > 0, table["abs_change"] / table["prior"] * 100, np.nan
    )
    table["poisson_z"] = compstat_zscore(table["recent"], table["prior"])
    table = table.reset_index().sort_values("poisson_z", ascending=False)
    return table


# -----------------------
# Visualization helpers
# -----------------------


def monthly_trend_plot(df: pd.DataFrame, output_dir: Path) -> None:
    """Monthly trend overall and by division."""
    monthly = df.groupby("month").size().rename("count").reset_index()
    monthly["month"] = monthly["month"].dt.to_timestamp()
    fig, ax = plt.subplots(figsize=(12, 5))
    sns.lineplot(data=monthly, x="month", y="count", ax=ax)
    ax.set_title("Monthly crime counts")
    ax.set_xlabel("Month")
    ax.set_ylabel("Incidents")
    fig.autofmt_xdate()
    fig.tight_layout()
    fig.savefig(output_dir / "monthly_trend.png", dpi=200)
    plt.close(fig)

    if "Division" in df.columns:
        monthly_div = (
            df.groupby(["month", "Division"])
            .size()
            .rename("count")
            .reset_index()
        )
        monthly_div["month"] = monthly_div["month"].dt.to_timestamp()
        fig, ax = plt.subplots(figsize=(12, 5))
        sns.lineplot(data=monthly_div, x="month", y="count", hue="Division", ax=ax)
        ax.set_title("Monthly counts by Division")
        ax.set_xlabel("Month")
        ax.set_ylabel("Incidents")
        fig.autofmt_xdate()
        fig.tight_layout()
        fig.savefig(output_dir / "monthly_trend_by_division.png", dpi=200)
        plt.close(fig)


def heatmap_offense_by_division(df: pd.DataFrame, output_dir: Path) -> None:
    """Heatmap of top offenses by division."""
    top_offenses = df["Offense"].value_counts().head(15).index
    subset = df[df["Offense"].isin(top_offenses)]
    pivot = (
        subset.pivot_table(
            index="Offense",
            columns="Division",
            values="Case_No",
            aggfunc="count",
            fill_value=0,
        )
        if "Case_No" in subset.columns
        else subset.groupby(["Offense", "Division"]).size().unstack(fill_value=0)
    )
    pivot = pivot.div(pivot.sum(axis=0), axis=1) * 100  # share within division
    fig, ax = plt.subplots(figsize=(10, 7))
    sns.heatmap(pivot, annot=False, cmap="magma", ax=ax)
    ax.set_title("Top offense share (%) by Division")
    fig.tight_layout()
    fig.savefig(output_dir / "offense_by_division_heatmap.png", dpi=200)
    plt.close(fig)


# -----------------------
# Link analysis (NetworkX)
# -----------------------


def offense_beat_bipartite(df: pd.DataFrame, min_count: int = 25) -> nx.Graph:
    """Create bipartite graph of offenses and beats with weights as counts."""
    counts = (
        df.groupby(["Offense", "Beat"])
        .size()
        .reset_index(name="weight")
        .query("weight >= @min_count")
    )
    B = nx.Graph()
    for _, row in counts.iterrows():
        offense_node = f"Offense::{row.Offense}"
        beat_node = f"Beat::{row.Beat}"
        B.add_edge(offense_node, beat_node, weight=int(row.weight))
    return B


def offense_cooccurrence_graph(
    df: pd.DataFrame, min_weight: int = 20
) -> nx.Graph:
    """
    Connect offense types that co-occur within the same beat-week window.
    Provides a relational view even without person-level linkages.
    """
    combos = {}
    grouped = df.groupby(["Beat", "week"])
    for (_, _), group in grouped:
        offenses = group["Offense"].dropna().unique()
        for a, b in itertools.combinations(sorted(offenses), 2):
            combos[(a, b)] = combos.get((a, b), 0) + 1
    G = nx.Graph()
    for (a, b), w in combos.items():
        if w >= min_weight:
            G.add_edge(a, b, weight=w)
    return G


def summarize_graph(G: nx.Graph, top_n: int = 15) -> pd.DataFrame:
    """Return degree and betweenness centrality summary."""
    deg = dict(G.degree(weight="weight"))
    bet = nx.betweenness_centrality(G, weight="weight", normalized=True)
    df = (
        pd.DataFrame({"node": list(deg.keys()), "degree": deg.values(), "betweenness": bet.values()})
        .sort_values(["degree", "betweenness"], ascending=False)
        .head(top_n)
    )
    return df


def export_graph_json(G: nx.Graph, path: Path) -> None:
    """Persist graph as node-link JSON for portability."""
    data = nx.readwrite.json_graph.node_link_data(G, edges="links")
    path.write_text(json.dumps(data))


# -----------------------
# Machine learning
# -----------------------


def prepare_ml_split(df: pd.DataFrame, label_col: str = "Offense") -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
    """Time-aware split: latest 20% as holdout."""
    df = df.dropna(subset=["Reported_Date"])
    df = df.sort_values("Reported_Date")
    features = df.drop(columns=[label_col])
    labels = df[label_col]
    train_df, test_df, y_train, y_test = train_test_split(
        features, labels, test_size=0.2, shuffle=False
    )
    return train_df, test_df, y_train, y_test


def offense_classifier(
    df: pd.DataFrame, categorical_cols: List[str], numeric_cols: List[str], top_offense_n: int = 15
) -> str:
    """
    Baseline offense classifier using location/time features.
    Trains on the top-N offense categories for stability and speed.
    Returns a text classification report.
    """
    top_offenses = df["Offense"].value_counts().head(top_offense_n).index
    df = df[df["Offense"].isin(top_offenses)].copy()

    train_df, test_df, y_train, y_test = prepare_ml_split(df)

    feature_cats = [c for c in categorical_cols if c != "Offense"]
    cat_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]
    )
    num_pipe = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    preprocessor = ColumnTransformer(
        transformers=[
            ("cat", cat_pipe, feature_cats),
            ("num", num_pipe, numeric_cols),
        ]
    )
    model = RandomForestClassifier(
        n_estimators=120, n_jobs=-1, max_depth=None, random_state=42
    )
    pipe = Pipeline(
        steps=[
            ("preprocess", preprocessor),
            ("clf", model),
        ]
    )
    pipe.fit(train_df, y_train)
    preds = pipe.predict(test_df)
    report = classification_report(y_test, preds, zero_division=0)
    return report


def hotspot_clustering(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """KMeans clusters on spatial-temporal numeric features."""
    numeric = df[["Latitude", "Longitude", "hour", "dow"]].dropna()
    scaler = StandardScaler()
    X = scaler.fit_transform(numeric)
    kmeans = KMeans(n_clusters=25, random_state=42, n_init="auto")
    numeric = numeric.assign(cluster=kmeans.fit_predict(X))
    centroids = pd.DataFrame(
        scaler.inverse_transform(kmeans.cluster_centers_),
        columns=["Latitude", "Longitude", "hour", "dow"],
    )
    centroids.to_csv(output_dir / "kmeans_centroids.csv", index=False)
    return numeric


def anomaly_detection(df: pd.DataFrame, output_dir: Path) -> pd.DataFrame:
    """Isolation Forest to surface unusual spatiotemporal points."""
    numeric = df[["Latitude", "Longitude", "hour", "dow"]].dropna()
    scaler = StandardScaler()
    X = scaler.fit_transform(numeric)
    iso = IsolationForest(
        n_estimators=300, contamination=0.01, random_state=42, n_jobs=-1
    )
    scores = iso.fit_predict(X)
    numeric = numeric.assign(anomaly=scores == -1)
    anomalies = numeric[numeric["anomaly"]]
    anomalies.to_csv(output_dir / "anomalies.csv", index=False)
    return anomalies


# -----------------------
# Driver
# -----------------------


def ensure_dirs(base: Path) -> dict[str, Path]:
    dirs = {
        "base": base,
        "fig": base / "figures",
        "tables": base / "tables",
        "graphs": base / "graphs",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def main():
    parser = argparse.ArgumentParser(description="Fort Worth crime analytics pipeline")
    parser.add_argument("--input", type=Path, required=True, help="Path to CFW_Police_Crime_Data_Points.csv")
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Directory for reports/figures")
    parser.add_argument("--sample", type=int, default=None, help="Row limit for faster runs (e.g., 200000)")
    parser.add_argument("--skip-ml", action="store_true", help="Skip ML experiments to save time")
    args = parser.parse_args()

    dirs = ensure_dirs(args.output_dir)

    print("Loading data...")
    df_raw = load_data(args.input, sample=args.sample)
    print(f"Loaded {len(df_raw):,} rows")

    prepared = preprocess(df_raw)
    df = prepared.df

    # Accountability tables
    for group in ["Division", "Beat", "Council_District"]:
        if group in df.columns:
            table = share_of_total(df, group)
            table.to_csv(dirs["tables"] / f"share_by_{group.lower()}.csv", index=False)

    # CompStat (28-day vs prior 28-day)
    for group in ["Division", "Beat"]:
        if group in df.columns:
            comp = compstat_table(df, group_col=group)
            comp.to_csv(dirs["tables"] / f"compstat_{group.lower()}.csv", index=False)

    # Visualizations
    monthly_trend_plot(df, dirs["fig"])
    if "Division" in df.columns and "Offense" in df.columns:
        heatmap_offense_by_division(df, dirs["fig"])

    # Link analysis
    if "Offense" in df.columns and "Beat" in df.columns:
        B = offense_beat_bipartite(df)
        export_graph_json(B, dirs["graphs"] / "offense_beat.json")
        summary_b = summarize_graph(B)
        summary_b.to_csv(dirs["tables"] / "offense_beat_centrality.csv", index=False)

        G = offense_cooccurrence_graph(df)
        export_graph_json(G, dirs["graphs"] / "offense_cooccurrence.json")
        summary_g = summarize_graph(G)
        summary_g.to_csv(dirs["tables"] / "offense_cooccurrence_centrality.csv", index=False)

    # ML experiments
    if not args.skip_ml:
        df_ml = df.dropna(subset=["Offense"]).copy()
        # Use a manageable sample for training if requested.
        if args.sample:
            df_ml = df_ml.sample(n=min(args.sample, len(df_ml)), random_state=42)

        report = offense_classifier(df_ml, prepared.categorical_cols, prepared.numeric_cols)
        (dirs["tables"] / "ml_offense_classifier.txt").write_text(report)

        clustered = hotspot_clustering(df, dirs["tables"])
        clustered.head(5000).to_csv(dirs["tables"] / "hotspot_sample.csv", index=False)

        anomalies = anomaly_detection(df, dirs["tables"])
        print(f"Detected {len(anomalies):,} anomalous events (IsolationForest)")

    print(f"Outputs written to {args.output_dir.resolve()}")


if __name__ == "__main__":
    main()
