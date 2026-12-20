"""K-Means store segmentation with Elbow method, Silhouette scoring, and dynamic labeling."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from src.config import MODELS_DIR, SEGMENTATION_REPORT_PATH, ensure_directories

CLUSTER_MODEL_PATH = MODELS_DIR / "store_kmeans.joblib"

SEGMENT_FEATURES = [
    "Total_Revenue",
    "Total_Units_Sold",
    "Avg_Revenue",
    "Avg_Store_Rating",
    "Sales_Frequency",
    "Avg_Discount",
    "Promo_Rate_Pct",
]


def build_store_features(df: pd.DataFrame) -> pd.DataFrame:
    """Aggregate cleaned transaction rows to store-level behavioral features."""
    store_df = (
        df.groupby(["Store_ID", "Store_Location", "Region"], as_index=False)
        .agg(
            Total_Revenue=("Revenue", "sum"),
            Total_Units_Sold=("Units_Sold", "sum"),
            Avg_Revenue=("Revenue", "mean"),
            Avg_Store_Rating=("Store_Rating", "mean"),
            Sales_Frequency=("Revenue", "count"),
            Avg_Discount=("Discount_Percentage", "mean"),
            Promo_Rate_Pct=("Promotion_Flag", lambda s: s.mean() * 100.0),
            Avg_Stock=("Stock_On_Hand", "mean"),
            Returning_Pct=("Customer_Type", lambda s: (s == "Returning").mean() * 100.0),
        )
        .sort_values("Total_Revenue", ascending=False)
        .reset_index(drop=True)
    )
    return store_df


def _assign_segment_labels(store_df: pd.DataFrame, cluster_col: str = "Cluster") -> Dict[int, str]:
    """Label clusters dynamically based on actual mean Total_Revenue ranking."""
    means = store_df.groupby(cluster_col)["Total_Revenue"].mean().sort_values(ascending=False)
    k = len(means)
    label_sets = {
        2: ["High-Performing", "Developing / Lower-Tier"],
        3: ["High-Performing", "Average-Performing", "Low-Performing"],
        4: ["Top-Tier Leaders", "Strong Performers", "Moderate Performers", "Watchlist / Low-Tier"],
        5: ["Tier 1: Leaders", "Tier 2: Strong", "Tier 3: Core", "Tier 4: Developing", "Tier 5: Watchlist"],
    }
    names = label_sets.get(k, [f"Tier {i + 1}" for i in range(k)])
    return {int(cid): names[idx] for idx, cid in enumerate(means.index)}


def _recommendations_for_label(label: str, stats: dict) -> List[str]:
    """Generate concrete operational recommendations from segment metrics."""
    low = label.lower()
    if "high" in low or "leader" in low or "tier 1" in low:
        return [
            "Prioritize safety-stock replenishment on top-selling categories to prevent stockouts.",
            "Document store-level merchandising & staffing playbooks to replicate across peer locations.",
            f"Test disciplined discount reduction (current avg {stats['Avg_Discount']:.2f}%) to protect gross margin.",
        ]
    if "average" in low or "strong" in low or "core" in low or "moderate" in low or "tier 2" in low or "tier 3" in low:
        return [
            "Run targeted bundle promotions to lift Average Revenue per record and basket depth.",
            "Benchmark category mix against High-Performing stores to capture untapped cross-sell demand.",
            f"Strengthen customer retention campaigns (returning mix: {stats['Returning_Pct']:.1f}%).",
        ]
    return [
        "Conduct focused store audit on footfall conversion, SKU availability, and local competition.",
        "Reallocate slow-moving inventory and concentrate assortment on high-velocity staples.",
        f"Evaluate promotional ROI carefully (avg rating: {stats['Avg_Store_Rating']:.2f}, promo rate: {stats['Promo_Rate_Pct']:.1f}%).",
    ]


def run_store_segmentation(
    df: pd.DataFrame,
    n_clusters: Optional[int] = None,
    features: Optional[List[str]] = None,
    save_outputs: bool = True,
) -> dict:
    """Standardize store KPIs, evaluate Elbow & Silhouette, fit K-Means, and profile clusters."""
    feat_cols = features or SEGMENT_FEATURES
    store_df = build_store_features(df)
    n_stores = len(store_df)
    if n_stores < 3:
        raise ValueError(f"Need at least 3 stores for K-Means segmentation, got {n_stores}.")

    X_raw = store_df[feat_cols].copy()
    # Safe missing-value handling if any feature has NaNs
    for col in feat_cols:
        if X_raw[col].isna().any():
            X_raw[col] = X_raw[col].fillna(X_raw[col].median())

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X_raw)

    # Evaluate k from 2 up to min(6, n_stores - 1)
    max_k = min(6, n_stores - 1)
    k_values = list(range(2, max_k + 1))
    inertias: List[float] = []
    silhouettes: List[float] = []

    for k in k_values:
        km = KMeans(n_clusters=k, n_init=25, random_state=42)
        labels = km.fit_predict(X_scaled)
        inertias.append(round(float(km.inertia_), 4))
        silhouettes.append(round(float(silhouette_score(X_scaled, labels)), 4))

    best_sil_idx = int(np.argmax(silhouettes))
    recommended_k = int(k_values[best_sil_idx])
    chosen_k = int(n_clusters) if n_clusters is not None else (3 if 3 in k_values and n_clusters is None and max(silhouettes) - silhouettes[k_values.index(3)] < 0.08 else recommended_k)
    chosen_k = max(2, min(chosen_k, max_k))

    final_km = KMeans(n_clusters=chosen_k, n_init=25, random_state=42)
    store_df["Cluster"] = final_km.fit_predict(X_scaled)
    label_map = _assign_segment_labels(store_df, "Cluster")
    store_df["Segment"] = store_df["Cluster"].map(label_map)

    chosen_sil = round(float(silhouette_score(X_scaled, store_df["Cluster"])), 4)

    # Cluster profiles
    profiles = []
    for cid, grp in store_df.groupby("Cluster"):
        seg_label = label_map[int(cid)]
        stats = {
            "Cluster": int(cid),
            "Segment": seg_label,
            "Store_Count": int(len(grp)),
            "Stores": grp["Store_Location"].tolist(),
            "Total_Revenue": round(float(grp["Total_Revenue"].sum()), 2),
            "Avg_Store_Revenue": round(float(grp["Total_Revenue"].mean()), 2),
            "Avg_Units_Sold": round(float(grp["Total_Units_Sold"].mean()), 1),
            "Avg_Revenue_Per_Record": round(float(grp["Avg_Revenue"].mean()), 2),
            "Avg_Store_Rating": round(float(grp["Avg_Store_Rating"].mean()), 3),
            "Avg_Sales_Frequency": round(float(grp["Sales_Frequency"].mean()), 1),
            "Avg_Discount": round(float(grp["Avg_Discount"].mean()), 2),
            "Promo_Rate_Pct": round(float(grp["Promo_Rate_Pct"].mean()), 2),
            "Returning_Pct": round(float(grp["Returning_Pct"].mean()), 2),
        }
        stats["Recommendations"] = _recommendations_for_label(seg_label, stats)
        profiles.append(stats)

    profiles = sorted(profiles, key=lambda x: x["Avg_Store_Revenue"], reverse=True)

    result = {
        "n_stores": int(n_stores),
        "features_used": feat_cols,
        "k_values": k_values,
        "inertias": inertias,
        "silhouettes": silhouettes,
        "best_silhouette_k": recommended_k,
        "chosen_k": chosen_k,
        "chosen_silhouette": chosen_sil,
        "cluster_profiles": profiles,
        "store_table": store_df.to_dict(orient="records"),
        "note": (
            f"With {n_stores} retail stores, K-Means identifies nuanced micro-tier differences "
            f"(silhouette={chosen_sil:.4f} at k={chosen_k}; highest silhouette={max(silhouettes):.4f} at k={recommended_k}). "
            "Because stores show relatively balanced sales footprints, cluster labels reflect actual revenue ranking."
        ),
    }

    if save_outputs:
        ensure_directories()
        joblib.dump(
            {
                "scaler": scaler,
                "kmeans": final_km,
                "features": feat_cols,
                "label_map": label_map,
            },
            CLUSTER_MODEL_PATH,
        )
        SEGMENTATION_REPORT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")

    return result


def load_saved_segmentation() -> Optional[dict]:
    """Load saved store segmentation report JSON if present."""
    if SEGMENTATION_REPORT_PATH.exists():
        return json.loads(SEGMENTATION_REPORT_PATH.read_text(encoding="utf-8"))
    return None
