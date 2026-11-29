import argparse
import json
import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_parquet(path: str) -> pd.DataFrame | None:
    if not os.path.exists(path):
        return None
    try:
        return pd.read_parquet(path)
    except Exception:
        return None


def load_json(path: str) -> dict | None:
    if not os.path.exists(path):
        return None
    try:
        with open(path, "r") as f:
            return json.load(f)
    except Exception:
        return None


def fig7_pretrain_ld(results_dir: str, out_dir: str) -> bool:
    path = os.path.join(results_dir, "pretrain_ld.parquet")
    df = load_parquet(path)
    if df is None or df.empty:
        return False

    required_cols = {"revision", "step", "layer", "metric", "value"}
    if not required_cols.issubset(df.columns):
        return False

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    # Left: log-x curves of depth_ld_lambda and mean early/mid meff across steps
    ax_left = axes[0]
    df_left = df[df["metric"].isin(["depth_ld_lambda", "meff"])].copy()
    if not df_left.empty:
        # For meff, compute mean over early/mid layers per step/revision
        max_layer = df_left["layer"].max()
        third = max_layer / 3.0
        df_meff = df_left[df_left["metric"] == "meff"].copy()
        if not df_meff.empty:
            df_meff["band"] = np.where(df_meff["layer"] < third, "early", "mid")
            meff_mean = (
                df_meff.groupby(["revision", "step", "band"])["value"]
                .mean()
                .reset_index()
            )
            for band in ["early", "mid"]:
                sub = meff_mean[meff_mean["band"] == band]
                if not sub.empty:
                    ax_left.plot(
                        sub["step"] + 1,
                        sub["value"],
                        label=f"mean {band} meff",
                        linewidth=1.5,
                    )

        df_lambda = df_left[df_left["metric"] == "depth_ld_lambda"]
        if not df_lambda.empty:
            # Average across layers if multiple per step/revision
            lambda_mean = (
                df_lambda.groupby(["revision", "step"])["value"].mean().reset_index()
            )
            ax_left.plot(
                lambda_mean["step"] + 1,
                lambda_mean["value"],
                label="depth_ld_lambda",
                linewidth=2,
                linestyle="--",
            )

    ax_left.set_xscale("log")
    ax_left.set_xlabel("Step + 1")
    ax_left.set_ylabel("Value")
    ax_left.set_title("Pretraining LD metrics vs step")
    ax_left.legend(fontsize=8)
    ax_left.grid(True, alpha=0.3)

    # Right: per-layer cka_to_final curves colored by revision
    ax_right = axes[1]
    df_cka = df[df["metric"] == "cka_to_final"].copy()
    if not df_cka.empty:
        rev_order = df_cka[["revision", "step"]].drop_duplicates().sort_values("step")
        revisions = rev_order["revision"].tolist()
        cmap = plt.cm.viridis(np.linspace(0, 1, max(1, len(revisions))))
        for i, rev in enumerate(revisions):
            sub = df_cka[df_cka["revision"] == rev].sort_values("layer")
            ax_right.plot(
                sub["layer"],
                sub["value"],
                color=cmap[i],
                linewidth=1.2,
                label=str(rev),
            )
        # Add a legend with limited entries if too many revisions
        if len(revisions) > 8:
            handles, labels = ax_right.get_legend_handles_labels()
            step = max(1, len(handles) // 6)
            ax_right.legend(
                handles[::step],
                labels[::step],
                fontsize=7,
                title="Revision",
                loc="best",
            )
        else:
            ax_right.legend(fontsize=8, title="Revision")

    ax_right.set_xlabel("Layer")
    ax_right.set_ylabel("CKA to final")
    ax_right.set_title("Per-layer CKA to final by revision")
    ax_right.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig7_pretrain_ld.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def fig8_subnetwork_overlap(results_dir: str, out_dir: str) -> bool:
    path = os.path.join(results_dir, "weight_overlap.json")
    data = load_json(path)
    if data is None:
        return False

    cosine_key = "cosine_similarity_base"
    fold_key = "fold_enrichment_base"
    within_key = "within_arm_layer_stats"

    if cosine_key not in data or within_key not in data:
        return False

    cos_data = data[cosine_key]
    labels = cos_data.get("labels", [])
    matrix = np.array(cos_data.get("matrix", []))
    if len(labels) == 0 or matrix.size == 0:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left heatmap of NxN cosine similarity with annotations
    ax_left = axes[0]
    n = len(labels)
    im = ax_left.imshow(matrix, cmap="coolwarm", vmin=-1, vmax=1, aspect="auto")
    ax_left.set_xticks(range(n))
    ax_left.set_yticks(range(n))
    ax_left.set_xticklabels(labels, rotation=45, ha="right", fontsize=7)
    ax_left.set_yticklabels(labels, fontsize=7)
    # Annotate values
    for i in range(n):
        for j in range(n):
            val = matrix[i, j]
            color = "white" if abs(val) > 0.5 else "black"
            ax_left.text(
                j,
                i,
                f"{val:.2f}",
                ha="center",
                va="center",
                fontsize=6,
                color=color,
            )
    fig.colorbar(im, ax=ax_left, fraction=0.046, pad=0.04)
    ax_left.set_title("Cosine similarity across (arm, seed)")

    # Right grouped bars of early/mid/deep within-arm cross-seed cosine per arm
    ax_right = axes[1]
    within_data = data[within_key]
    arms = sorted(within_data.keys())
    if len(arms) == 0:
        plt.close(fig)
        return False

    early_vals, mid_vals, deep_vals = [], [], []
    for arm in arms:
        stats = within_data[arm]
        early_vals.append(stats.get("early_cos_mean", np.nan))
        mid_vals.append(stats.get("mid_cos_mean", np.nan))
        deep_vals.append(stats.get("deep_cos_mean", np.nan))

    x = np.arange(len(arms))
    width = 0.25
    ax_right.bar(x - width, early_vals, width, label="Early", color="#1f77b4")
    ax_right.bar(x, mid_vals, width, label="Mid", color="#ff7f0e")
    ax_right.bar(x + width, deep_vals, width, label="Deep", color="#2ca02c")

    ax_right.set_xticks(x)
    ax_right.set_xticklabels(arms, rotation=45, ha="right", fontsize=8)
    ax_right.set_ylabel("Cosine similarity (mean)")
    ax_right.set_title("Within-arm cross-seed cosine by layer band")
    ax_right.legend(fontsize=8)
    ax_right.grid(True, axis="y", alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig8_subnetwork_overlap.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def fig9_kl_mediation_rotation(results_dir: str, out_dir: str) -> bool:
    metrics_path = os.path.join(results_dir, "metrics.parquet")
    df_metrics = load_parquet(metrics_path)
    if df_metrics is None or df_metrics.empty or "metric" not in df_metrics.columns:
        return False

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # Left: kl_to_base vs delta_lm_loss relative to A0 with OLS regression (pivot long metrics)
    ax_left = axes[0]
    g_df = df_metrics[df_metrics["layer"].isna()].pivot_table(
        index=["arm", "seed", "step", "matched"], columns="metric", values="value", aggfunc="first"
    ).reset_index()
    kl_col = "kl_to_base" if "kl_to_base" in g_df.columns else ("kl_to_parent" if "kl_to_parent" in g_df.columns else None)
    if kl_col is None or "lm_loss" not in g_df.columns:
        plt.close(fig)
        return False
    a0_loss = g_df[g_df["arm"] == "A0"]["lm_loss"].mean()
    base_loss = float(a0_loss) if np.isfinite(a0_loss) else float(g_df["lm_loss"].min())
    g_df["delta_lm_loss"] = g_df["lm_loss"] - base_loss
    g_clean = g_df.dropna(subset=[kl_col, "delta_lm_loss"])
    if len(g_clean) > 1:
        for arm, adf in g_clean.groupby("arm"):
            ax_left.scatter(adf[kl_col], adf["delta_lm_loss"], s=36, alpha=0.8, label=str(arm))
        x_clean = g_clean[kl_col].to_numpy(dtype=float)
        y_clean = g_clean["delta_lm_loss"].to_numpy(dtype=float)
        if np.std(x_clean) > 1e-12:
            coeffs = np.polyfit(x_clean, y_clean, 1)
            poly = np.poly1d(coeffs)
            x_line = np.linspace(x_clean.min(), x_clean.max(), 100)
            ax_left.plot(x_line, poly(x_line), "k--", linewidth=1.6, label="OLS fit")
            ss_res = np.sum((y_clean - poly(x_clean)) ** 2)
            ss_tot = np.sum((y_clean - np.mean(y_clean)) ** 2)
            r2 = 1.0 - (ss_res / ss_tot) if ss_tot > 0 else 0.0
            ax_left.set_title(f"Forgetting vs. KL to Base (R²={r2:.3f})")
        else:
            ax_left.set_title("Forgetting vs. KL to Base")
        ax_left.legend(fontsize=8)
    ax_left.set_xlabel(kl_col)
    ax_left.set_ylabel("Δ Pile LM Loss (rel. A0)")
    ax_left.grid(True, alpha=0.3)

    # Right: early-layer (layer < L/3) delta probe_transfer vs delta probe_capacity at matched checkpoints
    ax_right = axes[1]
    l_df = df_metrics[df_metrics["layer"].notna()].copy()
    if l_df.empty:
        plt.close(fig)
        return False
    L_tot = float(l_df["layer"].max()) + 1.0
    if "matched" in l_df.columns and l_df["matched"].any():
        l_df = l_df[(l_df["matched"] == True) | (l_df["arm"] == "A0")]
    early_df = l_df[l_df["layer"] < (L_tot / 3.0)]
    tr_df = early_df[early_df["metric"].str.startswith("probe_transfer_")].copy()
    cap_df = early_df[early_df["metric"].str.startswith("probe_capacity_")].copy()
    tr_df["probe"] = tr_df["metric"].str.replace("probe_transfer_", "", regex=False)
    cap_df["probe"] = cap_df["metric"].str.replace("probe_capacity_", "", regex=False)

    a0_tr = tr_df[tr_df["arm"] == "A0"].groupby(["layer", "probe"])["value"].mean().rename("a0_tr")
    a0_cap = cap_df[cap_df["arm"] == "A0"].groupby(["layer", "probe"])["value"].mean().rename("a0_cap")
    tr_m = tr_df.join(a0_tr, on=["layer", "probe"])
    tr_m["delta_tr"] = tr_m["value"] - tr_m["a0_tr"]
    cap_m = cap_df.join(a0_cap, on=["layer", "probe"])
    cap_m["delta_cap"] = cap_m["value"] - cap_m["a0_cap"]

    tr_g = tr_m.groupby(["arm", "seed", "step"])["delta_tr"].mean()
    cap_g = cap_m.groupby(["arm", "seed", "step"])["delta_cap"].mean()
    comb = pd.concat([tr_g, cap_g], axis=1).dropna().reset_index()
    if not comb.empty:
        for arm, adf in comb[comb["arm"] != "A0"].groupby("arm"):
            ax_right.scatter(adf["delta_tr"], adf["delta_cap"], s=45, alpha=0.85, label=str(arm))
            for _, row in adf.iterrows():
                ax_right.annotate(f"{row['arm']}s{int(row['seed'])}", (row["delta_tr"], row["delta_cap"]), fontsize=7, alpha=0.8)
        ax_right.axvline(-0.02, color="gray", linestyle=":", linewidth=1.0)
        ax_right.axhline(-0.02, color="gray", linestyle=":", linewidth=1.0)
        ax_right.axvline(0.0, color="black", linewidth=0.8, alpha=0.5)
        ax_right.axhline(0.0, color="black", linewidth=0.8, alpha=0.5)
        ax_right.legend(fontsize=8, loc="best")
    ax_right.set_xlabel("Early Δ Probe Transfer (rel. A0)")
    ax_right.set_ylabel("Early Δ Probe Capacity (rel. A0)")
    ax_right.set_title("Rotation (ΔTransfer<0, ΔCap≈0) vs. Destruction (Both<0)")
    ax_right.grid(True, alpha=0.3)

    fig.tight_layout()
    out_path = os.path.join(out_dir, "fig9_kl_mediation_rotation.png")
    fig.savefig(out_path, dpi=180, bbox_inches="tight")
    plt.close(fig)
    return True


def main():
    parser = argparse.ArgumentParser(description="Generate extra publication figures.")
    parser.add_argument("--results-dir", type=str, default="results", help="Results directory")
    args = parser.parse_args()

    results_dir = args.results_dir
    out_dir = os.path.join(results_dir, "figures")
    os.makedirs(out_dir, exist_ok=True)

    fig7_pretrain_ld(results_dir, out_dir)
    fig8_subnetwork_overlap(results_dir, out_dir)
    fig9_kl_mediation_rotation(results_dir, out_dir)


if __name__ == "__main__":
    main()
