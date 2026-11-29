"""Generate the 6 required publication figures from metrics.parquet, mosaics.parquet, and qtl.parquet."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def load_if_exists(path: Path) -> pd.DataFrame | None:
    return pd.read_parquet(path) if path.exists() else None


def fig1_same_layer_cka(metrics_df: pd.DataFrame | None, fig_dir: Path) -> None:
    if metrics_df is None:
        return
    sub = metrics_df[(metrics_df["metric"] == "cka_to_parent") & (metrics_df["matched"])].dropna(subset=["layer"])
    if sub.empty:
        sub = metrics_df[metrics_df["metric"] == "cka_to_parent"].dropna(subset=["layer"])
    if sub.empty:
        return
    grp = sub.groupby(["arm", "layer"])["value"].agg(["mean", "std"]).reset_index()
    fig, ax = plt.subplots(figsize=(8, 5))
    for arm, adf in grp.groupby("arm"):
        adf = adf.sort_values("layer")
        ax.plot(adf["layer"], adf["mean"], marker="o", label=arm)
        if adf["std"].notna().any():
            ax.fill_between(adf["layer"], adf["mean"] - adf["std"].fillna(0), adf["mean"] + adf["std"].fillna(0), alpha=0.15)
    ax.set_xlabel("Layer")
    ax.set_ylabel("Linear CKA to Parent")
    ax.set_title("Same-Layer CKA by Depth (Matched Checkpoint)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig1_same_layer_cka.png", dpi=180)
    plt.close(fig)


def fig2_probes_transfer_capacity(metrics_df: pd.DataFrame | None, fig_dir: Path) -> None:
    if metrics_df is None:
        return
    sub = metrics_df[metrics_df["matched"]] if metrics_df["matched"].any() else metrics_df
    probe_names = ["curr_token", "prev_token", "pos_bucket", "pos_tag"]
    fig, axes = plt.subplots(2, 2, figsize=(12, 8), sharex=True)
    plotted = False
    for ax, pname in zip(axes.flat, probe_names):
        tr = sub[sub["metric"] == f"probe_transfer_{pname}"].dropna(subset=["layer"])
        cap = sub[sub["metric"] == f"probe_capacity_{pname}"].dropna(subset=["layer"])
        for arm in sorted(set(tr["arm"]).union(set(cap["arm"]))):
            t_a = tr[tr["arm"] == arm].groupby("layer")["value"].mean()
            c_a = cap[cap["arm"] == arm].groupby("layer")["value"].mean()
            if not t_a.empty:
                ax.plot(t_a.index, t_a.values, marker="o", linestyle="-", label=f"{arm} transfer")
                plotted = True
            if not c_a.empty:
                ax.plot(c_a.index, c_a.values, marker="x", linestyle="--", label=f"{arm} capacity")
                plotted = True
        ax.set_title(pname)
        ax.set_ylabel("Val Accuracy")
        ax.grid(alpha=0.3)
    if not plotted:
        plt.close(fig)
        return
    axes[1, 0].set_xlabel("Layer")
    axes[1, 1].set_xlabel("Layer")
    axes[0, 0].legend(fontsize=7, ncol=2)
    fig.suptitle("Early/Deep Linear Probe Transfer vs. Retrained Capacity")
    fig.tight_layout()
    fig.savefig(fig_dir / "fig2_probes_transfer_capacity.png", dpi=180)
    plt.close(fig)


def fig3_ld_decay_meff(metrics_df: pd.DataFrame | None, fig_dir: Path) -> None:
    if metrics_df is None:
        return
    sub = metrics_df[metrics_df["matched"]] if metrics_df["matched"].any() else metrics_df
    me = sub[sub["metric"] == "meff"].dropna(subset=["layer"])
    lam = sub[sub["metric"] == "depth_ld_lambda"]
    if me.empty and lam.empty:
        return
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for arm, adf in me.groupby("arm"):
        g = adf.groupby("layer")["value"].mean()
        axes[0].plot(g.index, g.values, marker="o", label=arm)
    axes[0].set_xlabel("Layer")
    axes[0].set_ylabel("Meff (Li & Ji 2005)")
    axes[0].set_title("Effective Independent Dimensions per Layer")
    axes[0].legend()
    axes[0].grid(alpha=0.3)

    if not lam.empty:
        g_lam = lam.groupby("arm")["value"].agg(["mean", "std"]).reset_index()
        axes[1].bar(g_lam["arm"], g_lam["mean"], yerr=g_lam["std"].fillna(0), capsize=4)
        axes[1].set_ylabel("Depth LD Decay Lambda (layers)")
        axes[1].set_title("Depth CKA Decay Length by Arm")
        axes[1].grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig3_ld_decay_meff.png", dpi=180)
    plt.close(fig)


def fig4_forgetting_vs_kl(metrics_df: pd.DataFrame | None, fig_dir: Path) -> None:
    if metrics_df is None:
        return
    loss = metrics_df[metrics_df["metric"] == "lm_loss"][["arm", "seed", "step", "value"]].rename(columns={"value": "lm_loss"})
    kl = metrics_df[metrics_df["metric"] == "kl_to_parent"][["arm", "seed", "step", "value"]].rename(columns={"value": "kl"})
    merged = pd.merge(loss, kl, on=["arm", "seed", "step"])
    if merged.empty:
        return
    a0 = merged[merged["arm"] == "A0"]["lm_loss"].mean()
    base_loss = a0 if np.isfinite(a0) else merged["lm_loss"].min()
    merged["delta_loss"] = merged["lm_loss"] - base_loss

    fig, ax = plt.subplots(figsize=(7, 5))
    for arm, adf in merged.groupby("arm"):
        ax.scatter(adf["kl"], adf["delta_loss"], label=arm, alpha=0.75)
    if len(merged) >= 2 and merged["kl"].std() > 0:
        r = np.corrcoef(merged["kl"], merged["delta_loss"])[0, 1]
        ax.set_title(f"Forgetting (Δ Pile LM Loss) vs. KL to Parent (R² = {r**2:.3f})")
    else:
        ax.set_title("Forgetting vs. KL to Parent")
    ax.set_xlabel("KL(ft || parent) on Task Prompts")
    ax.set_ylabel("Δ Pile Validation LM Loss")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(fig_dir / "fig4_forgetting_vs_kl.png", dpi=180)
    plt.close(fig)


def fig5_qtl_lod_scan(qtl_df: pd.DataFrame | None, fig_dir: Path) -> None:
    if qtl_df is None or qtl_df.empty:
        return
    for (cross, gran, pheno), sub in qtl_df.groupby(["cross", "granularity", "phenotype"]):
        g = sub.groupby("locus").agg({"lod": "mean", "threshold": "mean"}).reset_index()
        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(g["locus"], g["lod"], marker=".", linewidth=1.2)
        ax.axhline(g["threshold"].iloc[0], color="red", linestyle="--", label=f"95% perm threshold ({g['threshold'].iloc[0]:.2f})")
        ax.set_xlabel("Locus Index (Depth Order)")
        ax.set_ylabel("Mean LOD")
        ax.set_title(f"QTL Scan: {cross} | {gran} | {pheno}")
        ax.legend()
        ax.grid(alpha=0.3)
        fig.tight_layout()
        safe = f"{cross}_{gran}_{pheno}".replace(" ", "_").replace("×", "x")
        fig.savefig(fig_dir / f"fig5_qtl_lod_{safe}.png", dpi=180)
        plt.close(fig)


def fig6_epistasis_heatmap(summary_path: Path, fig_dir: Path) -> None:
    if not summary_path.exists():
        return
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    for scan in summary.get("scans", []):
        epi = scan.get("epistasis", {})
        if "lod_matrix" not in epi:
            continue
        mat = np.array(epi["lod_matrix"], dtype=float)
        top_idx = epi["top_indices"]
        fig, ax = plt.subplots(figsize=(6, 5))
        im = ax.imshow(mat, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(top_idx)))
        ax.set_xticklabels(top_idx, rotation=90, fontsize=7)
        ax.set_yticks(range(len(top_idx)))
        ax.set_yticklabels(top_idx, fontsize=7)
        fig.colorbar(im, ax=ax, label="Interaction LOD")
        ax.set_title(f"Epistasis Top-{len(top_idx)}: {scan['cross']} | {scan['granularity']} | {scan['phenotype']}")
        fig.tight_layout()
        safe = f"{scan['cross']}_{scan['granularity']}_{scan['phenotype']}".replace(" ", "_")
        fig.savefig(fig_dir / f"fig6_epistasis_{safe}.png", dpi=180)
        plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results-dir", default="results")
    args = ap.parse_args()
    rdir = Path(args.results_dir)
    fdir = rdir / "figures"
    fdir.mkdir(parents=True, exist_ok=True)

    mdf = load_if_exists(rdir / "metrics.parquet")
    qdf = load_if_exists(rdir / "qtl.parquet")
    fig1_same_layer_cka(mdf, fdir)
    fig2_probes_transfer_capacity(mdf, fdir)
    fig3_ld_decay_meff(mdf, fdir)
    fig4_forgetting_vs_kl(mdf, fdir)
    fig5_qtl_lod_scan(qdf, fdir)
    fig6_epistasis_heatmap(rdir / "qtl_summary.json", fdir)
    print(f"Figures written to {fdir}")


if __name__ == "__main__":
    main()
