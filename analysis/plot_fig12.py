"""Regenerate Figure 3 (fig12_reciprocal_transplant.png) from verified JSON results without overlapping x-axis labels."""
from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
OUT_PATH = RESULTS / "figures" / "fig12_reciprocal_transplant.png"


def _load_entries(path: Path) -> dict[str, dict[str, float]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {row["name"]: row for row in data["results"]}


def _summarize_a0xa2() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    keys = ["parent_a", "parent_b", "rescue", "transfer"]
    seeds = [_load_entries(RESULTS / f"transplant_a0xa2_s{s}.json") for s in (0, 1, 2)]
    acc_means, acc_stds, loss_means, loss_stds = [], [], [], []
    for k in keys:
        accs = [sd[k]["exact_acc"] for sd in seeds]
        # Δ LM loss (×10^-3) relative to Parent A within each seed
        dlosses = [(sd[k]["lm_loss"] - sd["parent_a"]["lm_loss"]) * 1000.0 for sd in seeds]
        acc_means.append(float(np.mean(accs)))
        acc_stds.append(float(np.std(accs, ddof=1)))
        loss_means.append(float(np.mean(dlosses)))
        loss_stds.append(float(np.std(dlosses, ddof=1)))
    return (
        np.array(acc_means),
        np.array(acc_stds),
        np.array(loss_means),
        np.array(loss_stds),
    )


def _summarize_a1xa3() -> tuple[np.ndarray, np.ndarray]:
    keys = ["parent_a", "parent_b", "rescue", "transfer"]
    sd = _load_entries(RESULTS / "transplant_a1xa3_s0.json")
    accs = [sd[k]["exact_acc"] for k in keys]
    dlosses = [(sd[k]["lm_loss"] - sd["parent_a"]["lm_loss"]) * 1000.0 for k in keys]
    return np.array(accs), np.array(dlosses)


def _draw_panel(
    ax: plt.Axes,
    title: str,
    xlabels: list[str],
    accs: np.ndarray,
    dlosses: np.ndarray,
    acc_err: np.ndarray | None,
    loss_err: np.ndarray | None,
    acc_ylim: tuple[float, float],
    loss_ylim: tuple[float, float],
) -> None:
    x = np.arange(len(xlabels))
    width = 0.34

    err_kw = {"elinewidth": 1.4, "capthick": 1.2}
    b1 = ax.bar(
        x - width / 2,
        accs,
        width,
        yerr=acc_err,
        capsize=4 if acc_err is not None else 0,
        error_kw=err_kw,
        color="#3572ef",
        label="Exact Accuracy",
    )
    ax.set_ylabel("Exact Accuracy", color="#1a56db", fontsize=11)
    ax.set_ylim(*acc_ylim)
    ax.tick_params(axis="y", labelsize=10)
    ax.set_xticks(x)
    ax.set_xticklabels(xlabels, fontsize=9.5, linespacing=1.15)
    ax.spines["top"].set_visible(False)

    ax2 = ax.twinx()
    b2 = ax2.bar(
        x + width / 2,
        dlosses,
        width,
        yerr=loss_err,
        capsize=4 if loss_err is not None else 0,
        error_kw=err_kw,
        color="#e15249",
        label=r"$\Delta$ LM Loss ($\times 10^{-3}$)",
    )
    ax2.set_ylabel(r"$\Delta$ LM Loss vs Parent A ($\times 10^{-3}$)", color="#c92a2a", fontsize=11)
    ax2.set_ylim(*loss_ylim)
    ax2.tick_params(axis="y", labelsize=10)
    ax2.spines["top"].set_visible(False)

    ax.set_title(title, fontsize=12.5, pad=10)
    ax.legend([b1, b2], ["Exact Accuracy", r"$\Delta$ LM Loss ($\times 10^{-3}$)"], loc="upper right", frameon=False, fontsize=9.5)


def main() -> None:
    acc_a0, acc_a0_err, dloss_a0, dloss_a0_err = _summarize_a0xa2()
    acc_a1, dloss_a1 = _summarize_a1xa3()

    fig, (ax_l, ax_r) = plt.subplots(1, 2, figsize=(13.6, 5.2), gridspec_kw={"wspace": 0.42})
    fig.suptitle(
        "Reciprocal Transplantation Decouples Pretraining Forgetting from Task Reward",
        fontsize=14,
        fontweight="bold",
        y=0.98,
    )

    _draw_panel(
        ax_l,
        r"A0 $\times$ A2: L2+L3 MLPs (3 seeds)",
        [
            "Parent A\n(Base)",
            "Child\n(GRPO)",
            "Rescue\n(Child w/\nL2–3 A0)",
            "Transfer\n(Base w/\nL2–3 GRPO)",
        ],
        acc_a0,
        dloss_a0,
        acc_a0_err,
        dloss_a0_err,
        acc_ylim=(0.0, 0.365),
        loss_ylim=(0.0, 2.20),
    )

    _draw_panel(
        ax_r,
        r"A1 $\times$ A3_final: L21 MLP (seed 0)",
        [
            "Parent A\n(A1 SFT)",
            "Child\n(A3 RL)",
            "Rescue\n(Child w/\nL21 A1)",
            "Transfer\n(A1 w/\nL21 A3)",
        ],
        acc_a1,
        dloss_a1,
        None,
        None,
        acc_ylim=(0.0, 0.44),
        loss_ylim=(0.0, 5.0),
    )

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_PATH, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Wrote {OUT_PATH} ({OUT_PATH.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
