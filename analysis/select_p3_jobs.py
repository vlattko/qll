#!/usr/bin/env python3
"""Select P3 evaluation jobs from RL-QTL training logs."""

import argparse
import json
import os
import re
from collections import defaultdict
from pathlib import Path


def parse_log_line(line: str):
    """Parse a checkpoint eval line from log file."""
    m = re.search(
        r"ckpt=(\S+)\s+n=\d+\s+exact_acc=([\d.]+)\s+\(\d+/\d+\)\s+fmt=([\d.]+)",
        line,
    )
    if not m:
        return None
    ckpt_path = m.group(1)
    exact_acc = float(m.group(2))
    fmt = float(m.group(3))

    # Extract arm and seed from path like results/arms/A1_s0/checkpoint-50
    arm_match = re.search(r"/([Aa]\d(?:_kl\d+)?)_", ckpt_path)
    if not arm_match:
        return None
    arm = arm_match.group(1).upper()

    seed_match = re.search(r"_s(\d+)", ckpt_path)
    if not seed_match:
        return None
    seed = int(seed_match.group(1))

    # Extract step from checkpoint-<N> or final_model -> 9999
    step_match = re.search(r"checkpoint-(\d+)", ckpt_path)
    if step_match:
        step = int(step_match.group(1))
    elif "final_model" in ckpt_path:
        step = 550
        ts = Path(ckpt_path) / "trainer_state.json"
        if ts.exists():
            try:
                step = int(json.loads(ts.read_text()).get("global_step", 550))
            except Exception:
                pass
    else:
        return None

    return {
        "arm": arm,
        "seed": seed,
        "step": step,
        "exact_acc": exact_acc,
        "fmt": fmt,
        "ckpt_path": ckpt_path,
    }


def scan_logs(log_files: list[str]):
    """Scan log files in order; later log files override earlier ones for the same (arm, seed)."""
    by_group = defaultdict(dict)
    for lf in log_files:
        if not os.path.exists(lf):
            continue
        group_recs = defaultdict(list)
        with open(lf) as f:
            for line in f:
                rec = parse_log_line(line)
                if rec:
                    group_recs[(rec["arm"], rec["seed"])].append(rec)
        for key, recs in group_recs.items():
            # Only A3 retry runs replaced the old A3 directory; A4_early/A5_early merge additional steps
            if ("retry" in os.path.basename(lf) and key[0] == "A3") or key not in by_group:
                by_group[key] = {r["step"]: r for r in recs}
            else:
                for r in recs:
                    by_group[key][r["step"]] = r
    out = []
    for recs_map in by_group.values():
        out.extend(recs_map.values())
    return out


def group_by_arm_seed(records):
    """Group records by (arm, seed)."""
    groups = defaultdict(list)
    for r in records:
        groups[(r["arm"], r["seed"])].append(r)
    return groups


def select_checkpoints(groups, target_acc):
    """For each (arm, seed), pick matched and final checkpoints."""
    results = {}
    for key, recs in groups.items():
        # Sort by step
        sorted_recs = sorted(recs, key=lambda x: x["step"])

        # Matched: minimize |exact_acc - target_acc|, tie-break by higher fmt
        matched = min(
            sorted_recs,
            key=lambda r: (abs(r["exact_acc"] - target_acc), -r["fmt"]),
        )

        # Final/latest checkpoint
        final = sorted_recs[-1]

        results[key] = {
            "matched": matched,
            "final": final,
            "all_steps": [r["step"] for r in sorted_recs],
        }
    return results


def build_eval_jobs(checkpoint_info, target_acc):
    """Build list of eval job dicts."""
    jobs = []

    # Add A0 base model entry
    a0_entry = {
        "arm": "A0",
        "seed": 0,
        "step": 0,
        "exact_acc": None,
        "fmt": None,
        "ckpt_path": "Qwen/Qwen2.5-0.5B",
        "matched": True,
        "parent_path": "Qwen/Qwen2.5-0.5B",
    }
    jobs.append(a0_entry)

    # Collect A1 matched ckpt per seed for parent resolution of A3/A3_kl04/A5
    a1_matched_by_seed = {}
    for (arm, seed), info in checkpoint_info.items():
        if arm == "A1":
            a1_matched_by_seed[seed] = info["matched"]["ckpt_path"]

    for (arm, seed), info in sorted(checkpoint_info.items()):
        matched = info["matched"]
        final = info["final"]
        all_steps = info["all_steps"]

        # Determine parent path
        if arm in ("A0", "A1", "A2", "A4"):
            parent_path = "Qwen/Qwen2.5-0.5B"
        elif arm in ("A3", "A3_KL04", "A5"):
            parent_path = a1_matched_by_seed.get(seed, "Qwen/Qwen2.5-0.5B")
        else:
            parent_path = "Qwen/Qwen2.5-0.5B"

        # Collect distinct checkpoints to evaluate
        ckpts_to_eval = []

        # Early/intermediate step (first step if distinct from matched and final)
        first_step_rec = min(
            [r for r in checkpoint_info[(arm, seed)]["all_steps"]],
            key=lambda s: s,
        )
        # Find the record with the smallest step
        all_recs = []
        for (a, s), inf in checkpoint_info.items():
            if a == arm and s == seed:
                pass  # already have info

        # Rebuild from original data - we need access to all records per group
        # Let's restructure: store all recs in checkpoint_info
        # For now, use the steps list to find early step
        if len(all_steps) > 1:
            early_step = min(all_steps)
            # Find record with that step - we need to reconstruct
            # We'll handle this differently below

        # Actually let's just add matched and final, plus first if distinct
        added_paths = set()

        # Matched checkpoint
        ckpts_to_eval.append({
            "arm": arm,
            "seed": seed,
            "step": matched["step"],
            "exact_acc": matched["exact_acc"],
            "fmt": matched["fmt"],
            "ckpt_path": matched["ckpt_path"],
            "matched": True,
            "parent_path": parent_path,
        })
        added_paths.add(matched["ckpt_path"])

        # Final checkpoint if distinct from matched
        if final["ckpt_path"] != matched["ckpt_path"]:
            ckpts_to_eval.append({
                "arm": arm,
                "seed": seed,
                "step": final["step"],
                "exact_acc": final["exact_acc"],
                "fmt": final["fmt"],
                "ckpt_path": final["ckpt_path"],
                "matched": False,
                "parent_path": parent_path,
            })
            added_paths.add(final["ckpt_path"])

        # Early step if distinct from both matched and final
        if len(all_steps) > 2:
            early_step = min(all_steps)
            # We need the actual record for early step - let's fix by storing all recs
            # For simplicity, skip early if we don't have easy access
            pass

        jobs.extend(ckpts_to_eval)

    return jobs


def build_jobs_properly(records, target_acc):
    """Build eval jobs with proper early-step handling."""
    groups = group_by_arm_seed(records)
    checkpoint_info = select_checkpoints(groups, target_acc)

    # Store all records per group for early step lookup
    all_recs_by_group = {}
    for (arm, seed), recs in groups.items():
        all_recs_by_group[(arm, seed)] = sorted(recs, key=lambda x: x["step"])

    jobs = []

    # A0 base model
    jobs.append({
        "arm": "A0",
        "seed": 0,
        "step": 0,
        "exact_acc": None,
        "fmt": None,
        "ckpt_path": "Qwen/Qwen2.5-0.5B",
        "matched": True,
        "parent_path": "Qwen/Qwen2.5-0.5B",
    })

    # A1 matched ckpt per seed for parent resolution
    a1_matched_by_seed = {}
    for (arm, seed), info in checkpoint_info.items():
        if arm == "A1":
            a1_matched_by_seed[seed] = info["matched"]["ckpt_path"]

    for (arm, seed) in sorted(checkpoint_info.keys()):
        info = checkpoint_info[(arm, seed)]
        all_recs = all_recs_by_group[(arm, seed)]
        matched = info["matched"]
        final = info["final"]

        if arm in ("A0", "A1", "A2", "A4"):
            parent_path = "Qwen/Qwen2.5-0.5B"
        elif arm in ("A3", "A3_KL04", "A5"):
            parent_path = a1_matched_by_seed.get(seed, "Qwen/Qwen2.5-0.5B")
        else:
            parent_path = "Qwen/Qwen2.5-0.5B"

        added_paths = set()

        # Early/intermediate step (first checkpoint if distinct)
        if len(all_recs) > 1:
            early_rec = all_recs[0]
            if early_rec["ckpt_path"] != matched["ckpt_path"] and early_rec["ckpt_path"] != final["ckpt_path"]:
                jobs.append({
                    "arm": arm,
                    "seed": seed,
                    "step": early_rec["step"],
                    "exact_acc": early_rec["exact_acc"],
                    "fmt": early_rec["fmt"],
                    "ckpt_path": early_rec["ckpt_path"],
                    "matched": False,
                    "parent_path": parent_path,
                })
                added_paths.add(early_rec["ckpt_path"])

        # Matched checkpoint
        if matched["ckpt_path"] not in added_paths:
            jobs.append({
                "arm": arm,
                "seed": seed,
                "step": matched["step"],
                "exact_acc": matched["exact_acc"],
                "fmt": matched["fmt"],
                "ckpt_path": matched["ckpt_path"],
                "matched": True,
                "parent_path": parent_path,
            })
            added_paths.add(matched["ckpt_path"])

        # Final checkpoint if distinct from matched
        if final["ckpt_path"] not in added_paths:
            jobs.append({
                "arm": arm,
                "seed": seed,
                "step": final["step"],
                "exact_acc": final["exact_acc"],
                "fmt": final["fmt"],
                "ckpt_path": final["ckpt_path"],
                "matched": False,
                "parent_path": parent_path,
            })

    return jobs


def write_bash_script(jobs, out_path, parquet_name):
    """Write valid bash script calling metrics/eval_checkpoint.py."""
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="\n") as f:
        f.write("#!/usr/bin/env bash\nset -euo pipefail\n\n")
        for job in jobs:
            cmd_parts = [
                "PYTHONPATH=. ~/venv_qtl/bin/python metrics/eval_checkpoint.py",
                f"--arm {job['arm']}",
                f"--seed {job['seed']}",
                f"--step {job['step']}",
                f"--ckpt-path {job['ckpt_path']}",
                f"--parent-path {job['parent_path']}",
                "--base-path Qwen/Qwen2.5-0.5B",
                "--probe-pt data/probe_set.pt",
                "--eval-parquet data/cd3_easy/cd3_eval.parquet",
                "--n-eval 512",
                f"--out-parquet results/{parquet_name}",
            ]
            if job["matched"]:
                cmd_parts.append("--matched")
            f.write(" ".join(cmd_parts) + "\n")


def print_markdown_summary(jobs):
    """Print markdown summary table."""
    print("\n## P3 Evaluation Plan Summary\n")
    print("| Arm | Seed | Step | Exact Acc | FMT | Matched | Parent | Ckpt Path |")
    print("|-----|------|------|-----------|-----|---------|--------|-----------|")
    for job in sorted(jobs, key=lambda x: (x["arm"], x["seed"], x["step"])):
        acc_str = f"{job['exact_acc']:.4f}" if job["exact_acc"] is not None else "N/A"
        fmt_str = f"{job['fmt']:.4f}" if job["fmt"] is not None else "N/A"
        matched_str = "Yes" if job["matched"] else "No"
        print(f"| {job['arm']} | {job['seed']} | {job['step']} | {acc_str} | {fmt_str} | {matched_str} | `{job['parent_path']}` | `{job['ckpt_path']}` |")


def _is_h1_job(job):
    arm, seed = job["arm"], job["seed"]
    if arm in ("A0", "A1", "A5", "A3_KL04"):
        return True
    if arm in ("A2", "A3") and seed == 2:
        return True
    if arm == "A4" and seed == 2:
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description="Select P3 eval jobs from logs")
    parser.add_argument("--logs", type=str, required=True, help="Comma-separated log files")
    parser.add_argument("--target-acc", type=float, default=0.28)
    parser.add_argument("--out-json", type=str, default="results/p3_plan.json")
    parser.add_argument("--out-h1", type=str, default="results/run_p3_h1.sh")
    parser.add_argument("--out-h2", type=str, default="results/run_p3_h2.sh")
    args = parser.parse_args()

    log_files = [lf.strip() for lf in args.logs.split(",")]
    records = scan_logs(log_files)

    if not records:
        print("No valid checkpoint records found.")
        return

    jobs = build_jobs_properly(records, args.target_acc)

    # Route checkpoints to the GB10 node that hosts them locally
    h1_jobs = [j for j in jobs if _is_h1_job(j)]
    h2_jobs = [j for j in jobs if not _is_h1_job(j)]

    write_bash_script(h1_jobs, args.out_h1, "metrics_h1.parquet")
    write_bash_script(h2_jobs, args.out_h2, "metrics_h2.parquet")

    os.makedirs(os.path.dirname(args.out_json) or ".", exist_ok=True)
    with open(args.out_json, "w") as f:
        json.dump(jobs, f, indent=2)

    print_markdown_summary(jobs)


if __name__ == "__main__":
    main()
