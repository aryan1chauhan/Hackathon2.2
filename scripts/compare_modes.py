"""
Comparative Multi-Episode Benchmark Suite for Disaster LLM Coordinator Platform.
Evaluates Greedy, Coordinated (Hungarian), LLM Cognitive Broker (offline heuristic
fallback by default, or live Gemini via --live-llm), and PPO RL baseline across
deterministic multi-seed disaster episodes.
"""

import argparse
import csv
import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

# Ensure local module priority
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import backend.runner as runner_module
from coordinator.llm_coordinator import make_smart_llm_client


DEFAULT_SEEDS = [42, 101, 202, 303, 404]
DEFAULT_MODES = ["greedy", "coordinated", "llm", "ppo"]


def aggregate_records(mode_records: List[Dict[str, Any]]) -> Dict[str, float]:
    """Computes summary statistics for a list of episode records."""
    rescued_vals = [r["rescued"] for r in mode_records]
    died_vals = [r["died"] for r in mode_records]
    surv_vals = [r["survival_rate"] for r in mode_records]
    wait_vals = [r["avg_wait"] for r in mode_records if r["avg_wait"] > 0]
    fairness_vals = [r["fairness"] for r in mode_records]
    time_vals = [r["runtime_s"] for r in mode_records]

    return {
        "mean_rescued": float(np.mean(rescued_vals)),
        "std_rescued": float(np.std(rescued_vals)),
        "mean_died": float(np.mean(died_vals)),
        "mean_survival": float(np.mean(surv_vals)),
        "mean_wait": float(np.mean(wait_vals)) if wait_vals else 0.0,
        "mean_fairness": float(np.mean(fairness_vals)),
        "mean_time": float(np.mean(time_vals)),
    }


def build_takeaways(aggregated_stats: Dict[str, Dict[str, float]], modes: List[str]) -> List[str]:
    """Builds report takeaways dynamically from actual benchmark metrics."""
    if not modes:
        return []
    best_rescued = max(modes, key=lambda m: aggregated_stats[m]["mean_rescued"])
    best_survival = max(modes, key=lambda m: aggregated_stats[m]["mean_survival"])
    active_modes = [m for m in modes if aggregated_stats[m]["mean_rescued"] > 0] or modes
    best_fairness = max(active_modes, key=lambda m: aggregated_stats[m]["mean_fairness"])
    fastest = min(modes, key=lambda m: aggregated_stats[m]["mean_time"])

    r_st = aggregated_stats[best_rescued]
    s_st = aggregated_stats[best_survival]
    f_st = aggregated_stats[best_fairness]
    t_st = aggregated_stats[fastest]
    fairness_note = " (among modes with rescues)" if len(active_modes) < len(modes) else ""

    return [
        f"**Highest Mean Rescued:** `{best_rescued.capitalize()}` averaged {r_st['mean_rescued']:.2f} ± {r_st['std_rescued']:.2f} rescued victims per episode.",
        f"**Highest Survival Rate:** `{best_survival.capitalize()}` achieved {s_st['mean_survival']:.1f}% survival ({s_st['mean_died']:.2f} mean casualties).",
        f"**Highest Jain's Fairness{fairness_note}:** `{best_fairness.capitalize()}` scored {f_st['mean_fairness']:.4f} average fairness across agent workloads.",
        f"**Fastest Runtime:** `{fastest.capitalize()}` averaged {t_st['mean_time']:.3f}s per episode.",
    ]


def evaluate_mode(
    mode: str,
    seeds: List[int],
    steps: int = 40,
    live_llm: bool = False,
) -> List[Dict[str, Any]]:
    """Runs evaluation trials for a specific coordination mode."""
    results: List[Dict[str, Any]] = []
    print(f"\nEvaluating mode [{mode.upper()}] over {len(seeds)} episodes...")

    orig_llm_cls = runner_module.LLMCoordinator
    if mode == "llm" and not live_llm:
        runner_module.LLMCoordinator = lambda *args, **kwargs: orig_llm_cls(
            llm_client=make_smart_llm_client(),
            assign_interval=kwargs.get("assign_interval", 3),
        )

    try:
        for seed in seeds:
            start_t = time.time()
            ep = runner_module.run_episode(
                mode=mode,
                steps=steps,
                seed=seed,
                num_agents=3,
                num_victims=8,
                verbose=False,
            )
            elapsed = time.time() - start_t
            summary = ep["summary"]

            rescued = summary["total_rescued"]
            died = summary["total_died"]
            handled = rescued + died
            survival_rate = (rescued / handled * 100.0) if handled > 0 else 100.0

            record = {
                "mode": mode,
                "seed": seed,
                "steps": steps,
                "rescued": rescued,
                "died": died,
                "survival_rate": round(survival_rate, 2),
                "avg_wait": summary["avg_wait_time"],
                "fairness": summary["fairness_index"],
                "runtime_s": round(elapsed, 3),
            }
            results.append(record)
            print(
                f"  Seed {seed:4d} | Rescued: {rescued:2d} | Died: {died:2d} | "
                f"Survival: {survival_rate:5.1f}% | J: {summary['fairness_index']:.4f}"
            )
    finally:
        runner_module.LLMCoordinator = orig_llm_cls

    return results


def run_benchmark(
    seeds: List[int] = DEFAULT_SEEDS,
    steps: int = 40,
    modes: List[str] = DEFAULT_MODES,
    live_llm: bool = False,
) -> Dict[str, Dict[str, float]]:
    all_records: List[Dict[str, Any]] = []
    aggregated_stats: Dict[str, Dict[str, float]] = {}
    llm_label = "live Gemini" if live_llm else "offline heuristic fallback"

    print("=" * 74, flush=True)
    print("AEGISCOORD // COMPARATIVE MULTI-AGENT PERFORMANCE BENCHMARK", flush=True)
    print(f"Seeds (N={len(seeds)}): {seeds} | Steps: {steps} | Fleet: 3 Agents | LLM: {llm_label}", flush=True)
    print("=" * 74, flush=True)

    for m in modes:
        mode_records = evaluate_mode(m, seeds=seeds, steps=steps, live_llm=live_llm)
        all_records.extend(mode_records)
        aggregated_stats[m] = aggregate_records(mode_records)

    print("\n" + "=" * 74)
    print(f"AGGREGATED BENCHMARK SUMMARY (N = {len(seeds)} Disaster Trials, {steps} Steps Each)")
    print("=" * 74)
    print("| Mode | Mean Rescued | Mean Died | Survival % | Avg Wait (s) | Jain's Fairness | Exec Time (s) |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for m in modes:
        st = aggregated_stats[m]
        print(
            f"| {m.capitalize():11s} | "
            f"{st['mean_rescued']:5.2f} ± {st['std_rescued']:.2f} | "
            f"{st['mean_died']:5.2f} | "
            f"{st['mean_survival']:6.1f}% | "
            f"{st['mean_wait']:6.2f}s | "
            f"{st['mean_fairness']:8.4f} | "
            f"{st['mean_time']:6.3f}s |"
        )
    print("=" * 74)

    csv_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(all_records[0].keys()))
        writer.writeheader()
        writer.writerows(all_records)
    print(f"\nDetailed CSV exported to: {csv_path}")

    takeaways = build_takeaways(aggregated_stats, modes)
    md_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "benchmark_report.md")
    with open(md_path, "w", encoding="utf-8") as f:
        f.write("# AegisCoord Multi-Agent Benchmark Report\n\n")
        f.write(
            f"Comparative evaluation across **N = {len(seeds)}** deterministic disaster trials "
            f"(`seeds={seeds}`, `steps={steps}`, `num_agents=3`, `num_victims=8`, LLM mode: `{llm_label}`).\n\n"
        )
        f.write("| Coordination Mode | Mean Rescued | Mean Casualties | Survival Rate | Avg Wait Time | Jain's Fairness Index | Avg Execution Time |\n")
        f.write("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |\n")
        for m in modes:
            st = aggregated_stats[m]
            f.write(
                f"| **{m.capitalize()}** | "
                f"{st['mean_rescued']:.2f} ± {st['std_rescued']:.2f} | "
                f"{st['mean_died']:.2f} | "
                f"{st['mean_survival']:.1f}% | "
                f"{st['mean_wait']:.2f}s | "
                f"{st['mean_fairness']:.4f} | "
                f"{st['mean_time']:.3f}s |\n"
            )
        f.write("\n\n### Key Takeaways (Generated from Metrics)\n")
        for idx, line in enumerate(takeaways, start=1):
            f.write(f"{idx}. {line}\n")
    print(f"Markdown report exported to: {md_path}")

    return aggregated_stats


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="AegisCoord Multi-Mode Benchmark Runner")
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--seeds", type=int, nargs="+", default=DEFAULT_SEEDS)
    parser.add_argument("--live-llm", action="store_true", help="Use live Gemini API calls instead of offline heuristic fallback.")
    args = parser.parse_args()

    run_benchmark(seeds=args.seeds, steps=args.steps, modes=DEFAULT_MODES, live_llm=args.live_llm)
