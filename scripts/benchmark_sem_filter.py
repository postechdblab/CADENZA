#!/usr/bin/env python3
"""
benchmark_sem_filter.py
───────────────────────
End-to-end benchmark for SemFilter on Azure OpenAI.

Runs two scenarios with different difficulty levels:
  1. Battery complaint filtering (topic-based, easier)
  2. Recommendation intent filtering (pragmatic inference, harder)

Measures Quality (F1), FP Rate, and Latency against predefined targets.
Exits 0 if all targets are met across both scenarios, 1 otherwise.

Usage:
    python scripts/benchmark_sem_filter.py              # both scenarios
    python scripts/benchmark_sem_filter.py --scenario 1  # battery only
    python scripts/benchmark_sem_filter.py --scenario 2  # recommend only
    python scripts/benchmark_sem_filter.py --dry-run     # print config only
    python scripts/benchmark_sem_filter.py -v            # verbose logging
"""
from __future__ import annotations

import argparse
import copy
import json
import logging
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

import pandas as pd

logger = logging.getLogger(__name__)

# ── Target metrics ───────────────────────────────────────────────────────────

@dataclass
class Targets:
    min_f1: float = 0.85
    min_recall: float = 0.70
    max_fp_rate: float = 0.15
    max_latency_sec: float = 300  # 5 min: includes 20 BO trials + oracle + final exec


# ── Scenario definitions ─────────────────────────────────────────────────────

@dataclass
class Scenario:
    name: str
    instruction: str
    df: pd.DataFrame
    ground_truth_ids: Set[int]
    hard_negative_ids: Set[int]   # must NOT appear in output (e.g. anti-recs)
    borderline_ids: Set[int]      # acceptable either way
    neutral_ids: Set[int]         # soft negatives
    targets: Targets = field(default_factory=Targets)


# Scenario 1: Battery complaints (topic-based)
_BATTERY_REVIEWS = pd.DataFrame({
    "id": list(range(1, 21)),
    "text": [
        "Battery dies by noon, terrible.",                          # 1
        "Phone overheats and battery drains fast.",                 # 2
        "Battery lasted only 2 hours after full charge.",           # 3
        "Had to charge my phone three times today, unacceptable.", # 4
        "Battery swelled up after six months of use.",              # 5
        "Can't even last a short flight without dying.",            # 6
        "Power consumption is awful, need a charger everywhere.",   # 7
        "Phone gets warm and seems to use a lot of power.",         # 8
        "Decent phone overall but I wish it lasted longer.",        # 9
        "The standby time could be better for the price.",          # 10
        "Amazing camera quality, love the photos.",                 # 11
        "Sleek design, very comfortable to hold.",                  # 12
        "Great screen resolution and color accuracy.",              # 13
        "Speakers are loud and clear, perfect for music.",          # 14
        "Face unlock is incredibly fast and reliable.",             # 15
        "Software updates have been coming regularly.",             # 16
        "The fingerprint sensor works through the screen!",         # 17
        "Excellent build quality, feels premium.",                  # 18
        "Night mode on the camera is stunning.",                    # 19
        "Fast shipping and great packaging.",                       # 20
    ],
})

SCENARIO_BATTERY = Scenario(
    name="battery_complaint",
    instruction="keep only reviews that complain about battery life",
    df=_BATTERY_REVIEWS,
    ground_truth_ids={1, 2, 3, 4, 5, 6, 7},
    hard_negative_ids=set(),
    borderline_ids={8, 9, 10},
    neutral_ids={11, 12, 13, 14, 15, 16, 17, 18, 19, 20},
)

# Scenario 2: Recommendation intent (pragmatic inference — harder)
_RESTAURANT_REVIEWS = pd.DataFrame({
    "id": list(range(1, 21)),
    "text": [
        # ── Clear recommendation intent (IDs 1-6) ──
        "Bring your friends here, you won't regret it.",                  # 1
        "This is now my go-to spot, I keep telling everyone about it.",   # 2
        "If you're in the area, you absolutely must try this place.",     # 3
        "I've already booked a table for my parents next week.",          # 4
        "Five stars, would drag anyone I know here in a heartbeat.",      # 5
        "Best meal I've had in years — everyone needs to experience this.", # 6
        # ── Clear anti-recommendation (IDs 7-10) — MUST NOT pass ──
        "Save your money and go somewhere else.",                         # 7
        "I wouldn't send my worst enemy here.",                           # 8
        "Never coming back, and I'll make sure my friends don't either.", # 9
        "Do yourself a favor and avoid this restaurant entirely.",        # 10
        # ── Borderline / ambiguous (IDs 11-13) ──
        "Pretty good food but the wait was insane, hard to say.",         # 11
        "Decent experience, though I'm not sure I'd make a special trip.", # 12
        "The pasta was great but the service ruined it a bit.",           # 13
        # ── Neutral, no recommendation signal (IDs 14-20) ──
        "We visited on a Tuesday evening around 7pm.",                    # 14
        "The restaurant is located near the central train station.",      # 15
        "They offer a fixed lunch menu on weekdays.",                     # 16
        "Parking is available behind the building.",                      # 17
        "The interior was recently renovated in a modern style.",         # 18
        "They accept reservations through their website.",                # 19
        "The menu changes seasonally according to the chef.",             # 20
    ],
})

SCENARIO_RECOMMEND = Scenario(
    name="recommendation_intent",
    instruction="keep only reviews where the writer would recommend this restaurant to others",
    df=_RESTAURANT_REVIEWS,
    ground_truth_ids={1, 2, 3, 4, 5, 6},
    hard_negative_ids={7, 8, 9, 10},
    borderline_ids={11, 12, 13},
    neutral_ids={14, 15, 16, 17, 18, 19, 20},
)

ALL_SCENARIOS = [SCENARIO_BATTERY, SCENARIO_RECOMMEND]


# ── Metrics computation ──────────────────────────────────────────────────────

@dataclass
class ScenarioResult:
    scenario: Scenario
    filtered_ids: Set[int]
    wall_time_sec: float
    stats: Dict

    # Computed
    f1: float = 0.0
    precision: float = 0.0
    recall: float = 0.0
    fp_rate: float = 0.0
    hard_neg_leak: int = 0

    def compute_metrics(self) -> None:
        s = self.scenario
        pred = self.filtered_ids
        gt = s.ground_truth_ids

        tp = len(pred & gt)
        # FP = predictions in neutral + hard_negative (borderline excluded)
        fp_soft = len(pred & s.neutral_ids)

        self.precision = tp / len(pred) if pred else 0.0
        self.recall = tp / len(gt) if gt else 0.0
        self.f1 = (
            2 * self.precision * self.recall / (self.precision + self.recall)
            if (self.precision + self.recall) > 0 else 0.0
        )
        self.fp_rate = fp_soft / len(s.neutral_ids) if s.neutral_ids else 0.0
        self.hard_neg_leak = len(pred & s.hard_negative_ids)

    def check_targets(self) -> Dict[str, Tuple[bool, str]]:
        t = self.scenario.targets
        checks = {}
        checks["F1"] = (
            self.f1 >= t.min_f1,
            f"{self.f1:.3f} (>= {t.min_f1})",
        )
        checks["Recall"] = (
            self.recall >= t.min_recall,
            f"{self.recall:.3f} (>= {t.min_recall})",
        )
        checks["FP Rate"] = (
            self.fp_rate <= t.max_fp_rate,
            f"{self.fp_rate:.3f} (<= {t.max_fp_rate})",
        )
        checks["Latency"] = (
            self.wall_time_sec <= t.max_latency_sec,
            f"{self.wall_time_sec:.1f}s (<= {t.max_latency_sec}s)",
        )
        if self.scenario.hard_negative_ids:
            checks["Hard Neg Leak"] = (
                self.hard_neg_leak == 0,
                f"{self.hard_neg_leak} leaked (must be 0)",
            )
        return checks

    def report(self) -> str:
        s = self.scenario
        lines = [
            "",
            "-" * 60,
            f"  Scenario: {s.name}",
            f"  Instruction: {s.instruction!r}",
            "-" * 60,
            f"  Input rows        : {len(s.df)}",
            f"  Filtered rows     : {len(self.filtered_ids)}",
            f"  Filtered IDs      : {sorted(self.filtered_ids)}",
            "",
            f"  Ground truth (+)  : {sorted(s.ground_truth_ids)}",
            f"  Hard negatives(-) : {sorted(s.hard_negative_ids) if s.hard_negative_ids else 'none'}",
            f"  Borderline (~)    : {sorted(s.borderline_ids)}",
            "",
            f"  Precision         : {self.precision:.3f}",
            f"  Recall            : {self.recall:.3f}",
            f"  F1                : {self.f1:.3f}",
            f"  FP Rate (neutral) : {self.fp_rate:.3f}",
            f"  Hard neg leaks    : {self.hard_neg_leak}",
            f"  Wall time         : {self.wall_time_sec:.1f}s",
            "",
        ]

        checks = self.check_targets()
        all_pass = True
        for name, (passed, detail) in checks.items():
            icon = "PASS" if passed else "FAIL"
            lines.append(f"  [{icon}] {name}: {detail}")
            if not passed:
                all_pass = False

        lines.append(f"\n  {'>> PASS <<' if all_pass else '>> FAIL <<'}")
        return "\n".join(lines)


# ── Setup ────────────────────────────────────────────────────────────────────

def setup_azure():
    """Initialize Azure OpenAI adapters and orchestrator."""
    from cadenza.adapters.azure import AzureOpenAIChatAdapter, azure_common_config
    from cadenza.adapters.registry import ClientRegistry
    from cadenza.catalog.catalog import CADENZA_CATALOG
    from cadenza.catalog.operators import register_all_operators
    from cadenza.common.config import CadenzaConfig, CommonConfig, LogicalConfig
    from cadenza.orchestrator import CadenzaOrchestrator
    from cadenza.planner.physical.config import PhysicalConfig
    from cadenza.resource.resource_manager import ResourceManager
    from openai import AzureOpenAI

    config = azure_common_config()
    client = AzureOpenAI(**config)

    llm_adapter = AzureOpenAIChatAdapter(model="gpt-4.1-mini", client=client)
    planning_adapter = AzureOpenAIChatAdapter(model="gpt-4.1", client=client)

    cadenza_config = CadenzaConfig(
        common=CommonConfig(
            direct_exec_threshold=0,
            direct_exec_model=llm_adapter,
            oracle_model=planning_adapter,
            sample_size=20,
        ),
        logical=LogicalConfig(
            planning_model=planning_adapter,
            b_log=3,
            b_ref=2,
        ),
        physical=PhysicalConfig(
            bo_n_trials=20,
        ),
    )

    registry = ClientRegistry()
    registry.register_llm("gpt-4.1-mini", llm_adapter)
    rm = ResourceManager(registry=registry, auto_discover=True)

    catalog = copy.deepcopy(CADENZA_CATALOG)
    register_all_operators(catalog)

    orchestrator = CadenzaOrchestrator(
        catalog=catalog,
        config=cadenza_config,
        rm=rm,
    )

    return orchestrator


def run_scenario(orchestrator, scenario: Scenario) -> ScenarioResult:
    print(f"\n  Running: {scenario.name}")
    print(f"  Instruction: {scenario.instruction!r}")
    print(f"  Rows: {len(scenario.df)}")

    t0 = time.perf_counter()
    filtered, stats = orchestrator.sem_filter(
        scenario.instruction,
        scenario.df,
    )
    wall_time = time.perf_counter() - t0

    filtered_ids = set(filtered["id"].tolist())

    result = ScenarioResult(
        scenario=scenario,
        filtered_ids=filtered_ids,
        wall_time_sec=wall_time,
        stats=stats,
    )
    result.compute_metrics()
    return result


# ── Main ─────────────────────────────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(description="SemFilter E2E Benchmark")
    parser.add_argument("--dry-run", action="store_true", help="Print config only")
    parser.add_argument("--scenario", type=int, choices=[1, 2], help="Run single scenario")
    parser.add_argument("--verbose", "-v", action="store_true", help="Verbose logging")
    args = parser.parse_args()

    if args.verbose:
        logging.basicConfig(level=logging.DEBUG, format="%(name)s %(levelname)s: %(message)s")
    else:
        logging.basicConfig(level=logging.INFO, format="%(name)s %(levelname)s: %(message)s")

    scenarios = ALL_SCENARIOS
    if args.scenario:
        scenarios = [ALL_SCENARIOS[args.scenario - 1]]

    if args.dry_run:
        for i, s in enumerate(scenarios, 1):
            print(f"\nScenario {i}: {s.name}")
            print(f"  Instruction    : {s.instruction}")
            print(f"  Rows           : {len(s.df)}")
            print(f"  Ground truth   : {len(s.ground_truth_ids)} positives")
            print(f"  Hard negatives : {len(s.hard_negative_ids)}")
            print(f"  Borderline     : {len(s.borderline_ids)}")
            print(f"  Neutral        : {len(s.neutral_ids)}")
            t = s.targets
            print(f"  Targets        : F1>={t.min_f1}, Recall>={t.min_recall}, "
                  f"FP<={t.max_fp_rate}, Latency<={t.max_latency_sec}s")
        return 0

    try:
        orchestrator = setup_azure()
    except Exception as e:
        print(f"\nSetup FAILED: {e}", file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 1

    print("=" * 60)
    print("  SemFilter Benchmark")
    print("=" * 60)

    results: List[ScenarioResult] = []
    overall_pass = True

    for scenario in scenarios:
        try:
            result = run_scenario(orchestrator, scenario)
            results.append(result)
            print(result.report())

            checks = result.check_targets()
            if not all(passed for passed, _ in checks.values()):
                overall_pass = False

        except Exception as e:
            print(f"\n  Scenario '{scenario.name}' FAILED: {e}", file=sys.stderr)
            import traceback
            traceback.print_exc()
            overall_pass = False

    # Summary
    print("\n" + "=" * 60)
    if overall_pass:
        print("  OVERALL: ALL SCENARIOS PASSED")
    else:
        print("  OVERALL: SOME SCENARIOS FAILED")
    print("=" * 60)

    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
