"""Pokreće DQN faze 0–5 redom i sastavlja zbirnu tabelu.

Preskače eksperiment ako već postoji diagnostics.json (resume).
Na kraju prepisuje results/DQN/ablation_summary.csv iz sačuvanih runova.

    python run_dqn_phases.py
    python run_dqn_phases.py --phases 1,5
    python run_dqn_phases.py --force
    python run_dqn_phases.py --rebuild   # CSV iz svih experiments/ foldera
                                         # (npr. posle treninga iz pipeline.ipynb)
"""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
import traceback
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

for stream in (sys.stdout, sys.stderr):
    try:
        stream.reconfigure(encoding="utf-8")
    except (AttributeError, ValueError):
        pass

from src.dqn_experiment import FAZE, pokreni_dqn_eksperiment, preseti

RESULTS = ROOT / "results"
SUMMARY_CSV = RESULTS / "DQN" / "ablation_summary.csv"
TABLE_CSV = RESULTS / "DQN" / "phases_table.csv"
LOG_PATH = RESULTS / "DQN" / "phases_run.log"

SUMMARY_COLS = [
    "phase",
    "name",
    "seed",
    "best_episode",
    "stopped_early",
    "train_sharpe",
    "val_sharpe",
    "test_sharpe",
    "test_return",
    "test_num_trades",
    "mean_q_gap",
    "frac_long",
    "frac_short",
    "frac_flat",
    "reward_type",
    "window",
    "n_actions",
]


def log(msg: str) -> None:
    line = msg
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(LOG_PATH, "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def experiment_dir(name: str, seed: int) -> Path:
    return RESULTS / "DQN" / "experiments" / f"{name}_seed{seed}"


def already_done(name: str, seed: int) -> bool:
    return (experiment_dir(name, seed) / "diagnostics.json").exists()


def name_to_phase(name: str) -> str:
    for phase, names in FAZE.items():
        if name in names:
            return phase
    return ""


def row_from_run(name: str, seed: int) -> dict | None:
    d = experiment_dir(name, seed)
    diag_path = d / "diagnostics.json"
    cfg_path = d / "run_config.json"
    if not diag_path.exists():
        return None
    diag = json.loads(diag_path.read_text(encoding="utf-8"))
    cfg = json.loads(cfg_path.read_text(encoding="utf-8")) if cfg_path.exists() else {}
    test = diag.get("test", {})
    train = diag.get("train", {})
    val = diag.get("val", {})
    return {
        "phase": name_to_phase(name),
        "name": name,
        "seed": seed,
        "best_episode": diag.get("best_episode", ""),
        "stopped_early": diag.get("stopped_early", ""),
        "train_sharpe": train.get("yearly_annualized_sharpe", ""),
        "val_sharpe": val.get("yearly_annualized_sharpe", ""),
        "test_sharpe": test.get("yearly_annualized_sharpe", ""),
        "test_return": test.get("total_return", ""),
        "test_num_trades": test.get("num_trades", ""),
        "mean_q_gap": test.get("mean_q_gap", ""),
        "frac_long": test.get("frac_long", ""),
        "frac_short": test.get("frac_short", ""),
        "frac_flat": test.get("frac_flat", ""),
        "reward_type": cfg.get("reward_type", ""),
        "window": cfg.get("window", ""),
        "n_actions": cfg.get("n_actions", ""),
    }


def iter_completed_runs() -> list[tuple[str, int]]:
    """Svi završeni runovi iz results/DQN/experiments/{name}_seed{seed}/."""
    root = RESULTS / "DQN" / "experiments"
    if not root.exists():
        return []
    found: list[tuple[str, int]] = []
    for path in sorted(root.iterdir()):
        if not path.is_dir() or not (path / "diagnostics.json").exists():
            continue
        if "_seed" not in path.name:
            continue
        name, _, seed_s = path.name.rpartition("_seed")
        if not name or not seed_s.isdigit():
            continue
        found.append((name, int(seed_s)))
    return found


def rebuild_tables(catalog_names: list[str] | None = None, seed: int | None = None) -> list[dict]:
    """Skupa diagnostics.json u CSV. Ako seed/names nisu zadati, uzima sve foldere."""
    if catalog_names is None or seed is None:
        pairs = iter_completed_runs()
        order = {name: i for i, name in enumerate(n for names in FAZE.values() for n in names)}
        pairs.sort(key=lambda p: (order.get(p[0], 10_000), p[0], p[1]))
    else:
        pairs = [(name, seed) for name in catalog_names]

    rows = []
    for name, run_seed in pairs:
        row = row_from_run(name, run_seed)
        if row is not None:
            rows.append(row)

    SUMMARY_CSV.parent.mkdir(parents=True, exist_ok=True)
    for path in (SUMMARY_CSV, TABLE_CSV):
        with open(path, "w", newline="", encoding="utf-8") as fh:
            writer = csv.DictWriter(fh, fieldnames=SUMMARY_COLS)
            writer.writeheader()
            writer.writerows(rows)
    return rows


def format_table(rows: list[dict]) -> str:
    lines = []
    hdr = (
        f"{'faza':<5} {'ime':<22} {'seed':>5} {'ep':>4} {'train':>8} {'val':>8} "
        f"{'testS':>8} {'ret':>8} {'trd':>5} {'qgap':>8}"
    )
    lines.append(hdr)
    lines.append("-" * len(hdr))
    current_phase = None
    for r in rows:
        if r["phase"] != current_phase:
            current_phase = r["phase"]
            lines.append("")
        def fnum(key, nd=3):
            try:
                return f"{float(r[key]):.{nd}f}"
            except (TypeError, ValueError):
                return str(r[key])

        lines.append(
            f"{str(r['phase']):<5} {r['name']:<22} {str(r['seed']):>5} {str(r['best_episode']):>4} "
            f"{fnum('train_sharpe'):>8} {fnum('val_sharpe'):>8} {fnum('test_sharpe'):>8} "
            f"{fnum('test_return'):>8} {str(int(float(r['test_num_trades'])) if r['test_num_trades'] != '' else ''):>5} "
            f"{fnum('mean_q_gap', 4):>8}"
        )
    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--phases", default="0,1,2,3,4,5", help="npr. 0,1,5")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--force", action="store_true", help="ponovo treniraj i ako postoji diagnostics.json")
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="ne trenira: skupi sve experiments/*_seed* u ablation_summary.csv",
    )
    args = parser.parse_args()

    if args.rebuild:
        rows = rebuild_tables()
        table = format_table(rows)
        table_path = RESULTS / "DQN" / "phases_table.txt"
        table_path.write_text(table + "\n", encoding="utf-8")
        log(f"Rebuild: {len(rows)} runova iz experiments/")
        log("\n" + table)
        log(f"CSV: {SUMMARY_CSV}\nTXT: {table_path}")
        return 0

    phases = [p.strip() for p in args.phases.split(",") if p.strip()]
    catalog = preseti()
    seed = args.seed

    planned: list[tuple[str, str]] = []
    for phase in phases:
        if phase not in FAZE:
            raise SystemExit(f"Nepoznata faza {phase}. Dozvoljeno: {list(FAZE)}")
        for name in FAZE[phase]:
            planned.append((phase, name))

    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    log(f"\n===== DQN faze {phases}  seed={seed}  n={len(planned)} =====")
    t0 = time.time()
    ok, skipped, failed = 0, 0, 0

    for i, (phase, name) in enumerate(planned, start=1):
        tag = f"[{i}/{len(planned)}] faza {phase}  {name}"
        if already_done(name, seed) and not args.force:
            log(f"{tag}  SKIP (već postoji)")
            skipped += 1
            continue
        log(f"{tag}  START")
        t_ep = time.time()
        try:
            cfg = replace(catalog[name], seed=seed)
            pokreni_dqn_eksperiment(cfg, RESULTS, verbose=True)
            elapsed = time.time() - t_ep
            log(f"{tag}  OK  ({elapsed/60:.1f} min)")
            ok += 1
        except Exception:
            failed += 1
            log(f"{tag}  FAIL\n{traceback.format_exc()}")

        rebuild_tables()

    rows = rebuild_tables()
    table = format_table(rows)
    table_path = RESULTS / "DQN" / "phases_table.txt"
    table_path.write_text(table + "\n", encoding="utf-8")

    elapsed = time.time() - t0
    log("\n" + table)
    log(
        f"\nFAZE ZAVRSENE  ok={ok} skip={skipped} fail={failed}  "
        f"ukupno {elapsed/60:.1f} min\n"
        f"CSV: {TABLE_CSV}\nTXT: {table_path}"
    )
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
