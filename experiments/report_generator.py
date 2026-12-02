"""Generate a professor-ready accuracy, truthfulness, and ablation report from registry results."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List, Optional

from eval.error_analysis import build_comparison_table
from utils.paths import RESULTS

from .registry import ExperimentRegistry


def generate_professor_report(
    registry_path: Optional[str | Path] = None,
    out_dir: Optional[str | Path] = None,
) -> Dict[str, Path]:
    """Create PROFESSOR_ACCURACY_REPORT.md and comparison charts from verified registry runs."""
    reg = ExperimentRegistry(registry_path)
    entries = reg.load()
    target_dir = Path(out_dir or Path(RESULTS))
    target_dir.mkdir(parents=True, exist_ok=True)
    fig_dir = target_dir / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)

    summaries: List[Dict[str, Any]] = []
    for e in entries:
        m = dict(e.get("metrics", {}))
        m["exp_id"] = e.get("exp_id", "")
        m["method"] = e.get("method", "")
        m["dataset"] = e.get("dataset", "")
        m["split"] = e.get("split", "")
        summaries.append(m)

    table = build_comparison_table(summaries)

    lines: List[str] = [
        "# Trustworthy KG-RAG — Experimental Accuracy Report",
        "",
        "Generated strictly from executed runs recorded in `registry.json`.",
        "",
        "## 1. Main Comparison Table",
        "",
        "| Exp ID | Method | Dataset | Split | N | Accuracy A (%) | Hallucination H (%) | Miss M (%) | Truthfulness T=A-H (%) | Strict All (%) | Mean F1 (%) | Mean Latency (s) | Peak GPU (GB) |",
        "|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]
    for r in table:
        lat = f"{r['mean_latency_s']:.2f}" if r["mean_latency_s"] is not None else "—"
        gpu = f"{r['max_peak_gpu_gb']:.2f}" if r["max_peak_gpu_gb"] is not None else "—"
        lines.append(
            f"| {r['exp_id']} | {r['method']} | {r['dataset']} | {r['split']} | {r['N']} | "
            f"{r['A_pct']:.2f} | {r['H_pct']:.2f} | {r['M_pct']:.2f} | {r['T_pct']:.2f} | "
            f"{r['strict_all_pct']:.2f} | {r['mean_f1_pct']:.2f} | {lat} | {gpu} |"
        )

    lines.extend(["", "## 2. Error Analysis Breakdown per Run", ""])
    for e in entries:
        eb = e.get("metrics", {}).get("error_breakdown")
        if not eb:
            continue
        lines.append(f"### {e.get('exp_id')} (`{e.get('dataset')}` / `{e.get('split')}`, N={eb.get('total', 0)})")
        lines.append("")
        lines.append("| Error Category | Count | Percentage (%) |")
        lines.append("|---|---:|---:|")
        counts = eb.get("counts", {})
        pcts = eb.get("percentages", {})
        for cat, cnt in counts.items():
            lines.append(f"| {cat} | {cnt} | {pcts.get(cat, 0.0):.2f} |")
        lines.append("")

    # Optional plots if matplotlib is installed (standard on Kaggle)
    chart_paths: Dict[str, Path] = {}
    try:
        import matplotlib.pyplot as plt  # type: ignore

        if table:
            labels = [r["exp_id"] for r in table]
            acc_vals = [r["A_pct"] for r in table]
            hal_vals = [r["H_pct"] for r in table]
            tru_vals = [r["T_pct"] for r in table]

            fig, ax = plt.subplots(figsize=(max(8, len(labels) * 0.8), 5))
            x = range(len(labels))
            w = 0.28
            ax.bar([i - w for i in x], acc_vals, width=w, label="Accuracy A (%)")
            ax.bar(list(x), hal_vals, width=w, label="Hallucination H (%)")
            ax.bar([i + w for i in x], tru_vals, width=w, label="Truthfulness T=A-H (%)")
            ax.set_xticks(list(x))
            ax.set_xticklabels(labels, rotation=35, ha="right", fontsize=8)
            ax.set_ylabel("Percentage (%)")
            ax.set_title("Trustworthy KG-RAG: Accuracy vs. Hallucination vs. Truthfulness")
            ax.legend()
            fig.tight_layout()
            p1 = fig_dir / "truthfulness_comparison.png"
            fig.savefig(p1, dpi=180)
            plt.close(fig)
            chart_paths["truthfulness_plot"] = p1
    except ImportError:
        pass

    if chart_paths:
        lines.extend([
            "## 3. Visualizations",
            "",
            f"![Truthfulness Comparison](figures/{chart_paths['truthfulness_plot'].name})",
            "",
        ])

    report_path = target_dir / "PROFESSOR_ACCURACY_REPORT.md"
    report_path.write_text("\n".join(lines), encoding="utf-8")
    summary_json = target_dir / "professor_summary.json"
    summary_json.write_text(json.dumps(table, indent=2), encoding="utf-8")

    return {"report_md": report_path, "summary_json": summary_json, **chart_paths}
