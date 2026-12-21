"""Command-line entry point for stylo-bench."""

from __future__ import annotations

import argparse
from pathlib import Path

from .benchmark import run_all


def main() -> None:
    parser = argparse.ArgumentParser(
        prog="stylo-bench",
        description="Forensic computational stylometry benchmark (Federalist Papers + Dream of the Red Chamber).",
    )
    parser.add_argument(
        "--root",
        type=Path,
        default=Path.cwd(),
        help="Repository root containing data/raw and results/ (default: current directory).",
    )
    parser.add_argument(
        "--fetch",
        action="store_true",
        help="Download Project Gutenberg #1404 and #24264 if not cached locally.",
    )
    args = parser.parse_args()
    res = run_all(args.root, fetch=args.fetch)

    fed = res["federalist"]
    hlm = res["hongloumeng"]
    print("=== stylo-bench Summary ===")
    print(f"Federalist Papers: {fed['n_essays']} essays parsed.")
    for row in fed["ablation"]:
        if row["metric"] == "cosine":
            print(
                f"  [Cosine | {row['feature_set']}] "
                f"LOO(H/M)={row['loo_hm_acc']*100:.1f}%, "
                f"Disputed={row['disputed_correct']}/{row['disputed_total']} "
                f"(misclassified: {row['disputed_misclassified']})"
            )

    print(f"\nDream of the Red Chamber: {hlm['n_chapters']} chapters ({hlm['total_chars']:,} CJK chars).")
    for vname, cpd in hlm["changepoint_summary"].items():
        print(
            f"  [{vname}] Primary break=Ch.{cpd['primary_breakpoint']} "
            f"(gain={cpd['variance_gain']:.3f}, p={cpd['permutation_p_value']:.4f}), "
            f"SW-w8 peak=Ch.{cpd['sliding_window_w8_peak']}, PELT={cpd['pelt_breakpoints']}"
        )
    print("\nTop 5 Anomalous Chapters inside Ch. 1-80 (Post-80 lean):")
    for c in hlm["part1_top_anomalies"][:5]:
        print(
            f"  Ch.{c['chapter']:2d} ({c['title']}): "
            f"affinity={c['fw_cosine_affinity']:+.4f} (z={c['post80_lean_z']:+.2f})"
        )


if __name__ == "__main__":
    main()
