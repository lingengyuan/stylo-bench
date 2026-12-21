"""Self-check test suite for stylo-bench v0.3.0."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

import numpy as np

from stylo_bench.corpora import (
    federalist_ground_truth,
    load_federalist,
    load_hongloumeng,
    load_hongloumeng_chengyi,
    load_hongloumeng_simplified,
)
from stylo_bench.delta import burrows_delta, cosine_delta, quadratic_delta

REPO_ROOT = Path(__file__).resolve().parent.parent


class TestStyloBench(unittest.TestCase):
    def test_delta_math_invariants(self) -> None:
        a = np.array([1.0, -0.5, 2.0, 0.3])
        b = np.array([-0.5, 1.2, 0.1, -1.0])
        self.assertAlmostEqual(burrows_delta(a, a), 0.0, places=9)
        self.assertAlmostEqual(cosine_delta(a, a), 0.0, places=9)
        self.assertAlmostEqual(quadratic_delta(a, a), 0.0, places=9)
        self.assertAlmostEqual(burrows_delta(a, b), burrows_delta(b, a), places=9)
        self.assertAlmostEqual(cosine_delta(a, b), cosine_delta(b, a), places=9)
        self.assertGreaterEqual(cosine_delta(a, b), 0.0)
        self.assertLessEqual(cosine_delta(a, b), 2.0)

    def test_federalist_ground_truth_partition(self) -> None:
        gt = federalist_ground_truth()
        self.assertEqual(len(gt), 85)
        self.assertEqual(sum(1 for v in gt.values() if v["author"] == "Hamilton"), 51)
        self.assertEqual(sum(1 for v in gt.values() if v["author"] == "Madison"), 14)
        self.assertEqual(sum(1 for v in gt.values() if v["author"] == "Jay"), 5)
        self.assertEqual(sum(1 for v in gt.values() if v["author"] == "Joint"), 3)
        self.assertEqual(sum(1 for v in gt.values() if v["author"] == "Disputed"), 12)

    def test_corpora_parsing_integrity(self) -> None:
        fed = load_federalist(REPO_ROOT / "data/raw/pg1404_federalist.txt")
        self.assertEqual(len(fed), 85)
        hlm = load_hongloumeng(REPO_ROOT / "data/raw/pg24264_hongloumeng.txt")
        self.assertEqual(len(hlm), 120)
        simp = load_hongloumeng_simplified(REPO_ROOT / "data/raw/hlm_simplified.txt")
        self.assertEqual(len(simp), 120)
        cy = load_hongloumeng_chengyi(REPO_ROOT / "data/raw/hlm_edition3.txt")
        self.assertEqual(len(cy), 120)

    def test_v03_five_forensic_modules(self) -> None:
        data = json.loads((REPO_ROOT / "results/benchmark_results.json").read_text(encoding="utf-8"))
        self.assertIn(data["version"], ("0.3.0", "0.4.0", "0.5.0", "0.6.0"))
        adv = data["hongloumeng"]["v03_advanced"]

        # 1. Prose-Only control still nails Ch. 80
        self.assertEqual(adv["prose_vs_verse"]["prose_only_primary_breakpoint"], 80)
        self.assertGreater(adv["prose_vs_verse"]["prose_only_ch67_z"], 2.5)

        # 2. Rolling stylometry produced > 1000 slices
        self.assertGreater(adv["rolling_stylometry"]["n_windows"], 1000)

        # 3. Character-level trigram LM achieves >= 90% LOO and breaks at Ch. 80
        self.assertGreaterEqual(adv["lm_entropy"]["loo_accuracy"], 0.90)
        self.assertEqual(adv["lm_entropy"]["primary_breakpoint"], 80)

        # 4. Impostors test sharply separates Ch. 64/80 from Ch. 67/81
        imp = adv["external_controls"]["impostors_verification"]
        self.assertGreater(imp["ch64_vs_cao_given_all"], 0.85)
        self.assertLess(imp["ch67_vs_cao_given_all"], 0.15)
        self.assertGreater(imp["ch80_vs_cao_given_all"], 0.85)
        self.assertLess(imp["ch81_vs_cao_given_all"], 0.15)

        # 5. All 3 editions agree on Ch. 80 breakpoint & high correlation
        te = adv["three_edition_control"]
        self.assertEqual(len(te["editions"]), 3)
        for info in te["editions"].values():
            self.assertEqual(info["primary_breakpoint"], 80)



    def test_v04_extreme_forensic_modules(self):
        res_path = Path(__file__).resolve().parents[1] / "results" / "benchmark_results.json"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertIn(data["version"], ("0.4.0", "0.5.0", "0.6.0"))
        v4 = data["hongloumeng"]["v04_extreme"]
        dn = v4["dialogue_vs_narration"]["layers"]
        self.assertEqual(dn["narration_only"]["primary_breakpoint"], 80)
        self.assertEqual(dn["dialogue_only"]["primary_breakpoint"], 80)
        ko = v4["adversarial_stress"]["feature_knockout"]
        self.assertTrue(all(step["primary_breakpoint"] == 80 for step in ko))
        ncd = v4["ncd_compression"]
        self.assertEqual(ncd["primary_breakpoint"], 80)
        self.assertGreaterEqual(ncd["loo_accuracy"], 0.90)
        bcn = v4["bootstrap_consensus_network"]
        self.assertGreaterEqual(bcn["unsupervised_agreement"], 0.95)
        self.assertGreaterEqual(bcn["ch67_p2_affinity"], 0.90)
        h8 = data["henry_viii"]
        self.assertEqual(h8["total_segments"], 17)
        self.assertTrue(h8["act3_scene2_handover"]["III.ii-a_correct"])
        self.assertTrue(h8["act3_scene2_handover"]["III.ii-b_correct"])



    def test_v05_frontier_modules(self):
        res_path = Path(__file__).resolve().parents[1] / "results" / "benchmark_results.json"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertIn(data["version"], ("0.5.0", "0.6.0"))
        v5 = data["hongloumeng"]["v05_frontier"]
        # 1. Bayesian CPD posterior
        self.assertEqual(v5["bayesian_cpd"]["fw92"]["map_breakpoint"], 80)
        self.assertGreaterEqual(v5["bayesian_cpd"]["fw92"]["p_ch80"], 0.99)
        self.assertEqual(v5["bayesian_cpd"]["lzma_ncd"]["map_breakpoint"], 80)
        self.assertGreaterEqual(v5["bayesian_cpd"]["lzma_ncd"]["p_ch80"], 0.99)
        # 2. Char 1-5 gram TF-IDF Linear SVM
        svm = v5["char_ngram_svm"]
        self.assertGreaterEqual(svm["hlm_10fold_cv_accuracy"], 0.95)
        self.assertEqual(svm["federalist_disputed_madison_count"], 12)
        # 3. PAN Open-Set Verification
        pan = v5["pan_open_set"]
        self.assertGreaterEqual(pan["roc_auc"], 0.90)
        self.assertGreaterEqual(pan["c_at_1"], 0.80)
        self.assertLess(pan["heldout_p1_vs_p2_verdict"]["mean_same_author_prob_p1_vs_p2"], 0.50)
        # 4. Client live model
        cm = v5["client_live_model"]
        self.assertEqual(len(cm["centroids"]), 4)
        self.assertGreaterEqual(cm["feature_count"], 200)



    def test_v06_zhiyan_editing_vs_authorship(self):
        res_path = Path(__file__).resolve().parents[1] / "results" / "benchmark_results.json"
        data = json.loads(res_path.read_text(encoding="utf-8"))
        self.assertEqual(data["version"], "0.6.0")
        zy = data["hongloumeng"]["v06_zhiyan"]
        self.assertGreater(zy["total_main_chars"], 450000)
        self.assertGreater(zy["total_comment_blocks"], 3000)
        ys = zy["editing_vs_authorship_yardstick"]
        # Editing distance must be an order of magnitude smaller than authorship distance
        self.assertLess(ys["edit_to_authorship_ratio"], 0.10)
        # Ch.67 must be #1 most edited chapter
        self.assertEqual(zy["top_edited_chapters"][0]["chapter"], 67)
        # Both Liezang and Cheng-Yi Ch.67 deviate > +2.0 SD
        sd = zy["ch67_dual_manuscript_showdown"]
        self.assertGreater(sd["ch67_liezang_z"], 2.0)
        self.assertGreater(sd["ch67_chengyi_z"], sd["ch67_liezang_z"])


if __name__ == "__main__":
    unittest.main()
