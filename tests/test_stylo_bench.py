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
        self.assertIn(data["version"], ("0.3.0", "0.4.0", "0.5.0", "0.6.0", "0.7.0"))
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
        self.assertIn(data["version"], ("0.4.0", "0.5.0", "0.6.0", "0.7.0"))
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
        self.assertIn(data["version"], ("0.5.0", "0.6.0", "0.7.0"))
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
        self.assertIn(data["version"], ("0.6.0", "0.7.0"))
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

    def test_v07_gpu_neural_helpers(self) -> None:
        import tempfile

        from stylo_bench.gpu_neural import (
            build_v07_payload,
            compute_chunk_ranges,
            load_checkpoint,
            make_fold_seed,
            mask_person_entities,
            merge_v07_into_benchmark,
            resolve_layer_indices,
            save_checkpoint_atomic,
            stratified_kfold_indices,
            summarize_delta_nll_curve,
        )

        # 1. Longest-first masking keeps core style markers intact and avoids ordinary nouns.
        raw = "贾宝玉笑道：林黛玉和晴雯怎么已经走了？桂花与珍珠还在。"
        masked, count = mask_person_entities(raw)
        self.assertEqual(count, 3)
        self.assertEqual(masked, "<PERSON>笑道：<PERSON>和<PERSON>怎么已经走了？桂花与珍珠还在。")

        # 2. Full-sequence chunking covers start and end and respects max_chunks.
        self.assertEqual(compute_chunk_ranges(500, max_len=1024), [(0, 500)])
        chunks = compute_chunk_ranges(5000, max_len=1024, max_chunks=4)
        self.assertEqual(len(chunks), 4)
        self.assertEqual(chunks[0][0], 0)
        self.assertEqual(chunks[-1][1], 5000)

        # 3. Fold/arm seeds are deterministic and distinct across folds and arms.
        s0_pre = make_fold_seed(42, 0, "raw_pre")
        self.assertEqual(s0_pre, make_fold_seed(42, 0, "raw_pre"))
        self.assertNotEqual(s0_pre, make_fold_seed(42, 0, "raw_post"))
        self.assertNotEqual(s0_pre, make_fold_seed(42, 1, "raw_pre"))

        # 4. Stratified 5-fold partitions 80/40 cleanly with zero overlap.
        y = [0] * 80 + [1] * 40
        splits = stratified_kfold_indices(y, n_splits=5, seed=42)
        seen_val = []
        for tr, va in splits:
            self.assertEqual(set(tr) & set(va), set())
            self.assertEqual(sum(y[i] == 1 for i in va), 8)
            seen_val.extend(va)
        self.assertEqual(sorted(seen_val), list(range(120)))

        # 5. Layer filtering handles 28-layer models cleanly.
        self.assertEqual(resolve_layer_indices(28), [4, 8, 12, 16, 20, 24, 28])
        self.assertEqual(resolve_layer_indices(12), [4, 8, 12])

        # 6. Atomic checkpoint, payload schema, and isolated benchmark merge.
        delta = [-0.2] * 80 + [0.3] * 40
        delta[66] = 0.25
        summary = summarize_delta_nll_curve(delta, split=80)
        self.assertAlmostEqual(summary["accuracy"], 119 / 120, places=4)
        self.assertGreater(summary["ch67_z"], 2.0)

        payload = build_v07_payload(
            model_id="Qwen/Qwen2.5-7B",
            layer_sweep=[{"layer": 16, "cv_accuracy": 0.95, "roc_auc": 0.98}],
            qlora_nll_curve=summary,
            masked_person_nll_curve=summary,
            ch67_liezang_vs_chengyi_nll={"raw": {}, "masked": {}},
        )
        self.assertEqual(payload["best_probe_layer"], 16)
        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ckpt.json"
            save_checkpoint_atomic(ckpt, {"raw": {"fold_0": {"ok": True}}})
            self.assertTrue(load_checkpoint(ckpt)["raw"]["fold_0"]["ok"])
            bm_out = Path(tmp) / "bm.json"
            merged = merge_v07_into_benchmark(REPO_ROOT / "results/benchmark_results.json", payload, out_path=bm_out)
            self.assertEqual(merged["version"], "0.7.0")
            self.assertIn("v07_gpu_neural", merged["hongloumeng"])

    def test_v07_gpu_neural_forensics(self) -> None:
        data = json.loads((REPO_ROOT / "results/benchmark_results.json").read_text(encoding="utf-8"))
        self.assertEqual(data["version"], "0.7.0")
        v7 = data["hongloumeng"]["v07_gpu_neural"]
        # 1. Multi-layer frozen probe sweep (raw + <PERSON>-masked)
        self.assertEqual(len(v7["layer_sweep"]), 7)
        self.assertEqual(len(v7["masked_layer_sweep"]), 7)
        self.assertGreaterEqual(v7["best_probe_accuracy"], 0.98)
        # 2. 5-fold leak-free QLoRA ΔNLL (raw + <PERSON>-masked)
        ql_raw = v7["qlora_nll_curve"]
        ql_msk = v7["masked_person_nll_curve"]
        self.assertEqual(len(ql_raw["delta_nll_120"]), 120)
        self.assertEqual(len(ql_msk["delta_nll_120"]), 120)
        self.assertGreaterEqual(ql_raw["accuracy"], 0.98)
        self.assertGreaterEqual(ql_msk["accuracy"], 0.97)
        self.assertGreater(ql_raw["ch67_delta_nll"], 0.0)
        self.assertGreater(ql_msk["ch67_delta_nll"], 0.0)
        self.assertLess(ql_raw["ch80_delta_nll"], 0.0)
        self.assertGreater(ql_raw["ch81_delta_nll"], 0.0)
        # 3. Ch.67 triple-manuscript held-out NLL showdown
        c67_raw = v7["ch67_liezang_vs_chengyi_nll"]["raw"]
        self.assertEqual(set(c67_raw.keys()), {"chengyi", "liezang", "wiki_chenggao"})
        for k in ("chengyi", "liezang", "wiki_chenggao"):
            self.assertGreater(c67_raw[k]["delta_nll"], 0.0)
        # 4. Cross-lingual benchmarks (Federalist + Henry VIII)
        h8 = v7["cross_lingual"]["henry_viii"]
        self.assertEqual(h8["total_segments"], 17)
        self.assertGreaterEqual(h8["loo_correct"], 15)
        self.assertTrue(h8["act3_scene2_handover"]["III.ii-a_correct"])
        self.assertTrue(h8["act3_scene2_handover"]["III.ii-b_correct"])
        # 5. Deep statistical & confound audit (NLL_base residual still breaks at Ch.80)
        sa = v7["statistical_audit"]
        nb = sa["nll_base_confound"]
        self.assertEqual(nb["nll_base_changepoint"]["primary_breakpoint"], 54)
        self.assertEqual(nb["residual_changepoint"]["primary_breakpoint"], 80)
        self.assertGreaterEqual(nb["residual_roc_auc"], 0.88)
        self.assertEqual(sa["changepoints"]["gpu_qlora_raw"]["primary_breakpoint"], 80)
        self.assertEqual(sa["changepoints"]["gpu_qlora_masked"]["primary_breakpoint"], 80)
        # 6. Deep GPU audit artifacts present
        da = v7["deep_audit"]
        self.assertEqual(len(da["shortcut_ablations"]), 6)
        self.assertEqual(da["qlora_prototypes"]["balanced_32v32_seed42"]["acc"], 1.0)
        # 7. Cross-family replication on Meta-Llama-3.1-8B (zero Ch.54 memorization cliff)
        cf = sa["cross_family_llama31"]
        self.assertEqual(cf["changepoints"]["llama_qlora_raw"]["pelt_breakpoints"], [80])
        self.assertEqual(cf["changepoints"]["llama_qlora_masked"]["pelt_breakpoints"], [80])
        self.assertLess(cf["changepoints"]["llama_nll_base"]["bayesian_log10_bf10"], 0.0)
        self.assertGreaterEqual(cf["models"]["llama_qlora_raw"]["accuracy_natural"], 0.99)
        self.assertGreaterEqual(cf["models"]["llama_qlora_masked"]["accuracy_natural"], 0.99)
        self.assertGreater(cf["agreement_with_qwen"]["raw_pearson"], 0.85)
        self.assertLess(cf["ch67_z_relative_to_pre80"]["liezang"], cf["ch67_z_relative_to_pre80"]["wiki_chenggao"])
        self.assertLess(cf["ch67_z_relative_to_pre80"]["wiki_chenggao"], cf["ch67_z_relative_to_pre80"]["chengyi"])


if __name__ == "__main__":
    unittest.main()
