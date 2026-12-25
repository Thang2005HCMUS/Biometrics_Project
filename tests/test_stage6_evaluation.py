import contextlib
import copy
import io
import json
import os
import tempfile
import unittest
import numpy as np

from main import build_pipeline_from_config, load_config
from src.data.protocol import CtrSVDDRecord, load_protocol

from src.stage6_evaluation import (
    DefaultSpoofingMetrics,
    EERMinDCFMetrics,
    SpoofingMetrics,
    compute_det_curve,
    compute_eer,
    compute_eer_by_attack,
    compute_far_frr,
    compute_mindcf,
    compute_roc_curve,
    compute_tar_at_far,
    create_metrics,
    normal_deviate,
    select_threshold_at_far,
)
from src.stage6_evaluation.evaluate import (
    LabelRecord,
    align_scores_and_labels,
    evaluate_score_file,
    filter_protocol,
    format_report,
    load_ctrsvdd_labels,
    load_score_file,
    main as evaluate_cli_main,
    merge_scores_and_labels,
)


class TestSpoofingMetrics(unittest.TestCase):
    """Unit tests cho Stage 6: SpoofingMetrics, EERMinDCFMetrics và các độ đo sinh trắc."""

    def test_factory_and_inheritance(self) -> None:
        default_metrics = create_metrics("default")
        self.assertIsInstance(default_metrics, SpoofingMetrics)
        self.assertIsInstance(default_metrics, DefaultSpoofingMetrics)

        real_metrics = create_metrics("eer_mindcf", prior=0.5, cost_fn=1.0)
        self.assertIsInstance(real_metrics, SpoofingMetrics)
        self.assertIsInstance(real_metrics, EERMinDCFMetrics)

        with self.assertRaises(ValueError):
            create_metrics("unknown_kind")

    def test_evaluate_returns_floats(self) -> None:
        for kind in ("default", "eer_mindcf"):
            metrics = create_metrics(kind)
            pos = np.ones((5,), dtype=np.float32)
            neg = np.zeros((7,), dtype=np.float32)
            eer, mindcf = metrics.evaluate(pos, neg)
            self.assertIsInstance(eer, float)
            self.assertIsInstance(mindcf, float)

    def test_perfect_and_inverted_separation(self) -> None:
        pos = np.array([2.0, 3.0, 4.0, 5.0], dtype=np.float64)
        neg = np.array([-4.0, -3.0, -2.0, -1.0], dtype=np.float64)

        eer, thr = compute_eer(pos, neg, return_threshold=True)
        mindcf = compute_mindcf(pos, neg, prior=0.5, cost_fn=1.0)
        self.assertAlmostEqual(eer, 0.0, places=6)
        self.assertAlmostEqual(mindcf, 0.0, places=6)
        far, frr = compute_far_frr(pos, neg, thr)
        self.assertAlmostEqual(far, 0.0, places=6)
        self.assertAlmostEqual(frr, 0.0, places=6)

        # Đảo ngược chiều điểm (bona fide thấp hơn spoof) -> EER = 1.0
        eer_inv = compute_eer(neg, pos)
        self.assertAlmostEqual(eer_inv, 1.0, places=6)

    def test_roc_and_eer_match_drop_intermediate_golden_vector(self) -> None:
        """Kiểm chứng `drop_intermediate=True` khớp `sklearn.metrics.roc_curve` trên vector cố định."""
        # Thứ tự điểm giảm dần [P, P, N, N, N, P, P, P, N, N] có đoạn thẳng hàng trên ROC;
        # `drop_intermediate=True` (lọc trước khi chèn (0,0)) giữ đúng 6 đỉnh góc giống sklearn.
        pos = np.array([10.0, 9.0, 5.0, 4.0, 3.0], dtype=np.float64)
        neg = np.array([8.0, 7.0, 6.0, 2.0, 1.0], dtype=np.float64)
        y_true = np.array([1, 1, 1, 1, 1, 0, 0, 0, 0, 0], dtype=np.int64)
        y_score = np.concatenate([pos, neg])

        fpr_drop, tpr_drop, _ = compute_roc_curve(y_true, y_score, drop_intermediate=True)
        fpr_full, tpr_full, _ = compute_roc_curve(y_true, y_score, drop_intermediate=False)

        self.assertLess(fpr_drop.size, fpr_full.size)
        np.testing.assert_allclose(fpr_drop, [0.0, 0.0, 0.0, 0.6, 0.6, 1.0])
        np.testing.assert_allclose(tpr_drop, [0.0, 0.2, 0.4, 0.4, 1.0, 1.0])

        # Vector [P, N, N, N, N, N, N, P, P]: full ROC có điểm (4/6, 2/3) -> EER=2/3,
        # còn drop_intermediate=True bỏ các điểm ngang trung gian -> EER=5/6.
        pos2 = np.array([10.0, 2.0, 1.0], dtype=np.float64)
        neg2 = np.array([9.0, 8.0, 7.0, 6.0, 5.0, 4.0], dtype=np.float64)
        eer_drop = compute_eer(pos2, neg2, drop_intermediate=True)
        eer_full = compute_eer(pos2, neg2, drop_intermediate=False)
        self.assertAlmostEqual(eer_drop, 5.0 / 6.0, places=12)
        self.assertAlmostEqual(eer_full, 2.0 / 3.0, places=12)

        self.assertAlmostEqual(compute_eer(pos2, neg2), 5.0 / 6.0, places=12)
        metrics = create_metrics("eer_mindcf")
        self.assertAlmostEqual(metrics.compute_eer(pos2, neg2), 5.0 / 6.0, places=12)

    def test_random_overlapping_scores_seed42(self) -> None:
        rng = np.random.default_rng(42)
        pos = rng.normal(loc=0.0, scale=1.0, size=2000)
        neg = rng.normal(loc=0.0, scale=1.0, size=2000)
        eer = compute_eer(pos, neg)
        self.assertGreater(eer, 0.45)
        self.assertLess(eer, 0.55)

        pos_good = rng.normal(loc=2.5, scale=1.0, size=2000)
        neg_good = rng.normal(loc=-1.0, scale=1.0, size=2000)
        eer_good = compute_eer(pos_good, neg_good)
        self.assertGreater(eer_good, 0.01)
        self.assertLess(eer_good, 0.08)

    def test_dev_threshold_applied_to_test_and_oracle_fields(self) -> None:
        rng = np.random.default_rng(42)
        dev_pos = rng.normal(loc=2.0, scale=1.0, size=1000)
        dev_neg = rng.normal(loc=-1.0, scale=1.0, size=1000)
        test_pos = rng.normal(loc=2.0, scale=1.0, size=1000)
        test_neg = rng.normal(loc=-1.0, scale=1.0, size=1000)

        thr_1pct = select_threshold_at_far(dev_neg, target_far=0.01)
        dev_far, _ = compute_far_frr(dev_pos, dev_neg, thr_1pct)
        self.assertLessEqual(dev_far, 0.01 + 1e-9)

        tar_dict = compute_tar_at_far(
            test_pos,
            test_neg,
            far_targets=(0.05, 0.01),
            dev_pos_scores=dev_pos,
            dev_neg_scores=dev_neg,
        )
        self.assertEqual(tar_dict[0.01]["threshold_source"], "dev_calibrated")
        self.assertLessEqual(tar_dict[0.01]["dev_far"], 0.01 + 1e-9)
        self.assertGreater(tar_dict[0.05]["tar"], tar_dict[0.01]["tar"] - 0.05)

        # Chế độ không truyền dev: báo rõ nguồn oracle và có cả điểm rời rạc tại threshold
        tar_direct = compute_tar_at_far(test_pos, test_neg, far_targets=(0.05, 0.01))
        self.assertEqual(tar_direct[0.05]["threshold_source"], "test_oracle_no_dev")
        self.assertIn("far_at_threshold", tar_direct[0.05])
        self.assertIn("tar_at_threshold", tar_direct[0.05])
        far_chk, frr_chk = compute_far_frr(test_pos, test_neg, float(tar_direct[0.05]["threshold"]))
        self.assertAlmostEqual(float(tar_direct[0.05]["far_at_threshold"]), far_chk, places=12)
        self.assertAlmostEqual(float(tar_direct[0.05]["tar_at_threshold"]), 1.0 - frr_chk, places=12)

    def test_det_curve_and_normal_deviate(self) -> None:
        rng = np.random.default_rng(42)
        pos = rng.normal(loc=1.5, scale=1.0, size=200)
        neg = rng.normal(loc=-1.5, scale=1.0, size=200)
        far, frr, thresholds = compute_det_curve(pos, neg)
        self.assertEqual(far.shape, frr.shape)
        self.assertEqual(far.shape, thresholds.shape)
        self.assertTrue(np.all(np.diff(far) >= -1e-12))
        self.assertTrue(np.all(np.diff(frr) <= 1e-12))

        z = normal_deviate([0.01, 0.5, 0.99])
        self.assertAlmostEqual(z[1], 0.0, places=6)
        self.assertLess(z[0], -2.0)
        self.assertGreater(z[2], 2.0)

    def test_eer_by_attack(self) -> None:
        scores = np.array([3.0, 2.5, 2.0, 1.5, -2.0, -1.5, 2.2, 1.8])
        labels = np.array([1, 1, 1, 1, 0, 0, 0, 0])
        attacks = ["-", "-", "-", "-", "A09", "A09", "A12", "A12"]
        res = compute_eer_by_attack(scores, labels, attacks, attack_list=["A09", "A12"])
        self.assertAlmostEqual(res["A09"]["eer"], 0.0, places=6)
        self.assertGreater(res["A12"]["eer"], 0.3)

    def test_invalid_inputs_raise(self) -> None:
        with self.assertRaises(ValueError):
            compute_eer([], [0.1, 0.2])
        with self.assertRaises(ValueError):
            compute_eer([np.nan, 1.0], [0.0, 0.1])
        with self.assertRaises(ValueError):
            select_threshold_at_far([1.0, np.nan, 2.0], 0.5)
        with self.assertRaises(ValueError):
            select_threshold_at_far([1.0, np.inf, 2.0], 0.5)
        with self.assertRaises(ValueError):
            compute_far_frr([1.0, 2.0], [0.0, 0.5], float("nan"))

    def test_eer_mindcf_metrics_wrapper_methods_and_pipeline_integration(self) -> None:
        rng = np.random.default_rng(7)
        dev_pos = rng.normal(loc=2.0, scale=0.8, size=200)
        dev_neg = rng.normal(loc=-1.0, scale=0.8, size=200)
        pos = rng.normal(loc=2.0, scale=0.8, size=200)
        neg = rng.normal(loc=-1.0, scale=0.8, size=200)

        metrics = create_metrics("eer_mindcf", prior=0.5, cost_fn=1.0)
        self.assertIsInstance(metrics, EERMinDCFMetrics)

        eer, thr = metrics.compute_eer_with_threshold(pos, neg)
        self.assertAlmostEqual(eer, metrics.compute_eer(pos, neg), places=12)

        far, frr = metrics.compute_far_frr(pos, neg, thr)
        self.assertGreaterEqual(far, 0.0)
        self.assertGreaterEqual(frr, 0.0)

        dcf_default = metrics.compute_mindcf(pos, neg)
        dcf_weighted = metrics.compute_mindcf(pos, neg, prior=0.2, cost_fn=2.0)
        self.assertIsInstance(dcf_default, float)
        self.assertIsInstance(dcf_weighted, float)

        tar_map = metrics.compute_tar_at_far(
            pos,
            neg,
            far_targets=(0.05, 0.01),
            dev_pos_scores=dev_pos,
            dev_neg_scores=dev_neg,
        )
        self.assertEqual(tar_map[0.05]["threshold_source"], "dev_calibrated")

        det_far, det_frr, det_thr = metrics.compute_det_curve(pos, neg)
        self.assertEqual(det_far.shape, det_frr.shape)
        self.assertEqual(det_far.shape, det_thr.shape)

        # Kiểm tra lắp ghép chéo Stage 6 thật ("eer_mindcf") vào pipeline mặc định qua main.py
        cfg = copy.deepcopy(load_config("config/default.json"))
        cfg["evaluation"]["metrics"] = {
            "kind": "eer_mindcf",
            "params": {"prior": 0.5, "cost_fn": 1.0},
        }
        pipeline = build_pipeline_from_config(cfg)
        self.assertIsInstance(pipeline.metrics, EERMinDCFMetrics)
        score_pos = pipeline.run_inference("bonafide.flac")
        score_neg = pipeline.run_inference("spoof.flac")
        pipe_eer, pipe_dcf = pipeline.metrics.evaluate(
            np.array([score_pos], dtype=np.float32),
            np.array([score_neg], dtype=np.float32),
        )
        self.assertTrue(0.0 <= pipe_eer <= 1.0)
        self.assertTrue(0.0 <= pipe_dcf <= 1.0)


class TestEvaluatePipeline(unittest.TestCase):
    """Unit tests cho evaluate.py: đọc file, kiểm tra thiếu mẫu, dev args, giao thức CtrSVDD."""

    def _create_synthetic_files(self, tmpdir: str):
        rng = np.random.default_rng(42)
        test_labels_path = os.path.join(tmpdir, "test.txt")
        test_scores_path = os.path.join(tmpdir, "test_scores.txt")
        dev_labels_path = os.path.join(tmpdir, "dev.txt")
        dev_scores_path = os.path.join(tmpdir, "dev_scores.txt")

        label_lines = []
        score_lines = []
        idx = 0
        for ds, singer, n in [("m4singer", "S01", 20), ("kising", "S02", 10), ("acesinger", "S03", 10)]:
            for _ in range(n):
                fname = f"CtrSVDD_E_{idx:05d}"
                label_lines.append(f"{ds} {singer} {fname} - - bonafide\n")
                score_lines.append(f"{fname} {rng.normal(2.5, 0.6):.6f}\n")
                idx += 1

        for ds, atk, mean_score, n in [
            ("m4singer", "A09", -2.0, 15),
            ("m4singer", "A10", -2.2, 15),
            ("m4singer", "A11", -1.5, 15),
            ("m4singer", "A12", 2.0, 15),
            ("kising", "A13", -2.1, 15),
            ("kising", "A14", 3.0, 15),
        ]:
            for _ in range(n):
                fname = f"CtrSVDD_E_{idx:05d}"
                label_lines.append(f"{ds} S04 {fname} - {atk} deepfake\n")
                score_lines.append(f"{fname} {rng.normal(mean_score, 0.6):.6f}\n")
                idx += 1

        # Thêm 1 dòng trùng tên file để kiểm tra bộ đếm duplicate
        score_lines.append(score_lines[0])

        with open(test_labels_path, "w", encoding="utf-8") as f:
            f.writelines(label_lines)
        with open(test_scores_path, "w", encoding="utf-8") as f:
            f.writelines(score_lines)

        dev_label_lines = []
        dev_score_lines = []
        for j in range(30):
            fname = f"CtrSVDD_D_{j:05d}"
            is_bf = j < 15
            lbl = "bonafide" if is_bf else "deepfake"
            atk = "-" if is_bf else "A01"
            sc = rng.normal(2.5, 0.6) if is_bf else rng.normal(-1.5, 0.6)
            dev_label_lines.append(f"m4singer D01 {fname} - {atk} {lbl}\n")
            dev_score_lines.append(f"{fname} {sc:.6f}\n")

        with open(dev_labels_path, "w", encoding="utf-8") as f:
            f.writelines(dev_label_lines)
        with open(dev_scores_path, "w", encoding="utf-8") as f:
            f.writelines(dev_score_lines)

        return test_scores_path, test_labels_path, dev_scores_path, dev_labels_path

    def test_end_to_end_synthetic_ctrsvdd_protocols(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_scores_path, test_labels_path, dev_scores_path, dev_labels_path = (
                self._create_synthetic_files(tmpdir)
            )

            scores_map, dup_count = load_score_file(test_scores_path)
            self.assertEqual(dup_count, 1)
            records = load_ctrsvdd_labels(test_labels_path)
            merged = merge_scores_and_labels(scores_map, records, strict=True)
            self.assertEqual(len(merged), 130)

            wo_ace = filter_protocol(merged, "wo_acesinger")
            w_ace = filter_protocol(merged, "w_acesinger")
            self.assertEqual(len(wo_ace), 105)
            self.assertEqual(len(w_ace), 115)

            results = evaluate_score_file(
                scores_path=test_scores_path,
                labels_path=test_labels_path,
                dev_scores_path=dev_scores_path,
                dev_labels_path=dev_labels_path,
                model_label="SyntheticNes2Net",
            )
            self.assertEqual(results["duplicate_score_lines"], 1)
            self.assertEqual(results["missing_label_count"], 0)
            self.assertIsNotNone(results["dev_calibration"])
            self.assertIn("dev_threshold_applied", results["protocols"]["wo_acesinger"])
            self.assertEqual(results["protocols"]["wo_acesinger"]["threshold_source"], "dev_calibrated")

            by_atk = results["protocols"]["wo_acesinger"]["by_attack"]
            self.assertEqual(set(by_atk.keys()), {"A09", "A10", "A11", "A12", "A13"})
            self.assertGreater(by_atk["A12"]["eer"], by_atk["A09"]["eer"])

            # Kiểm tra by_dataset tách rõ gồm A14 và bỏ A14 trên kising
            kising_stats = results["by_dataset"]["kising"]
            self.assertEqual(kising_stats["n_a14"], 15)
            self.assertIn("excl_a14", kising_stats)
            self.assertLess(kising_stats["excl_a14"]["eer"], kising_stats["eer"])

            report_text = format_report(results)
            self.assertIn("SyntheticNes2Net", report_text)
            self.assertIn("nguong chon tren DEV, ap len TEST", report_text)
            self.assertIn("bo A14", report_text)
            self.assertIn("3.30% best", report_text)
            self.assertIn("chenh lech", report_text)
            self.assertNotIn("khong so sanh do dang danh gia tren tap con", report_text)
            json.dumps(results)

    def test_missing_scores_raises_by_default_and_warns_with_allow_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_scores_path, test_labels_path, _, _ = self._create_synthetic_files(tmpdir)
            partial_scores_path = os.path.join(tmpdir, "partial_scores.txt")
            # Chỉ giữ 80 dòng đầu (thiếu 50 mẫu nhãn)
            with open(test_scores_path, "r", encoding="utf-8") as src:
                lines = src.readlines()[:80]
            with open(partial_scores_path, "w", encoding="utf-8") as dst:
                dst.writelines(lines)

            scores_map, _ = load_score_file(partial_scores_path)
            records = load_ctrsvdd_labels(test_labels_path)
            merged, missing, extra = align_scores_and_labels(scores_map, records)
            self.assertEqual(len(merged), 80)
            self.assertEqual(len(missing), 50)
            self.assertEqual(len(extra), 0)

            # Mặc định (allow_partial=False) phải raise ValueError
            with self.assertRaises(ValueError):
                evaluate_score_file(partial_scores_path, test_labels_path)

            # Khi truyền allow_partial=True thì chạy được và báo cáo phải có cảnh báo rõ
            res = evaluate_score_file(
                partial_scores_path,
                test_labels_path,
                allow_partial=True,
                model_label="PartialRun",
            )
            self.assertEqual(res["missing_label_count"], 50)
            self.assertEqual(res["total_matched"], 80)
            self.assertEqual(res["total_labels"], 130)
            report = format_report(res)
            self.assertIn("[CANH BAO]", report)
            self.assertIn("thieu 50/130", report)
            self.assertIn("khong so sanh do dang danh gia tren tap con", report)
            self.assertNotIn("3.30% best", report)
            self.assertNotIn("chenh lech", report)

    def test_partial_dev_args_raise_error_in_api_and_cli(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_scores_path, test_labels_path, dev_scores_path, dev_labels_path = (
                self._create_synthetic_files(tmpdir)
            )
            with self.assertRaises(ValueError):
                evaluate_score_file(
                    test_scores_path,
                    test_labels_path,
                    dev_scores_path=dev_scores_path,
                    dev_labels_path=None,
                )
            with self.assertRaises(ValueError):
                evaluate_score_file(
                    test_scores_path,
                    test_labels_path,
                    dev_scores_path=None,
                    dev_labels_path=dev_labels_path,
                )
            with contextlib.redirect_stderr(io.StringIO()):
                with self.assertRaises(SystemExit) as cm:
                    evaluate_cli_main(
                        ["--scores", test_scores_path, "--labels", test_labels_path, "--dev_scores", dev_scores_path]
                    )
            self.assertNotEqual(cm.exception.code, 0)

    def test_format_report_explicitly_warns_when_no_dev_set(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_scores_path, test_labels_path, _, _ = self._create_synthetic_files(tmpdir)
            res = evaluate_score_file(test_scores_path, test_labels_path, model_label="NoDevModel")
            self.assertEqual(res["protocols"]["wo_acesinger"]["threshold_source"], "test_oracle_no_dev")
            report = format_report(res)
            self.assertIn("[LUU Y] Khong truyen tap Dev", report)
            self.assertIn("nguong tren TEST - oracle, khong dung DEV", report)

    def test_load_score_file_rejects_nan_and_inf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            bad_path = os.path.join(tmpdir, "bad_scores.txt")
            with open(bad_path, "w", encoding="utf-8") as f:
                f.write("CtrSVDD_E_00001 nan\n")
            with self.assertRaises(ValueError):
                load_score_file(bad_path)

            inf_path = os.path.join(tmpdir, "inf_scores.txt")
            with open(inf_path, "w", encoding="utf-8") as f:
                f.write("CtrSVDD_E_00001 inf\n")
            with self.assertRaises(ValueError):
                load_score_file(inf_path)

    def test_duplicate_scores_identical_warns_and_conflicting_raises(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_scores_path, test_labels_path, dev_scores_path, dev_labels_path = (
                self._create_synthetic_files(tmpdir)
            )
            # 1) Trùng tên file nhưng ĐIỂM GIỐNG HỆT trên cả test (sẵn 1 dòng trùng) và dev
            dev_dup_identical = os.path.join(tmpdir, "dev_dup_identical.txt")
            with open(dev_scores_path, "r", encoding="utf-8") as f:
                dev_lines = f.readlines()
            with open(dev_dup_identical, "w", encoding="utf-8") as f:
                f.writelines(dev_lines + [dev_lines[0], dev_lines[1]])

            res = evaluate_score_file(
                test_scores_path,
                test_labels_path,
                dev_scores_path=dev_dup_identical,
                dev_labels_path=dev_labels_path,
                model_label="DupIdentical",
            )
            self.assertEqual(res["duplicate_score_lines"], 1)
            self.assertEqual(res["dev_calibration"]["duplicate_score_lines"], 2)
            report = format_report(res)
            self.assertIn("[CANH BAO] File diem Test co 1 dong trung ten file", report)
            self.assertIn("[CANH BAO] File diem Dev co 2 dong trung ten file", report)

            # 2) Trùng tên file với ĐIỂM KHÁC NHAU trên file test -> phải raise ValueError
            test_conflict = os.path.join(tmpdir, "test_conflict.txt")
            with open(test_scores_path, "r", encoding="utf-8") as f:
                test_lines = f.readlines()
            first_fname = test_lines[0].split()[0]
            second_fname = test_lines[1].split()[0]
            with open(test_conflict, "w", encoding="utf-8") as f:
                f.writelines(
                    test_lines
                    + [f"{first_fname} -999.123456\n", f"{second_fname} 888.654321\n"]
                )

            with self.assertRaises(ValueError) as cm_test:
                evaluate_score_file(test_conflict, test_labels_path)
            self.assertIn("2 dòng trùng tên file có điểm xung đột", str(cm_test.exception))
            self.assertIn(first_fname, str(cm_test.exception))

            # 3) Trùng tên file với ĐIỂM KHÁC NHAU trên file dev -> phải raise ValueError
            dev_conflict = os.path.join(tmpdir, "dev_conflict.txt")
            dev_first = dev_lines[0].split()[0]
            with open(dev_conflict, "w", encoding="utf-8") as f:
                f.writelines(dev_lines + [f"{dev_first} -123.456789\n"])

            with self.assertRaises(ValueError) as cm_dev:
                evaluate_score_file(
                    test_scores_path,
                    test_labels_path,
                    dev_scores_path=dev_conflict,
                    dev_labels_path=dev_labels_path,
                )
            self.assertIn("1 dòng trùng tên file có điểm xung đột", str(cm_dev.exception))
            self.assertIn(dev_first, str(cm_dev.exception))

    def test_missing_dev_scores_raises_by_default_and_warns_with_allow_partial(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            test_scores_path, test_labels_path, dev_scores_path, dev_labels_path = (
                self._create_synthetic_files(tmpdir)
            )
            partial_dev_scores = os.path.join(tmpdir, "partial_dev_scores.txt")
            with open(dev_scores_path, "r", encoding="utf-8") as src:
                dev_lines = src.readlines()[:20]  # thiếu 10/30 mẫu dev
            with open(partial_dev_scores, "w", encoding="utf-8") as dst:
                dst.writelines(dev_lines)

            with self.assertRaises(ValueError) as cm:
                evaluate_score_file(
                    test_scores_path,
                    test_labels_path,
                    dev_scores_path=partial_dev_scores,
                    dev_labels_path=dev_labels_path,
                )
            self.assertIn("10/30", str(cm.exception))

            res = evaluate_score_file(
                test_scores_path,
                test_labels_path,
                dev_scores_path=partial_dev_scores,
                dev_labels_path=dev_labels_path,
                allow_partial=True,
                model_label="PartialDev",
            )
            self.assertEqual(res["dev_calibration"]["missing_label_count"], 10)
            self.assertEqual(res["dev_calibration"]["n_samples"], 20)
            report = format_report(res)
            self.assertIn("[CANH BAO] Tap Dev thieu 10/30 mau nhan!", report)

    def test_evaluate_dev_protocol_auto_discovers_attacks_and_cli_json_out(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            _, _, dev_scores_path, dev_labels_path = self._create_synthetic_files(tmpdir)
            json_out = os.path.join(tmpdir, "nested", "dev_eval.json")
            stdout_buf = io.StringIO()
            with contextlib.redirect_stdout(stdout_buf):
                evaluate_cli_main(
                    [
                        "--scores",
                        dev_scores_path,
                        "--labels",
                        dev_labels_path,
                        "--model_label",
                        "DevCheck",
                        "--json_out",
                        json_out,
                    ]
                )
            self.assertTrue(os.path.isfile(json_out))
            with open(json_out, "r", encoding="utf-8") as f:
                saved = json.load(f)
            by_atk = saved["protocols"]["wo_acesinger"]["by_attack"]
            self.assertIn("A01", by_atk)
            self.assertIn("DevCheck", stdout_buf.getvalue())

    def test_reuses_hm3_protocol_records_and_loader(self) -> None:
        self.assertIs(LabelRecord, CtrSVDDRecord)
        with tempfile.TemporaryDirectory() as tmpdir:
            _, test_labels_path, _, _ = self._create_synthetic_files(tmpdir)
            hm3_records = load_protocol(test_labels_path)
            hm4_records = load_ctrsvdd_labels(test_labels_path)
            self.assertEqual(hm4_records, hm3_records)
            self.assertTrue(all(isinstance(rec, CtrSVDDRecord) for rec in hm4_records))


if __name__ == "__main__":
    unittest.main()
