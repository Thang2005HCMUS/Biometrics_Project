"""Script đánh giá (HM4 – Stage 6) từ file điểm và file nhãn CtrSVDD.

Chức năng chính:
- Đọc file điểm định dạng `<filename> <score>` (điểm càng cao càng giống giọng thật
  `bona fide`), phát hiện dòng trùng và từ chối giá trị NaN/Inf.
- Đọc file nhãn CtrSVDD 6 cột (`datasetname singer_id filename - atkID label`),
  tương thích cả `dev.txt` (Zenodo 10467648) và `test.txt` (Zenodo 12703261).
- Kiểm tra đầy đủ độ khớp giữa file điểm và file nhãn: mặc định báo lỗi nếu thiếu
  điểm cho bất kỳ mẫu nhãn nào (chỉ cho phép đánh giá một phần khi truyền rõ
  `allow_partial=True` / `--allow_partial`).
- Đánh giá đủ 2 giao thức của bài báo Nes2Net (đều loại bỏ tấn công A14):
  1. Không có ACESinger (giao thức chính): 12 ca sĩ, 64.734 mẫu (10.751 bona fide, 53.983 spoof).
  2. Có ACESinger: 22 ca sĩ, 67.579 mẫu (13.596 bona fide, 53.983 spoof).
- Hỗ trợ chọn ngưỡng quyết định trên tập `dev` rồi áp cố định sang tập `test`
  (bắt buộc truyền đủ cả `--dev_scores` và `--dev_labels`, báo lỗi nếu thiếu một bên),
  và ghi rõ nguồn ngưỡng TAR@FAR trong báo cáo.
- Tính EER theo loại tấn công (`A09`..`A13`), theo nguồn dữ liệu (tách rõ cả trường
  hợp có và không có `A14`), so sánh baseline AASIST và xuất đường DET.

Nguồn đối chiếu giao thức lọc CtrSVDD:
- https://github.com/Liu-Tianchi/Nes2Net/blob/main/EER_minDCF.py (Apache-2.0 License).
"""

import argparse
import json
import math
import os
from dataclasses import dataclass
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple
import numpy as np

from .metrics import (
    compute_eer,
    compute_eer_by_attack,
    compute_far_frr,
    compute_mindcf,
    compute_tar_at_far,
    plot_det_curve,
)


# Baseline AASIST (C = 32) công bố trong Bảng III bài báo Nes2Net (IEEE TIFS, 2025)
BASELINE_AASIST = {
    "wo_acesinger": {"best_eer_percent": 3.30, "mean_eer_percent": 3.36},
    "w_acesinger": {"best_eer_percent": 2.79, "mean_eer_percent": 2.89},
}

DEFAULT_CTRSVDD_TEST_ATTACKS = ("A09", "A10", "A11", "A12", "A13")


@dataclass(frozen=True)
class LabelRecord:
    """Một bản ghi nhãn trong file protocol CtrSVDD."""

    datasetname: str
    singer_id: str
    filename: str
    attack_id: str
    label: int  # 1 = bona fide, 0 = spoof


def load_score_file(
    score_path: str,
    allow_conflicting_duplicates: bool = False,
) -> Tuple[Dict[str, float], int]:
    """Đọc file điểm định dạng `<filename> <score>`.

    Trả về `(scores_map, duplicate_count)`. Từ chối giá trị NaN/Inf.
    - Nếu cùng tên file xuất hiện nhiều lần với **điểm khác nhau** (thường do ghép nhầm
      nhiều lần chạy `eval.py` ở chế độ append `"a"`): mặc định báo `ValueError` kèm số
      dòng xung đột và vài ví dụ.
    - Nếu trùng tên file với **điểm giống hệt nhau**: vẫn tiếp tục và trả về số dòng trùng
      để `format_report()` phát `[CANH BAO]`.
    """
    scores: Dict[str, float] = {}
    duplicates = 0
    conflict_count = 0
    conflict_examples: List[str] = []

    with open(score_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 2:
                raise ValueError(
                    f"Dòng {line_no} trong '{score_path}' không đúng định dạng '<filename> <score>': {raw_line!r}"
                )
            filename = os.path.splitext(parts[0])[0]
            score = float(parts[1])
            if not math.isfinite(score):
                raise ValueError(
                    f"Dòng {line_no} trong '{score_path}' chứa điểm không hữu hạn (NaN/Inf): {parts[1]!r}"
                )
            if filename in scores:
                duplicates += 1
                if score != scores[filename]:
                    conflict_count += 1
                    if len(conflict_examples) < 5:
                        conflict_examples.append(
                            f"{filename} (dòng {line_no}: {scores[filename]} != {score})"
                        )
                    if allow_conflicting_duplicates:
                        scores[filename] = score
            else:
                scores[filename] = score

    if conflict_count > 0 and not allow_conflicting_duplicates:
        preview = "; ".join(conflict_examples)
        raise ValueError(
            f"Phát hiện {conflict_count} dòng trùng tên file có điểm xung đột trong '{score_path}' "
            f"(ví dụ: {preview}). Hãy kiểm tra file điểm (lưu ý `eval.py` gốc ghi ở chế độ append 'a')."
        )
    return scores, duplicates


def load_ctrsvdd_labels(label_path: str) -> List[LabelRecord]:
    """Đọc file nhãn CtrSVDD 6 cột: `datasetname index filename - atkID label`.

    Quy ước nhãn: `bonafide` -> 1, `deepfake` / `spoof` -> 0.
    """
    records: List[LabelRecord] = []
    with open(label_path, "r", encoding="utf-8") as f:
        for line_no, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue
            parts = line.split()
            if len(parts) < 6:
                raise ValueError(
                    f"Dòng {line_no} trong '{label_path}' thiếu cột (cần 6 cột): {raw_line!r}"
                )
            datasetname, singer_id, filename, _, attack_id, label_str = parts[:6]
            label_norm = label_str.strip().lower()
            if label_norm in ("bonafide", "bona_fide", "real", "1"):
                label = 1
            elif label_norm in ("deepfake", "spoof", "fake", "0"):
                label = 0
            else:
                raise ValueError(f"Nhãn không hợp lệ tại dòng {line_no}: {label_str!r}")
            records.append(
                LabelRecord(
                    datasetname=datasetname,
                    singer_id=singer_id,
                    filename=os.path.splitext(filename)[0],
                    attack_id=attack_id,
                    label=label,
                )
            )
    return records


def align_scores_and_labels(
    scores_map: Dict[str, float],
    label_records: Sequence[LabelRecord],
) -> Tuple[List[Tuple[LabelRecord, float]], List[str], List[str]]:
    """Khớp điểm với nhãn và trả về `(merged, missing_label_files, extra_score_files)`."""
    merged: List[Tuple[LabelRecord, float]] = []
    missing_label_files: List[str] = []
    label_filenames = set()

    for rec in label_records:
        label_filenames.add(rec.filename)
        if rec.filename in scores_map:
            merged.append((rec, scores_map[rec.filename]))
        else:
            missing_label_files.append(rec.filename)

    extra_score_files = [fname for fname in scores_map if fname not in label_filenames]
    return merged, missing_label_files, extra_score_files


def merge_scores_and_labels(
    scores_map: Dict[str, float],
    label_records: Sequence[LabelRecord],
    strict: bool = False,
) -> List[Tuple[LabelRecord, float]]:
    """Khớp điểm dự đoán với bản ghi nhãn theo `filename`.

    Khi `strict=True`, báo lỗi `ValueError` nếu có bất kỳ bản ghi nhãn nào thiếu điểm.
    """
    merged, missing_labels, _ = align_scores_and_labels(scores_map, label_records)
    if strict and missing_labels:
        preview = ", ".join(missing_labels[:5])
        raise ValueError(
            f"Thiếu điểm cho {len(missing_labels)}/{len(label_records)} mẫu nhãn "
            f"(ví dụ: {preview}). Nếu cố tình đánh giá trên tập con, truyền allow_partial=True / --allow_partial."
        )
    return merged


def filter_protocol(
    merged_records: Sequence[Tuple[LabelRecord, float]],
    protocol: str = "wo_acesinger",
) -> List[Tuple[LabelRecord, float]]:
    """Lọc mẫu theo giao thức CtrSVDD.

    - `wo_acesinger`: bỏ `datasetname == 'acesinger'` và bỏ `attack_id == 'A14'` (chính).
    - `w_acesinger`: chỉ bỏ `attack_id == 'A14'`.
    - `all`: giữ nguyên tất cả mẫu (gồm cả A14).
    """
    if protocol == "wo_acesinger":
        return [
            item
            for item in merged_records
            if item[0].datasetname.lower() != "acesinger" and item[0].attack_id != "A14"
        ]
    if protocol == "w_acesinger":
        return [item for item in merged_records if item[0].attack_id != "A14"]
    if protocol == "all":
        return list(merged_records)
    raise ValueError(f"Giao thức không hỗ trợ: {protocol!r}. Chọn 'wo_acesinger', 'w_acesinger' hoặc 'all'.")


def _extract_arrays(
    records: Sequence[Tuple[LabelRecord, float]],
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Tách danh sách bản ghi thành các mảng NumPy `(scores, labels, attack_ids, pos_scores, neg_scores)`."""
    scores = np.array([score for _, score in records], dtype=np.float64)
    labels = np.array([rec.label for rec, _ in records], dtype=np.int64)
    attack_ids = np.array([rec.attack_id for rec, _ in records], dtype=object)
    pos_scores = scores[labels == 1]
    neg_scores = scores[labels == 0]
    return scores, labels, attack_ids, pos_scores, neg_scores


def evaluate_subset(
    records: Sequence[Tuple[LabelRecord, float]],
    far_targets: Iterable[float] = (0.05, 0.01, 0.001),
    dev_pos_scores: Optional[np.ndarray] = None,
    dev_neg_scores: Optional[np.ndarray] = None,
    dev_eer_threshold: Optional[float] = None,
    prior: float = 0.5,
    cost_fn: float = 1.0,
    include_attack_breakdown: bool = False,
    attack_list: Optional[Sequence[str]] = None,
) -> Dict[str, Any]:
    """Tính đầy đủ các chỉ số sinh trắc trên một tập/giao thức đã lọc."""
    scores, labels, attack_ids, pos_scores, neg_scores = _extract_arrays(records)
    eer, test_eer_thr = compute_eer(pos_scores, neg_scores, return_threshold=True)
    mindcf = compute_mindcf(pos_scores, neg_scores, prior=prior, cost_fn=cost_fn)
    tar_at_far = compute_tar_at_far(
        pos_scores=pos_scores,
        neg_scores=neg_scores,
        far_targets=far_targets,
        dev_pos_scores=dev_pos_scores,
        dev_neg_scores=dev_neg_scores,
    )
    threshold_source = "dev_calibrated" if dev_neg_scores is not None else "test_oracle_no_dev"

    singers = {rec.singer_id for rec, _ in records}
    summary: Dict[str, Any] = {
        "n_samples": int(scores.size),
        "n_singers": int(len(singers)),
        "n_bonafide": int(pos_scores.size),
        "n_spoof": int(neg_scores.size),
        "eer": eer,
        "eer_percent": eer * 100.0,
        "eer_threshold": test_eer_thr,
        "mindcf": mindcf,
        "threshold_source": threshold_source,
        "tar_at_far": {str(k): v for k, v in tar_at_far.items()},
    }

    # Nếu có ngưỡng EER chọn trên tập dev -> áp cố định sang tập test để tính FAR/FRR
    if dev_eer_threshold is not None:
        far_at_dev_thr, frr_at_dev_thr = compute_far_frr(pos_scores, neg_scores, dev_eer_threshold)
        summary["dev_threshold_applied"] = {
            "threshold": float(dev_eer_threshold),
            "test_far": far_at_dev_thr,
            "test_far_percent": far_at_dev_thr * 100.0,
            "test_frr": frr_at_dev_thr,
            "test_frr_percent": frr_at_dev_thr * 100.0,
            "test_hter_percent": 0.5 * (far_at_dev_thr + frr_at_dev_thr) * 100.0,
        }

    if include_attack_breakdown:
        summary["by_attack"] = compute_eer_by_attack(
            scores=scores,
            labels=labels,
            attack_ids=attack_ids,
            attack_list=attack_list,
            prior=prior,
            cost_fn=cost_fn,
        )
    return summary


def evaluate_score_file(
    scores_path: str,
    labels_path: str,
    dev_scores_path: Optional[str] = None,
    dev_labels_path: Optional[str] = None,
    far_targets: Iterable[float] = (0.05, 0.01, 0.001),
    prior: float = 0.5,
    cost_fn: float = 1.0,
    det_out: Optional[str] = None,
    model_label: str = "Model",
    allow_partial: bool = False,
) -> Dict[str, Any]:
    """Chạy đánh giá hoàn chỉnh trên CtrSVDD cho cả 2 giao thức chính và phụ."""
    if (dev_scores_path is None) != (dev_labels_path is None):
        raise ValueError(
            "Phải truyền đủ cả hai tham số `dev_scores_path` và `dev_labels_path` "
            "(không được chỉ truyền một trong hai)."
        )

    scores_map, dup_count = load_score_file(scores_path)
    label_records = load_ctrsvdd_labels(labels_path)
    merged, missing_labels, extra_scores = align_scores_and_labels(scores_map, label_records)
    if not merged:
        raise ValueError("Không khớp được mẫu nào giữa file điểm và file nhãn.")
    if missing_labels and not allow_partial:
        preview = ", ".join(missing_labels[:5])
        raise ValueError(
            f"Thiếu điểm cho {len(missing_labels)}/{len(label_records)} mẫu nhãn test "
            f"(ví dụ: {preview}). Nếu cố tình đánh giá trên tập con, truyền allow_partial=True / --allow_partial."
        )

    dev_pos: Optional[np.ndarray] = None
    dev_neg: Optional[np.ndarray] = None
    dev_eer_thr: Optional[float] = None
    dev_info: Optional[Dict[str, Any]] = None

    if dev_scores_path is not None and dev_labels_path is not None:
        dev_scores_map, dev_dups = load_score_file(dev_scores_path)
        dev_records = load_ctrsvdd_labels(dev_labels_path)
        dev_merged, dev_missing, dev_extra = align_scores_and_labels(dev_scores_map, dev_records)
        if not dev_merged:
            raise ValueError("Không khớp được mẫu nào trên tập dev.")
        if dev_missing and not allow_partial:
            preview = ", ".join(dev_missing[:5])
            raise ValueError(
                f"Thiếu điểm cho {len(dev_missing)}/{len(dev_records)} mẫu nhãn dev "
                f"(ví dụ: {preview}). Nếu cố tình đánh giá trên tập con, truyền allow_partial=True / --allow_partial."
            )
        _, _, _, dev_pos, dev_neg = _extract_arrays(dev_merged)
        dev_eer, dev_eer_thr = compute_eer(dev_pos, dev_neg, return_threshold=True)
        dev_info = {
            "total_labels": int(len(dev_records)),
            "n_samples": int(len(dev_merged)),
            "missing_label_count": int(len(dev_missing)),
            "extra_score_count": int(len(dev_extra)),
            "n_bonafide": int(dev_pos.size),
            "n_spoof": int(dev_neg.size),
            "duplicate_score_lines": dev_dups,
            "dev_eer_percent": dev_eer * 100.0,
            "dev_eer_threshold": dev_eer_thr,
        }

    subset_wo_ace = filter_protocol(merged, "wo_acesinger")
    subset_w_ace = filter_protocol(merged, "w_acesinger")

    # Đánh giá theo từng nguồn dữ liệu (bỏ acesinger): tách rõ cả bản gồm A14 (giống EER_minDCF.py)
    # và bản đã bỏ A14 để không gây hiểu nhầm khi đối chiếu.
    by_dataset: Dict[str, Dict[str, Any]] = {}
    dataset_names = sorted({rec.datasetname for rec, _ in merged if rec.datasetname.lower() != "acesinger"})
    for ds_name in dataset_names:
        ds_records = [item for item in merged if item[0].datasetname == ds_name]
        ds_records_no_a14 = [item for item in ds_records if item[0].attack_id != "A14"]
        n_a14 = len(ds_records) - len(ds_records_no_a14)
        _, ds_labels, _, ds_pos, ds_neg = _extract_arrays(ds_records)
        if ds_pos.size > 0 and ds_neg.size > 0:
            ds_eer = compute_eer(ds_pos, ds_neg)
            ds_mindcf = compute_mindcf(ds_pos, ds_neg, prior=prior, cost_fn=cost_fn)
            entry: Dict[str, Any] = {
                "n_samples": int(ds_labels.size),
                "n_a14": int(n_a14),
                "eer": ds_eer,
                "eer_percent": ds_eer * 100.0,
                "mindcf": ds_mindcf,
            }
            if ds_records_no_a14:
                _, ds_labels_no_a14, _, ds_pos_no_a14, ds_neg_no_a14 = _extract_arrays(ds_records_no_a14)
                if ds_pos_no_a14.size > 0 and ds_neg_no_a14.size > 0:
                    eer_no_a14 = compute_eer(ds_pos_no_a14, ds_neg_no_a14)
                    mindcf_no_a14 = compute_mindcf(
                        ds_pos_no_a14, ds_neg_no_a14, prior=prior, cost_fn=cost_fn
                    )
                    entry["excl_a14"] = {
                        "n_samples": int(ds_labels_no_a14.size),
                        "eer": eer_no_a14,
                        "eer_percent": eer_no_a14 * 100.0,
                        "mindcf": mindcf_no_a14,
                    }
            by_dataset[ds_name] = entry

    far_list = tuple(float(t) for t in far_targets)
    spoof_atks_present = {
        rec.attack_id for rec, _ in subset_wo_ace if rec.label == 0 and rec.attack_id != "-"
    }
    attack_list_for_eval: Optional[Sequence[str]] = (
        DEFAULT_CTRSVDD_TEST_ATTACKS
        if any(atk in spoof_atks_present for atk in DEFAULT_CTRSVDD_TEST_ATTACKS)
        else None
    )
    res_wo_ace = evaluate_subset(
        subset_wo_ace,
        far_targets=far_list,
        dev_pos_scores=dev_pos,
        dev_neg_scores=dev_neg,
        dev_eer_threshold=dev_eer_thr,
        prior=prior,
        cost_fn=cost_fn,
        include_attack_breakdown=True,
        attack_list=attack_list_for_eval,
    )
    res_w_ace = evaluate_subset(
        subset_w_ace,
        far_targets=far_list,
        dev_pos_scores=dev_pos,
        dev_neg_scores=dev_neg,
        dev_eer_threshold=dev_eer_thr,
        prior=prior,
        cost_fn=cost_fn,
        include_attack_breakdown=False,
    )

    if det_out is not None:
        _, _, _, pos_wo, neg_wo = _extract_arrays(subset_wo_ace)
        _, _, _, pos_w, neg_w = _extract_arrays(subset_w_ace)
        os.makedirs(os.path.dirname(os.path.abspath(det_out)), exist_ok=True)
        plot_det_curve(
            curves={
                f"{model_label} (w/o ACESinger)": (pos_wo, neg_wo),
                f"{model_label} (w/ ACESinger)": (pos_w, neg_w),
            },
            output_path=det_out,
            title=f"DET Curve — {model_label} on CtrSVDD",
        )

    return {
        "model_label": model_label,
        "scores_path": scores_path,
        "labels_path": labels_path,
        "total_labels": int(len(label_records)),
        "total_matched": int(len(merged)),
        "missing_label_count": int(len(missing_labels)),
        "extra_score_count": int(len(extra_scores)),
        "allow_partial": bool(allow_partial),
        "duplicate_score_lines": dup_count,
        "dev_calibration": dev_info,
        "protocols": {
            "wo_acesinger": res_wo_ace,
            "w_acesinger": res_w_ace,
        },
        "by_dataset": by_dataset,
        "baseline_aasist": BASELINE_AASIST,
        "det_out": det_out,
    }


def format_report(results: Dict[str, Any]) -> str:
    """Định dạng bảng kết quả đánh giá dễ đọc trên terminal."""
    lines: List[str] = []
    lines.append("=" * 72)
    lines.append(f"KET QUA DANH GIA CtrSVDD — {results['model_label']}")
    lines.append(
        f"Tong mau khop: {results['total_matched']}/{results['total_labels']} "
        f"(thieu diem: {results['missing_label_count']}, "
        f"du diem: {results['extra_score_count']}, "
        f"dong trung: {results['duplicate_score_lines']})"
    )
    if results.get("missing_label_count", 0) > 0:
        lines.append(
            f"[CANH BAO] Dang danh gia tren tap con (--allow_partial): "
            f"thieu {results['missing_label_count']}/{results['total_labels']} mau nhan!"
        )
    if results.get("duplicate_score_lines", 0) > 0:
        lines.append(
            f"[CANH BAO] File diem Test co {results['duplicate_score_lines']} dong trung ten file "
            f"(cung gia tri diem — kiem tra xem file co bi ghi noi che do append hay khong)."
        )
    if results.get("dev_calibration"):
        dev = results["dev_calibration"]
        lines.append(
            f"Nguong chon tren Dev: EER_dev = {dev['dev_eer_percent']:.4f}% "
            f"@ threshold = {dev['dev_eer_threshold']:.6f} "
            f"({dev['n_samples']}/{dev['total_labels']} mau)"
        )
        if dev.get("missing_label_count", 0) > 0:
            lines.append(
                f"[CANH BAO] Tap Dev thieu {dev['missing_label_count']}/{dev['total_labels']} mau nhan!"
            )
        if dev.get("duplicate_score_lines", 0) > 0:
            lines.append(
                f"[CANH BAO] File diem Dev co {dev['duplicate_score_lines']} dong trung ten file "
                f"(cung gia tri diem — kiem tra xem file co bi ghi noi che do append hay khong)."
            )
    else:
        lines.append(
            "[LUU Y] Khong truyen tap Dev — nguong EER va TAR@FAR ben duoi "
            "uoc luong truc tiep tren tap Test (oracle, chi dung doi chieu bai bao)."
        )
    lines.append("-" * 72)

    for proto_key, proto_title in [
        ("wo_acesinger", "Khong co ACESinger, bo A14 (Giao thuc chinh)"),
        ("w_acesinger", "Co ACESinger, bo A14"),
    ]:
        p = results["protocols"][proto_key]
        base = results["baseline_aasist"][proto_key]
        diff_pp = p["eer_percent"] - base["best_eer_percent"]
        lines.append(
            f"[{proto_title}]"
            f"\n  So mau: {p['n_samples']} ({p['n_singers']} ca si | "
            f"{p['n_bonafide']} bona fide, {p['n_spoof']} spoof)"
            f"\n  EER:    {p['eer_percent']:.4f}%  (threshold={p['eer_threshold']:.6f})  "
            f"| minDCF: {p['mindcf']:.6f}"
            f"\n  So voi Baseline AASIST (C=32): {base['best_eer_percent']:.2f}% best "
            f"({base['mean_eer_percent']:.2f}% mean) -> chenh lech {diff_pp:+.2f} diem %"
        )
        if "dev_threshold_applied" in p:
            dt = p["dev_threshold_applied"]
            lines.append(
                f"  Ap nguong EER chon tren Dev ({dt['threshold']:.6f}) len Test: "
                f"FAR = {dt['test_far_percent']:.4f}%, FRR = {dt['test_frr_percent']:.4f}%, "
                f"HTER = {dt['test_hter_percent']:.4f}%"
            )
        src_tag = (
            "nguong chon tren DEV, ap len TEST"
            if p.get("threshold_source") == "dev_calibrated"
            else "nguong tren TEST - oracle, khong dung DEV"
        )
        tar_parts = []
        for far_str, item in p["tar_at_far"].items():
            far_pct = float(far_str) * 100.0
            tar_parts.append(f"TAR@{far_pct:g}%FAR = {item['tar'] * 100:.2f}%")
        lines.append(f"  TAR@FAR ({src_tag}): " + " | ".join(tar_parts))

        if "by_attack" in p and p["by_attack"]:
            lines.append("  EER theo tung loai tan cong (w/o ACESinger):")
            for atk, stats in p["by_attack"].items():
                lines.append(
                    f"    - {atk}: EER = {stats['eer_percent']:.4f}% | "
                    f"minDCF = {stats['mindcf']:.6f} (n_spoof={int(stats['n_spoof'])})"
                )
        lines.append("-" * 72)

    if results.get("by_dataset"):
        lines.append("EER theo tung nguon du lieu (bo acesinger; ghi ro co/khong A14):")
        for ds_name, stats in results["by_dataset"].items():
            line = (
                f"  - {ds_name}: gom A14 (n={stats['n_samples']}, n_A14={stats['n_a14']}) "
                f"EER = {stats['eer_percent']:.4f}% | minDCF = {stats['mindcf']:.6f}"
            )
            if "excl_a14" in stats:
                ex = stats["excl_a14"]
                line += (
                    f" || bo A14 (n={ex['n_samples']}) "
                    f"EER = {ex['eer_percent']:.4f}% | minDCF = {ex['mindcf']:.6f}"
                )
            lines.append(line)
        lines.append("=" * 72)
    return "\n".join(lines)


def build_argparser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Danh gia mo hinh chong gia mao giong hat tren CtrSVDD (HM4 - Stage 6)."
    )
    parser.add_argument("--scores", type=str, required=True, help="Duong dan file diem test (<filename> <score>).")
    parser.add_argument("--labels", type=str, required=True, help="Duong dan file nhan test CtrSVDD (test.txt).")
    parser.add_argument("--dev_scores", type=str, default=None, help="File diem tap dev de chon nguong (phai kem --dev_labels).")
    parser.add_argument("--dev_labels", type=str, default=None, help="File nhan tap dev (phai kem --dev_scores).")
    parser.add_argument(
        "--allow_partial",
        action="store_true",
        help="Cho phep danh gia khi file diem thieu mau so voi file nhan (mac dinh bao loi).",
    )
    parser.add_argument(
        "--far_targets",
        type=float,
        nargs="+",
        default=[0.05, 0.01, 0.001],
        help="Cac muc FAR de tinh TAR@FAR (mac dinh: 0.05 0.01 0.001).",
    )
    parser.add_argument("--prior", type=float, default=0.5, help="Prior cho minDCF (mac dinh: 0.5).")
    parser.add_argument("--cost_fn", type=float, default=1.0, help="Cost FN cho minDCF (mac dinh: 1.0).")
    parser.add_argument("--model_label", type=str, default="Nes2Net", help="Ten mo hinh hien thi tren bao cao/DET.")
    parser.add_argument("--det_out", type=str, default=None, help="Duong dan file anh luu duong DET (tuy chon).")
    parser.add_argument("--json_out", type=str, default=None, help="Duong dan file JSON luu ket qua (tuy chon).")
    return parser


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = build_argparser()
    args = parser.parse_args(argv)
    if (args.dev_scores is None) != (args.dev_labels is None):
        parser.error("Phai truyen du ca --dev_scores va --dev_labels (khong duoc chi truyen mot ben).")

    results = evaluate_score_file(
        scores_path=args.scores,
        labels_path=args.labels,
        dev_scores_path=args.dev_scores,
        dev_labels_path=args.dev_labels,
        far_targets=args.far_targets,
        prior=args.prior,
        cost_fn=args.cost_fn,
        det_out=args.det_out,
        model_label=args.model_label,
        allow_partial=args.allow_partial,
    )
    print(format_report(results))
    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)), exist_ok=True)
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(results, f, indent=2, ensure_ascii=False)
        print(f"Da luu ket qua JSON tai: {args.json_out}")


if __name__ == "__main__":
    main()
