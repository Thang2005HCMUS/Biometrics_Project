"""Stage 6: Các độ đo đánh giá chống giả mạo giọng hát (Speech/Singing Anti-Spoofing).

Nguồn tham khảo & phạm vi cài đặt:
- Công thức tính EER (đường ROC với `drop_intermediate=True`, chọn điểm rời rạc
  cực tiểu hóa `|FPR - FNR|`) và `minDCF` được đối chiếu theo mã nguồn gốc bài báo
  Nes2Net: https://github.com/Liu-Tianchi/Nes2Net/blob/main/EER_minDCF.py (Apache-2.0 License).
- Các phần bổ sung cho Hạng mục HM4 (cài đặt ROC/EER/minDCF bằng NumPy thuần để
  tương thích môi trường CI nhẹ, FAR/FRR tại ngưỡng cố định, chọn ngưỡng trên dev
  áp sang test, TAR@FAR, đường DET, EER theo từng loại tấn công) được tích hợp vào
  khung `SpoofingMetrics` của dự án. Chi tiết công cụ hỗ trợ (bao gồm AI) được khai
  báo đầy đủ trong phụ lục báo cáo theo quy định học phần.

Quy ước điểm số & nhãn:
- Nhãn: `1` = bona fide (giọng thật), `0` = spoof (giọng giả).
- Điểm số: giá trị thực liên tục, điểm càng cao càng giống giọng thật (`bona fide`).
"""

from abc import ABC, abstractmethod
from statistics import NormalDist
from typing import Dict, Iterable, Optional, Sequence, Tuple, Union
import numpy as np


_STANDARD_NORMAL = NormalDist(mu=0.0, sigma=1.0)


def _validate_scores(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
) -> Tuple[np.ndarray, np.ndarray]:
    """Chuẩn hóa và kiểm tra hợp lệ mảng điểm lớp bona fide và spoof."""
    pos = np.asarray(pos_scores, dtype=np.float64).ravel()
    neg = np.asarray(neg_scores, dtype=np.float64).ravel()
    if pos.size == 0 or neg.size == 0:
        raise ValueError("Cả pos_scores (bona fide) và neg_scores (spoof) phải khác rỗng.")
    if not (np.all(np.isfinite(pos)) and np.all(np.isfinite(neg))):
        raise ValueError("Điểm số đầu vào chứa NaN hoặc Inf.")
    return pos, neg


def compute_roc_curve(
    y_true: Sequence[int],
    y_score: Sequence[float],
    drop_intermediate: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính đường ROC `(FPR, TPR, thresholds)` bằng NumPy thuần với `pos_label=1`.

    Mặc định `drop_intermediate=True` bỏ các điểm trung gian thẳng hàng trên đoạn
    phẳng theo đúng quy ước `sklearn.metrics.roc_curve`, giúp `compute_eer` khớp
    chính xác `calculate_eer` trong `EER_minDCF.py` của tác giả mà không cần cài
    `scikit-learn` trong môi trường CI nhẹ.
    """
    labels = np.asarray(y_true, dtype=np.int64).ravel()
    scores = np.asarray(y_score, dtype=np.float64).ravel()
    if labels.size != scores.size:
        raise ValueError("y_true và y_score phải có cùng độ dài.")
    if not np.all(np.isfinite(scores)):
        raise ValueError("y_score chứa NaN hoặc Inf.")

    pos_mask = labels == 1
    n_pos = int(np.sum(pos_mask))
    n_neg = int(labels.size - n_pos)
    if n_pos == 0 or n_neg == 0:
        raise ValueError("Dữ liệu phải có đủ cả hai lớp bona fide (1) và spoof (0).")

    desc_indices = np.argsort(scores, kind="mergesort")[::-1]
    sorted_scores = scores[desc_indices]
    sorted_pos = pos_mask[desc_indices]

    distinct_indices = np.where(np.diff(sorted_scores))[0]
    threshold_idxs = np.r_[distinct_indices, sorted_pos.size - 1]

    tps = np.cumsum(sorted_pos, dtype=np.int64)[threshold_idxs]
    fps = (1 + threshold_idxs) - tps
    thresholds = sorted_scores[threshold_idxs]

    if drop_intermediate and fps.size > 2:
        optimal_idxs = np.where(
            np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True]
        )[0]
        fps = fps[optimal_idxs]
        tps = tps[optimal_idxs]
        thresholds = thresholds[optimal_idxs]

    # Chèn điểm khởi đầu (0, 0) ứng với ngưỡng +inf giống sklearn.metrics.roc_curve
    if tps.size == 0 or fps[0] != 0 or tps[0] != 0:
        tps = np.r_[0, tps]
        fps = np.r_[0, fps]
        thresholds = np.r_[np.inf, thresholds]

    fpr = fps.astype(np.float64) / float(n_neg)
    tpr = tps.astype(np.float64) / float(n_pos)
    return fpr, tpr, thresholds


def compute_eer(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    return_threshold: bool = False,
    drop_intermediate: bool = True,
) -> Union[float, Tuple[float, float]]:
    """Tính Equal Error Rate (EER) và tùy chọn trả về ngưỡng tại điểm EER.

    Với `drop_intermediate=True` (mặc định), kết quả khớp với `calculate_eer`
    trong `EER_minDCF.py` của tác giả (dùng `sklearn.metrics.roc_curve` mặc định):
    chọn chỉ số rời rạc cực tiểu hóa `|FPR - FNR|` và lấy `(FPR + FNR) / 2`.
    """
    pos, neg = _validate_scores(pos_scores, neg_scores)
    y_true = np.concatenate([np.ones(pos.size, dtype=np.int64), np.zeros(neg.size, dtype=np.int64)])
    y_score = np.concatenate([pos, neg])

    fpr, tpr, thresholds = compute_roc_curve(y_true, y_score, drop_intermediate=drop_intermediate)
    fnr = 1.0 - tpr
    idx = int(np.nanargmin(np.abs(fpr - fnr)))
    eer = float((fpr[idx] + fnr[idx]) / 2.0)
    threshold = float(thresholds[idx])
    if return_threshold:
        return eer, threshold
    return eer


def compute_mindcf(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    prior: float = 0.5,
    cost_fn: float = 1.0,
    cost_fp: float = 1.0,
    drop_intermediate: bool = True,
) -> float:
    """Tính minimum Detection Cost Function (minDCF) vector hóa O(N log N).

    Với thiết lập mặc định của mã gốc tác giả (`prior=0.5, cost_fn=1.0, cost_fp=1.0`),
    công thức trở về đúng `min(0.5 * FPR + 0.5 * FNR)` trong `EER_minDCF.py`.
    """
    pos, neg = _validate_scores(pos_scores, neg_scores)
    y_true = np.concatenate([np.ones(pos.size, dtype=np.int64), np.zeros(neg.size, dtype=np.int64)])
    y_score = np.concatenate([pos, neg])

    fpr, tpr, _ = compute_roc_curve(y_true, y_score, drop_intermediate=drop_intermediate)
    fnr = 1.0 - tpr
    dcf = cost_fp * prior * fpr + cost_fn * (1.0 - prior) * fnr
    return float(np.min(dcf))


def compute_far_frr(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    threshold: float,
) -> Tuple[float, float]:
    """Tính FAR và FRR tại một ngưỡng quyết định cố định `threshold`.

    Quy tắc quyết định: chấp nhận là giọng thật (`bona fide`) nếu `score >= threshold`.
    - FAR (False Accept Rate): tỷ lệ mẫu giả (`spoof`) bị chấp nhận nhầm.
    - FRR (False Reject Rate): tỷ lệ mẫu thật (`bona fide`) bị từ chối nhầm.
    """
    pos, neg = _validate_scores(pos_scores, neg_scores)
    if np.isnan(threshold):
        raise ValueError("threshold không được là NaN.")
    far = float(np.mean(neg >= threshold))
    frr = float(np.mean(pos < threshold))
    return far, frr


def select_threshold_at_far(
    dev_neg_scores: Sequence[float],
    target_far: float,
) -> float:
    """Chọn ngưỡng trên tập dev để đạt `FAR(dev) <= target_far`.

    Trả về ngưỡng sao cho tỷ lệ `dev_neg_scores >= threshold` không vượt quá `target_far`.
    """
    if not (0.0 <= target_far <= 1.0):
        raise ValueError("target_far phải nằm trong đoạn [0.0, 1.0].")
    neg = np.asarray(dev_neg_scores, dtype=np.float64).ravel()
    if neg.size == 0:
        raise ValueError("dev_neg_scores không được rỗng.")
    if not np.all(np.isfinite(neg)):
        raise ValueError("dev_neg_scores chứa NaN hoặc Inf.")
    if target_far == 0.0:
        return float(np.nextafter(np.max(neg), np.inf))
    if target_far == 1.0:
        return float(np.min(neg))

    sorted_neg = np.sort(neg)[::-1]  # giảm dần
    max_false_accepts = int(np.floor(target_far * neg.size))
    if max_false_accepts <= 0:
        return float(np.nextafter(sorted_neg[0], np.inf))
    if max_false_accepts >= neg.size:
        return float(sorted_neg[-1])
    upper = sorted_neg[max_false_accepts - 1]
    lower = sorted_neg[max_false_accepts]
    if upper > lower:
        return float(0.5 * (upper + lower))
    return float(np.nextafter(upper, np.inf))


def compute_tar_at_far(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    far_targets: Iterable[float] = (0.05, 0.01, 0.001),
    dev_pos_scores: Optional[Sequence[float]] = None,
    dev_neg_scores: Optional[Sequence[float]] = None,
) -> Dict[float, Dict[str, Union[float, str]]]:
    """Tính TAR@FAR (True Accept Rate tại các mức FAR mục tiêu).

    Hai chế độ:
    1. Có truyền `dev_neg_scores` (`threshold_source="dev_calibrated"`, đúng giao thức sinh trắc):
       chọn ngưỡng trên tập `dev` rồi áp cố định sang tập `test`, trả về
       `threshold`, `dev_far`, `test_far`, `test_frr`, `tar` (= 1 - test_frr).
    2. Không truyền `dev_neg_scores` (`threshold_source="test_oracle_no_dev"`):
       ước lượng trực tiếp trên ROC của tập đầu vào (nội suy tuyến tính `tar` tại
       `target_far`, đồng thời báo rõ `far_at_threshold` và `tar_at_threshold` tại
       ngưỡng rời rạc gần nhất để tránh nhầm lẫn giữa điểm nội suy và điểm rời rạc).
    """
    pos, neg = _validate_scores(pos_scores, neg_scores)
    targets_list = [float(t) for t in far_targets]
    for target_far in targets_list:
        if not (0.0 <= target_far <= 1.0):
            raise ValueError("far_targets phải nằm trong đoạn [0.0, 1.0].")

    results: Dict[float, Dict[str, Union[float, str]]] = {}

    if dev_neg_scores is not None:
        dev_neg = np.asarray(dev_neg_scores, dtype=np.float64).ravel()
        if dev_neg.size == 0 or not np.all(np.isfinite(dev_neg)):
            raise ValueError("dev_neg_scores phải khác rỗng và không chứa NaN/Inf.")
        dev_pos = (
            np.asarray(dev_pos_scores, dtype=np.float64).ravel()
            if dev_pos_scores is not None
            else None
        )
        if dev_pos is not None and (dev_pos.size == 0 or not np.all(np.isfinite(dev_pos))):
            raise ValueError("dev_pos_scores phải khác rỗng và không chứa NaN/Inf.")
        for target_far in targets_list:
            thr = select_threshold_at_far(dev_neg, target_far)
            test_far, test_frr = compute_far_frr(pos, neg, thr)
            entry: Dict[str, Union[float, str]] = {
                "threshold_source": "dev_calibrated",
                "target_far": target_far,
                "threshold": thr,
                "dev_far": float(np.mean(dev_neg >= thr)),
                "test_far": test_far,
                "test_frr": test_frr,
                "tar": float(1.0 - test_frr),
            }
            if dev_pos is not None:
                entry["dev_tar"] = float(np.mean(dev_pos >= thr))
            results[target_far] = entry
        return results

    y_true = np.concatenate([np.ones(pos.size, dtype=np.int64), np.zeros(neg.size, dtype=np.int64)])
    y_score = np.concatenate([pos, neg])
    fpr, tpr, thresholds = compute_roc_curve(y_true, y_score, drop_intermediate=False)

    for target_far in targets_list:
        tar_interp = float(np.interp(target_far, fpr, tpr))
        idx = int(np.searchsorted(fpr, target_far, side="right") - 1)
        idx = max(0, min(idx, thresholds.size - 1))
        thr = float(thresholds[idx])
        far_at_thr, frr_at_thr = compute_far_frr(pos, neg, thr)
        results[target_far] = {
            "threshold_source": "test_oracle_no_dev",
            "target_far": target_far,
            "threshold": thr,
            "tar": tar_interp,
            "frr": float(1.0 - tar_interp),
            "far_at_threshold": far_at_thr,
            "tar_at_threshold": float(1.0 - frr_at_thr),
        }
    return results


def normal_deviate(probs: Sequence[float], eps: float = 1e-6) -> np.ndarray:
    """Chuyển xác suất lỗi sang thang độ lệch chuẩn ngược (probit) cho đường DET."""
    arr = np.clip(np.asarray(probs, dtype=np.float64), eps, 1.0 - eps)
    return np.array([_STANDARD_NORMAL.inv_cdf(float(p)) for p in arr], dtype=np.float64)


def compute_det_curve(
    pos_scores: Sequence[float],
    neg_scores: Sequence[float],
    drop_intermediate: bool = False,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Tính tọa độ đường DET `(far, frr, thresholds)`."""
    pos, neg = _validate_scores(pos_scores, neg_scores)
    y_true = np.concatenate([np.ones(pos.size, dtype=np.int64), np.zeros(neg.size, dtype=np.int64)])
    y_score = np.concatenate([pos, neg])
    fpr, tpr, thresholds = compute_roc_curve(y_true, y_score, drop_intermediate=drop_intermediate)
    frr = 1.0 - tpr
    return fpr, frr, thresholds


def plot_det_curve(
    curves: Dict[str, Tuple[np.ndarray, np.ndarray]],
    output_path: str,
    title: str = "DET Curve (CtrSVDD)",
    max_points: int = 2000,
) -> str:
    """Vẽ và lưu biểu đồ đường DET trên trục probit chuẩn sinh trắc học.

    `curves`: dict `{nhãn_đường: (pos_scores, neg_scores)}`.
    Import `matplotlib` cục bộ để không yêu cầu `matplotlib` trong môi trường CI nhẹ.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    tick_probs = np.array([0.001, 0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2, 0.4, 0.5])
    tick_locs = normal_deviate(tick_probs)
    tick_labels = ["0.1", "0.2", "0.5", "1", "2", "5", "10", "20", "40", "50"]

    fig, ax = plt.subplots(figsize=(6.8, 6.2))

    # Đường chéo EER (FAR == FRR)
    ax.plot(
        [tick_locs[0], tick_locs[-1]],
        [tick_locs[0], tick_locs[-1]],
        linestyle="--",
        color="gray",
        linewidth=1.0,
        alpha=0.7,
        label="EER line (FAR = FRR)",
    )

    for name, (pos_scores, neg_scores) in curves.items():
        far, frr, _ = compute_det_curve(pos_scores, neg_scores, drop_intermediate=True)
        eer = compute_eer(pos_scores, neg_scores)
        if far.size > max_points:
            step_idx = np.linspace(0, far.size - 1, max_points, dtype=np.int64)
            far = far[step_idx]
            frr = frr[step_idx]
        x = normal_deviate(far, eps=1e-4)
        y = normal_deviate(frr, eps=1e-4)
        ax.plot(x, y, linewidth=1.8, label=f"{name} (EER = {eer * 100:.2f}%)")

    ax.set_xticks(tick_locs)
    ax.set_xticklabels(tick_labels)
    ax.set_yticks(tick_locs)
    ax.set_yticklabels(tick_labels)
    ax.set_xlim(tick_locs[0], tick_locs[-1])
    ax.set_ylim(tick_locs[0], tick_locs[-1])
    ax.set_xlabel("False Accept Rate — FAR (%)")
    ax.set_ylabel("False Reject Rate — FRR (%)")
    ax.set_title(title)
    ax.grid(True, which="both", linestyle=":", alpha=0.6)
    ax.legend(loc="upper right", frameon=True)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)
    return output_path


def compute_eer_by_attack(
    scores: Sequence[float],
    labels: Sequence[int],
    attack_ids: Sequence[str],
    attack_list: Optional[Sequence[str]] = None,
    prior: float = 0.5,
    cost_fn: float = 1.0,
    drop_intermediate: bool = True,
) -> Dict[str, Dict[str, float]]:
    """Tính EER và minDCF riêng cho từng loại tấn công so với toàn bộ mẫu bona fide.

    Đối chiếu với quy trình đánh giá từng `atkID` (`A09`..`A13`) trong `EER_minDCF.py`.
    """
    score_arr = np.asarray(scores, dtype=np.float64).ravel()
    label_arr = np.asarray(labels, dtype=np.int64).ravel()
    atk_arr = np.asarray(attack_ids, dtype=object).ravel()

    if not (score_arr.size == label_arr.size == atk_arr.size):
        raise ValueError("scores, labels và attack_ids phải có cùng độ dài.")

    bonafide_scores = score_arr[label_arr == 1]
    if bonafide_scores.size == 0:
        raise ValueError("Không tìm thấy mẫu bona fide (label == 1).")

    if attack_list is None:
        spoof_atks = sorted({str(a) for a in atk_arr[label_arr == 0] if str(a) != "-"})
    else:
        spoof_atks = list(attack_list)

    breakdown: Dict[str, Dict[str, float]] = {}
    for atk in spoof_atks:
        spoof_scores = score_arr[(label_arr == 0) & (atk_arr == atk)]
        if spoof_scores.size == 0:
            continue
        eer, thr = compute_eer(
            bonafide_scores,
            spoof_scores,
            return_threshold=True,
            drop_intermediate=drop_intermediate,
        )
        mindcf = compute_mindcf(
            bonafide_scores,
            spoof_scores,
            prior=prior,
            cost_fn=cost_fn,
            drop_intermediate=drop_intermediate,
        )
        breakdown[atk] = {
            "eer": eer,
            "eer_percent": eer * 100.0,
            "threshold": thr,
            "mindcf": mindcf,
            "n_bonafide": float(bonafide_scores.size),
            "n_spoof": float(spoof_scores.size),
        }
    return breakdown


class SpoofingMetrics(ABC):
    """Stage 6 (Abstract): Khuôn mẫu tính chỉ số đánh giá (EER và minDCF).

    Input:
        pos_scores (np.ndarray): Điểm dự đoán lớp bonafide (`label == 1`),
            shape `(N_pos,)`, với `N_pos = None` (động theo số mẫu thật).
        neg_scores (np.ndarray): Điểm dự đoán lớp spoof (`label == 0`),
            shape `(N_neg,)`, với `N_neg = None` (động theo số mẫu giả).
    Output:
        Tuple[float, float]: `(eer, mindcf)` — hai giá trị số thực vô hướng.
    """

    @abstractmethod
    def compute_eer(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        ...

    @abstractmethod
    def compute_mindcf(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        prior: float = 0.5,
        cost_fn: float = 1.0,
    ) -> float:
        ...

    @abstractmethod
    def evaluate(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
        ...


class DefaultSpoofingMetrics(SpoofingMetrics):
    """Stage 6 (Default Mock): Trả về `(0.0, 0.0)` đúng định dạng đầu ra."""

    def compute_eer(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        return 0.0

    def compute_mindcf(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        prior: float = 0.5,
        cost_fn: float = 1.0,
    ) -> float:
        return 0.0

    def evaluate(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
        return self.compute_eer(pos_scores, neg_scores), self.compute_mindcf(pos_scores, neg_scores)


class EERMinDCFMetrics(SpoofingMetrics):
    """Stage 6 (Implementation): Tính EER, minDCF, FAR/FRR, TAR@FAR và DET.

    Tương thích hoàn toàn với `SpoofingMetrics` trong pipeline chung và cấu hình
    `"kind": "eer_mindcf"` trong `config/nes2net_x.json`.
    """

    def __init__(
        self,
        prior: float = 0.5,
        cost_fn: float = 1.0,
        cost_fp: float = 1.0,
        drop_intermediate: bool = True,
    ) -> None:
        self.prior = float(prior)
        self.cost_fn = float(cost_fn)
        self.cost_fp = float(cost_fp)
        self.drop_intermediate = bool(drop_intermediate)

    def compute_eer(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
        return float(
            compute_eer(
                pos_scores,
                neg_scores,
                return_threshold=False,
                drop_intermediate=self.drop_intermediate,
            )
        )

    def compute_eer_with_threshold(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
    ) -> Tuple[float, float]:
        eer, thr = compute_eer(
            pos_scores,
            neg_scores,
            return_threshold=True,
            drop_intermediate=self.drop_intermediate,
        )
        return float(eer), float(thr)

    def compute_mindcf(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        prior: Optional[float] = None,
        cost_fn: Optional[float] = None,
    ) -> float:
        p = self.prior if prior is None else float(prior)
        cfn = self.cost_fn if cost_fn is None else float(cost_fn)
        return compute_mindcf(
            pos_scores,
            neg_scores,
            prior=p,
            cost_fn=cfn,
            cost_fp=self.cost_fp,
            drop_intermediate=self.drop_intermediate,
        )

    def compute_far_frr(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        threshold: float,
    ) -> Tuple[float, float]:
        return compute_far_frr(pos_scores, neg_scores, threshold)

    def compute_tar_at_far(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
        far_targets: Iterable[float] = (0.05, 0.01, 0.001),
        dev_pos_scores: Optional[np.ndarray] = None,
        dev_neg_scores: Optional[np.ndarray] = None,
    ) -> Dict[float, Dict[str, Union[float, str]]]:
        return compute_tar_at_far(
            pos_scores=pos_scores,
            neg_scores=neg_scores,
            far_targets=far_targets,
            dev_pos_scores=dev_pos_scores,
            dev_neg_scores=dev_neg_scores,
        )

    def compute_det_curve(
        self,
        pos_scores: np.ndarray,
        neg_scores: np.ndarray,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        return compute_det_curve(pos_scores, neg_scores)

    def evaluate(self, pos_scores: np.ndarray, neg_scores: np.ndarray) -> Tuple[float, float]:
        return (
            self.compute_eer(pos_scores, neg_scores),
            self.compute_mindcf(pos_scores, neg_scores),
        )


def create_metrics(kind: str = "default", **kwargs) -> SpoofingMetrics:
    """Factory tạo instance cho Stage 6 (`SpoofingMetrics`)."""
    registry = {
        "default": DefaultSpoofingMetrics,
        "eer_mindcf": EERMinDCFMetrics,
    }
    if kind not in registry:
        raise ValueError(f"Unknown SpoofingMetrics kind: {kind!r}. Available: {list(registry)}")
    return registry[kind](**kwargs)
