import unittest
import torch
import torch.nn.functional as F

from src.stage5_loss import (
    BinaryFocalLoss,
    BinaryFocalLossImpl,
    DefaultBinaryFocalLoss,
    create_loss,
)


class TestBinaryFocalLoss(unittest.TestCase):
    """Test cho Stage 5: BinaryFocalLoss (`DefaultBinaryFocalLoss` & `BinaryFocalLossImpl`)."""

    def test_factory_and_inheritance(self) -> None:
        criterion = create_loss("default")
        self.assertIsInstance(criterion, BinaryFocalLoss)
        self.assertIsInstance(criterion, DefaultBinaryFocalLoss)

        for kind in ("binary_focal", "focal"):
            real_crit = create_loss(kind, gamma=2.0, alpha=0.25, use_logits=True)
            self.assertIsInstance(real_crit, BinaryFocalLoss)
            self.assertIsInstance(real_crit, BinaryFocalLossImpl)

        with self.assertRaises(ValueError):
            create_loss("unknown_kind")

    def test_loss_scalar_and_backward(self) -> None:
        criterion = create_loss("default")
        logits = torch.ones((4, 1), dtype=torch.float32, requires_grad=True)
        targets = torch.full((4, 1), 0.95, dtype=torch.float32)
        loss = criterion(logits, targets)

        self.assertEqual(tuple(loss.shape), ())
        self.assertEqual(loss.dtype, torch.float32)
        loss.backward()
        self.assertIsNotNone(logits.grad)

    def test_binary_focal_matches_author_formula_logits_and_probs(self) -> None:
        torch.manual_seed(7)
        logits = torch.randn((8, 1), dtype=torch.float32, requires_grad=True)
        targets = torch.tensor(
            [[0.95], [0.05], [0.95], [0.05], [1.0], [0.0], [0.95], [0.05]],
            dtype=torch.float32,
        )

        criterion = create_loss("binary_focal", gamma=2.0, alpha=0.25, use_logits=True)
        loss = criterion(logits, targets)

        # Công thức đối chiếu từ Liu-Tianchi/Nes2Net/train.py
        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none")
        pt = torch.exp(-bce)
        expected = (0.25 * (1.0 - pt) ** 2.0 * bce).mean()

        self.assertEqual(tuple(loss.shape), ())
        self.assertTrue(torch.allclose(loss, expected, atol=1e-6))
        loss.backward()
        self.assertIsNotNone(logits.grad)
        self.assertTrue(torch.isfinite(logits.grad).all())

        # Trường hợp use_logits=False (đầu vào là xác suất trong [0, 1])
        probs = torch.sigmoid(logits.detach()).requires_grad_(True)
        crit_prob = create_loss("binary_focal", gamma=2.0, alpha=0.25, use_logits=False)
        loss_prob = crit_prob(probs, targets)
        bce_prob = F.binary_cross_entropy(probs, targets, reduction="none")
        pt_prob = torch.exp(-bce_prob)
        expected_prob = (0.25 * (1.0 - pt_prob) ** 2.0 * bce_prob).mean()
        self.assertTrue(torch.allclose(loss_prob, expected_prob, atol=1e-6))
        loss_prob.backward()
        self.assertIsNotNone(probs.grad)

    def test_reductions_and_validation(self) -> None:
        logits = torch.tensor([[2.0], [-1.0], [0.5], [-0.5]], dtype=torch.float32)
        targets = torch.tensor([[0.95], [0.05], [0.95], [0.05]], dtype=torch.float32)

        loss_none = BinaryFocalLossImpl(reduction="none")(logits, targets)
        loss_sum = BinaryFocalLossImpl(reduction="sum")(logits, targets)
        loss_mean = BinaryFocalLossImpl(reduction="mean")(logits, targets)

        self.assertEqual(tuple(loss_none.shape), (4, 1))
        self.assertTrue(torch.allclose(loss_sum, loss_none.sum(), atol=1e-6))
        self.assertTrue(torch.allclose(loss_mean, loss_none.mean(), atol=1e-6))

        with self.assertRaises(ValueError):
            BinaryFocalLossImpl(gamma=-0.1)
        with self.assertRaises(ValueError):
            BinaryFocalLossImpl(alpha=0.0)
        with self.assertRaises(ValueError):
            BinaryFocalLossImpl(alpha=1.5)
        with self.assertRaises(ValueError):
            BinaryFocalLossImpl(reduction="invalid")  # type: ignore[arg-type]
        with self.assertRaises(ValueError):
            loss_fn = BinaryFocalLossImpl()
            loss_fn(torch.ones((4, 1)), torch.ones((4,)))


if __name__ == "__main__":
    unittest.main()
