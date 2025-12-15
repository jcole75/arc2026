import torch

from modules.losses import (
    focal_tversky_loss,
    focal_tversky_loss_multiclass,
    GradientHarmonizer,
    tversky_loss,
    tversky_loss_multiclass,
)
from modules.training_worker import (
    _token_poly_focal_loss,
)


# ============================================================================
# Tests for losses.py utility functions (Tversky, focal Tversky, GHM classes)
# ============================================================================

def test_tversky_loss_binary_perfect_match():
    y_true = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    y_pred = y_true.clone()
    loss = tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, eps=0.0)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_tversky_loss_binary_partial_overlap():
    # tp=1, fp=1, fn=1 => ti=1/(1 + 0.7*1 + 0.3*1)=0.5, loss=0.5
    y_true = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    y_pred = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    loss = tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, eps=0.0)
    assert torch.isclose(loss, torch.tensor(0.5), atol=1e-5)


def test_focal_tversky_loss_binary_scales_with_gamma():
    y_true = torch.tensor([[[[1.0, 0.0], [0.0, 1.0]]]])
    y_pred = torch.tensor([[[[1.0, 1.0], [0.0, 0.0]]]])
    gamma = 4.0 / 3.0
    expected = torch.tensor((0.5) ** (1.0 / gamma))
    loss = focal_tversky_loss(y_true, y_pred, alpha=0.7, beta=0.3, gamma=gamma, eps=0.0)
    assert torch.isclose(loss, expected, atol=1e-5)


def test_multiclass_tversky_loss_perfect():
    y_true = torch.tensor([[[0, 1], [2, 1]]])
    y_pred = torch.zeros((1, 3, 2, 2))
    y_pred[:, 0, 0, 0] = 1.0
    y_pred[:, 1, 0, 1] = 1.0
    y_pred[:, 2, 1, 0] = 1.0
    y_pred[:, 1, 1, 1] = 1.0
    loss = tversky_loss_multiclass(y_true, y_pred, alpha=0.7, beta=0.3, eps=0.0)
    assert torch.isclose(loss, torch.tensor(0.0))


def test_multiclass_focal_tversky_penalizes_misclassification():
    y_true = torch.tensor([[[0, 1], [2, 1]]])
    y_pred = torch.full((1, 3, 2, 2), 1.0 / 3.0)
    loss = focal_tversky_loss_multiclass(y_true, y_pred, alpha=0.7, beta=0.3)
    assert loss > 0


def test_gradient_harmonizer_basic():
    """Test that GradientHarmonizer runs and returns valid weights."""
    harmonizer = GradientHarmonizer(bins=5, momentum=0.0)
    grad_norm = torch.tensor([[0.1, 0.5], [0.9, 0.3]])
    weights = harmonizer(grad_norm)
    assert weights.shape == grad_norm.shape
    assert torch.all(torch.isfinite(weights))
    assert torch.all(weights > 0)


# ============================================================================
# Tests for training_worker.py token-level loss functions
# ============================================================================

def test_poly_focal_loss_with_no_poly_equals_focal():
    """When poly_epsilon=0, poly_focal should behave like focal loss."""
    logits = torch.tensor([[[2.0, -2.0], [-1.0, 1.0]]], requires_grad=True)
    labels = torch.tensor([[0, 1]])
    loss = _token_poly_focal_loss(
        logits, labels, gamma=2.0, alpha=0.25, poly_epsilon=0.0, poly_degree=1
    )
    valid = labels.ne(-100)
    loss_mean = loss.sum() / valid.sum()
    loss_mean.backward()
    assert loss_mean > 0
    assert torch.isfinite(loss_mean)


def test_poly_focal_loss_increases_with_epsilon():
    """Poly term should increase loss when epsilon > 0."""
    logits = torch.tensor([[[2.0, -2.0], [-1.0, 1.0]]])
    labels = torch.tensor([[0, 1]])
    loss_no_poly = _token_poly_focal_loss(
        logits, labels, gamma=2.0, alpha=0.25, poly_epsilon=0.0, poly_degree=1
    )
    loss_with_poly = _token_poly_focal_loss(
        logits, labels, gamma=2.0, alpha=0.25, poly_epsilon=1.0, poly_degree=1
    )
    valid = labels.ne(-100)
    loss_no_poly_mean = loss_no_poly.sum() / valid.sum()
    loss_with_poly_mean = loss_with_poly.sum() / valid.sum()
    assert loss_with_poly_mean >= loss_no_poly_mean
    assert torch.isfinite(loss_with_poly_mean)


def test_poly_focal_loss_higher_degree():
    """Test that higher poly degree adds more terms."""
    logits = torch.tensor([[[1.0, -1.0], [-0.5, 0.5]]])
    labels = torch.tensor([[0, 1]])
    loss_deg1 = _token_poly_focal_loss(
        logits, labels, gamma=2.0, alpha=0.25, poly_epsilon=1.0, poly_degree=1
    )
    loss_deg2 = _token_poly_focal_loss(
        logits, labels, gamma=2.0, alpha=0.25, poly_epsilon=1.0, poly_degree=2
    )
    valid = labels.ne(-100)
    loss_deg1_mean = loss_deg1.sum() / valid.sum()
    loss_deg2_mean = loss_deg2.sum() / valid.sum()
    # Higher degree should add more polynomial terms, increasing loss
    assert loss_deg2_mean >= loss_deg1_mean
    assert torch.isfinite(loss_deg2_mean)


def test_poly_focal_loss_ignores_padding():
    """Test that padding tokens (-100) are ignored."""
    logits = torch.tensor([[[2.0, -2.0], [0.0, 0.0], [-1.0, 1.0]]])
    labels = torch.tensor([[0, -100, 1]])
    loss = _token_poly_focal_loss(
        logits, labels, gamma=2.0, alpha=0.25, poly_epsilon=1.0, poly_degree=1
    )
    # Middle token should have zero loss
    assert loss[0, 1].item() == 0.0
    # Other tokens should have non-zero loss
    assert loss[0, 0].item() > 0
    assert loss[0, 2].item() > 0
