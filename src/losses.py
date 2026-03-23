"""
Loss functions for training and knowledge distillation.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def cross_entropy_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    """Standard cross-entropy loss."""
    return F.cross_entropy(logits, targets)


def kl_divergence_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """
    Knowledge distillation loss: KL(student || teacher) with temperature scaling.
    Both logits are softened by temperature T.
    """
    soft_student = F.log_softmax(student_logits / temperature, dim=1)
    soft_teacher = F.softmax(teacher_logits / temperature, dim=1)
    return F.kl_div(soft_student, soft_teacher, reduction="batchmean") * (temperature ** 2)


def distillation_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    temperature: float = 4.0,
) -> torch.Tensor:
    """Alias for KL divergence distillation loss."""
    return kl_divergence_loss(student_logits, teacher_logits, temperature)


def combined_distill_loss(
    student_logits: torch.Tensor,
    teacher_logits: torch.Tensor,
    labels_b: torch.Tensor,
    labels_a: torch.Tensor = None,
    alpha: float = 0.5,
    beta: float = 0.3,
    gamma: float = 0.2,
    temperature: float = 4.0,
    ce_on_b: bool = True,
    ce_on_a: bool = True,
    kd_on_a: bool = True,
) -> tuple:
    """
    Combined loss for distillation fine-tuning.
    Returns (total_loss, loss_dict) where loss_dict has component breakdown.
    """
    loss_dict = {}
    total = 0.0

    if ce_on_b and labels_b is not None:
        ce_b = F.cross_entropy(student_logits, labels_b)
        loss_dict["ce_b"] = ce_b.item()
        total = total + alpha * ce_b

    if ce_on_a and labels_a is not None:
        ce_a = F.cross_entropy(student_logits, labels_a)
        loss_dict["ce_a"] = ce_a.item()
        total = total + gamma * ce_a

    if kd_on_a and teacher_logits is not None:
        kd = kl_divergence_loss(student_logits, teacher_logits, temperature)
        loss_dict["kd"] = kd.item()
        total = total + beta * kd

    loss_dict["total"] = total.item() if isinstance(total, torch.Tensor) else total
    return total, loss_dict
