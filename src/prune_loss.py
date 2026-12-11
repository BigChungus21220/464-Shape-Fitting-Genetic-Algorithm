"""Greedy SDF node pruning by training loss.

Drops nodes whose removal does not raise the loss by more than a small tolerance.
The loss is the one Population.evaluate computes, minus the smoothing and node
count regularization terms, so pieces that the fitness function cannot see
(disconnected pieces, needles away from the target samples) are removed.
"""

import math
from collections.abc import Callable

import torch

from config import cfg
from model import SDF
from utils import charbonnier_loss


def sdf_loss_no_regularization(sdf: SDF, verts: torch.Tensor, normals: torch.Tensor | None) -> float:
    """Loss of one SDF on the target samples (verts, normals: (1, V, 3)).

    Matches Population.evaluate without the smoothing and node count terms.
    """
    use_normal = cfg.loss.normal_weight > 0.0
    with torch.set_grad_enabled(use_normal):
        p = verts[0].detach().clone().requires_grad_(use_normal)
        d = sdf(p) # (V,)
        loss = charbonnier_loss(d, cfg.loss.charbonnier_eps).mean()
        if use_normal:
            assert normals is not None
            (grad,) = torch.autograd.grad(d.sum(), p)
            n = grad/torch.sqrt(torch.sum(torch.square(grad), dim=-1, keepdim=True) + 1e-12)
            loss = loss + cfg.loss.normal_weight*torch.sum(1.0 - (n*normals[0]).sum(dim=-1))
    return loss.item()


def prune_nodes(
    sdf: SDF,
    verts: torch.Tensor,
    normals: torch.Tensor | None,
    tol: float = 0.01,
    max_passes: int = 2,
    log: Callable[[str], None] = lambda s: None,
) -> tuple[SDF, list[int]]:
    """Removes nodes that do not contribute to the loss.

    A node is removed if the loss without it is <= baseline * (1 + tol). The
    threshold is fixed against the *original* SDF, so total degradation is bounded
    however many nodes are removed.

    Nodes are tried last to first (the most recently added are the likeliest junk),
    repeating up to max_passes times while removals keep succeeding. Node 0 is
    never removed: it is the base of the sdf, and promoting another node to the
    base would change what its sign means (mutate_structure follows the same rule).

    Args:
        sdf (SDF): SDF to prune
        verts (torch.Tensor): (1, V, 3) target samples
        normals (torch.Tensor | None): (1, V, 3) target normals, required if cfg.loss.normal_weight > 0
        tol (float): allowed relative increase in loss
        max_passes (int): maximum sweeps over the node list
        log: called with a message for every removed node

    Returns:
        (pruned SDF, original indices of removed nodes in removal order)
    """
    base = sdf_loss_no_regularization(sdf, verts, normals)
    if not math.isfinite(base):
        raise ValueError("baseline loss is not finite, so there is nothing to compare against")
    max_loss = base*(1 + tol)

    nodes = list(sdf.nodes)
    ids = list(range(len(nodes))) # original index of each remaining node
    removed: list[int] = []

    for j in range(max_passes):
        changed = False
        for i in reversed(range(1, len(nodes))):
            trial = SDF(nodes[:i] + nodes[i + 1:], sdf.color)
            if not (sdf_loss_no_regularization(trial, verts, normals) <= max_loss): # also rejects nan
                continue
            log(f"removed node {ids[i]} ({len(nodes) - 1} remaining)")
            removed.append(ids.pop(i))
            nodes.pop(i)
            changed = True
        if not changed:
            break

    return SDF(nodes, sdf.color), removed