"""
Helper functions for processing meshes. Used for preprocessing and reconstruction.
"""

from collections.abc import Sequence
import numpy as np
import torch
import torch.nn.functional as F
import trimesh
import isoext as ix
from pathlib import Path

from naive_sequence import SDF


def remove_double_sided(mesh: trimesh.Trimesh) -> trimesh.Trimesh:
    """Some targets (e.g. sofa) are double-sided: every face appears twice with opposite
    orientation, so face normals and winding numbers cancel. Drops the duplicates and
    makes the orientation consistent. Returns the mesh unchanged if it has no duplicates.
    """
    _, keep = np.unique(np.sort(mesh.faces, axis=1), axis=0, return_index=True)
    if len(keep) == len(mesh.faces):
        return mesh
    mesh = trimesh.Trimesh(mesh.vertices, mesh.faces[np.sort(keep)], process=True)
    trimesh.repair.fix_normals(mesh, multibody=True)
    return mesh

def reconstruct_sdf(sdf: SDF, lower: Sequence[float], upper: Sequence[float], grid_resolution: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Reconstructs a mesh from an SDF. Cuda is required for this function due to isoext.

    Args:
        sdf (SDF): A function implementing isoext.sdf.SDFProtocol
        lower (tuple[float, float, float]): Lower sampling corner
        upper (tuple[float, float, float]): Upper sampling corner
        grid_resolution (int): Grid resolution on each axis

    Returns:
        (vertices: (N, 3), faces: (M, 3)): Reconstructed mesh
    """
    device = torch.device('cuda')
    dtype = torch.float32
    sdf_ix = sdf.to(device, dtype)
    
    grid = ix.UniformGrid([grid_resolution, grid_resolution, grid_resolution], lower, upper)
    grid.set_values(sdf_ix(grid.get_points()))
    
    intersection = ix.get_intersection(grid)
    points = ix.sdf.project_to_surface(sdf_ix, intersection.get_points())
    intersection.set_points(points)
    
    intersection.set_normals(ix.sdf.get_sdf_normal(sdf_ix, points))
    
    verts, faces = ix.dual_contouring(grid, intersection=intersection, clamp=False)
    
    return (verts.to(sdf.color), faces.to(sdf.color))


def resample_mesh(tris: torch.Tensor, tri_normals: torch.Tensor | None, num_samples: int):
    """Resamples points on the mesh surface uniformly by area

    Args:
        tris (torch.Tensor): (T, 3, 3) vertex positions
        tri_normals (torch.Tensor): (T, 3) triangle normals
    Returns:
        (torch.Tensor, torch.Tensor): resampled verts and normals
    """
    v0 = tris[:, 0]  # (T, 3)
    e1 = tris[:, 1] - v0
    e2 = tris[:, 2] - v0

    areas = 0.5 * torch.linalg.norm(torch.cross(e1, e2, dim=-1), dim=-1)  # (T,)
    idx = torch.multinomial(areas, num_samples=num_samples, replacement=True)

    r1 = torch.rand((num_samples, 1), device=tris.device, dtype=tris.dtype).sqrt()
    r2 = torch.rand((num_samples, 1), device=tris.device, dtype=tris.dtype)
    points: torch.Tensor = v0[idx] + r1*(1.0 - r2)*e1[idx] + (r1*r2)*e2[idx]

    if tri_normals is None:
        return points, None
    else:
        return points, tri_normals[idx]

def resample_mesh_edges(
    tris: torch.Tensor,
    tri_normals: torch.Tensor,
    num_samples: int,
    angle_power: float,
    tol: float = 1e-6,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Resamples points strictly along mesh edges, weighted by edge length and dihedral angle.

    Args:
        tris (torch.Tensor): (T, 3, 3) vertex positions
        tri_normals (torch.Tensor): (T, 3) triangle normals
        num_samples (int): Number of points to sample
        angle_power (float): Exponent applied to dihedral angle (higher = stronger sharp-edge bias)
        tol (float): Spatial tolerance for welding shared edge vertices
    Returns:
        (torch.Tensor, torch.Tensor): resampled edge verts (num_samples, 3) and bisector normals (num_samples, 3)
    """
    T = tris.shape[0]
    device, dtype = tris.device, tris.dtype

    # Extract all 3*T directed half-edges: (3T, 2, 3)
    half_edges = torch.stack(
        [tris[:, [0, 1]], tris[:, [1, 2]], tris[:, [2, 0]]], dim=1
    ).reshape(-1, 2, 3)

    # Quantize and canonicalize endpoint order so shared edges get identical keys
    q_edges = torch.round(half_edges / tol).to(torch.int64)
    a, b = q_edges[:, 0], q_edges[:, 1]
    swap = (
        (a[:, 0] > b[:, 0])
        | ((a[:, 0] == b[:, 0]) & (a[:, 1] > b[:, 1]))
        | ((a[:, 0] == b[:, 0]) & (a[:, 1] == b[:, 1]) & (a[:, 2] > b[:, 2]))
    )
    q_edges = torch.where(swap[:, None, None], q_edges.flip(1), q_edges)

    _, inv, counts = torch.unique(
        q_edges.reshape(3 * T, 6), dim=0, return_inverse=True, return_counts=True
    )

    # Locate the first and second half-edge incident to each unique edge
    order = torch.argsort(inv, stable=True)
    sorted_inv = inv[order]
    first_mask = torch.ones_like(sorted_inv, dtype=torch.bool)
    first_mask[1:] = sorted_inv[1:] != sorted_inv[:-1]

    first_pos = first_mask.nonzero(as_tuple=True)[0]
    first_he = order[first_pos]
    second_pos = (first_pos + 1).clamp_max(3 * T - 1)
    second_he = torch.where(counts >= 2, order[second_pos], first_he)

    # Dihedral angle between adjacent faces (treat open boundary edges as 90 deg)
    norm_tri = F.normalize(tri_normals, dim=-1)
    n1 = norm_tri[first_he // 3]
    n2 = norm_tri[second_he // 3]
    angle = torch.acos((n1 * n2).sum(dim=-1).clamp(-1.0, 1.0))
    angle = torch.where(counts == 1, 0.5 * torch.pi, angle)

    p0 = half_edges[first_he, 0]
    p1 = half_edges[first_he, 1]
    lengths = torch.linalg.norm(p1 - p0, dim=-1)

    weights = lengths * (angle ** angle_power)
    if weights.sum() <= 0:
        weights = lengths

    edge_idx = torch.multinomial(weights, num_samples=num_samples, replacement=True)
    t = torch.rand((num_samples, 1), device=device, dtype=dtype)
    points = p0[edge_idx] + t * (p1[edge_idx] - p0[edge_idx])

    # Unit bisector normal along the edge (falls back to n1 on 180-degree double-sided creases)
    bisector = n1[edge_idx] + n2[edge_idx]
    b_norm = torch.linalg.norm(bisector, dim=-1, keepdim=True)
    normals = torch.where(b_norm > 1e-6, bisector / b_norm.clamp_min(1e-6), n1[edge_idx])

    return points, normals