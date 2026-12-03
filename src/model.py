# crossover / mutation operators, gene definitions

import random
from dataclasses import dataclass
from collections.abc import Callable
from typing import cast, Any, Self
import torch
import inspect
import torch.nn.functional as F
import isoext as ix

from config import cfg
from sdf import sdUnion, sdBox, sdRingSegment, sdSegment, sdCappedCylinder, sdCappedCone, sdPoint, SdfType
from utils import quat_random, quat_multiply, quat_apply, unique_indices, charbonnier_loss

# functions taking a (B, V, 3) tensor of sample points, and n_params (B, 1, 1) tensors of input params returning a (B, V) tensor
# function, n_params pairs
SDF_FUNCS: list[tuple[SdfType, int]] = [(func, len(inspect.signature(func).parameters) - 1) for func in [
    sdBox,
    sdRingSegment,
    sdSegment,
    sdCappedCylinder,
    sdCappedCone,
    sdPoint
]]
MAX_PARAMS = max(n for _, n in SDF_FUNCS)
COLOR_DIM = 8
COLOR_MUT = 0.01
GRAD_DESC_FIELDS = ("rotations", "translations", "inflates", "smoothings", "params")


@dataclass
class SDFNode(ix.sdf.SDFProtocol):
    func: SdfType
    id: torch.Tensor # (1,)
    rotation: torch.Tensor # (1, 1, 4)
    translation: torch.Tensor # (1, 1, 3)
    inflate: torch.Tensor # (1, 1)
    smoothing: torch.Tensor # (1, 1)
    sign: torch.Tensor # (1, 1)
    params: torch.Tensor # (1, C, 1, 1)
    
    def __call__(self, p: torch.Tensor):
        transformed = quat_apply(self.rotation, p) - self.translation
        return (self.func(transformed, *self.params.unbind(1)) - self.inflate.abs())
    
    def to(self, to: torch.device | torch.dtype | None, other: torch.device | torch.dtype | None = None):
        device = to if isinstance(to, torch.device) else (other if isinstance(other, torch.device) or other is None else None)
        dtype = to if isinstance(to, torch.dtype) else (other if isinstance(other, torch.dtype) or other is None else None)
        return SDFNode(
            self.func,
            self.id.to(device=device, dtype=dtype),
            self.rotation.to(device=device, dtype=dtype),
            self.translation.to(device=device, dtype=dtype),
            self.inflate.to(device=device, dtype=dtype),
            self.smoothing.to(device=device, dtype=dtype),
            self.sign.to(device=device, dtype=dtype),
            self.params.to(device=device, dtype=dtype)
        )
        
    def remap(self, target_func: SdfType) -> Self:
        """Converts `self.func` to `target_func` using the best-fit geometric mapping."""
        from sdf_mappings import SHAPE_MAPPERS
        
        if self.func is target_func:
            return self
        
        return SHAPE_MAPPERS[(self.func, target_func)](self) # type: ignore

    def serialize(self):
        func_name = self.func.__name__
        return {
            "type": func_name,
            "id": self.id.tolist(),
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "inflate": self.inflate.tolist(),
            "smoothing": self.smoothing.tolist(),
            "sign": self.sign.tolist(),
            "params": self.params.tolist()
        }
    
    @classmethod
    def deserialize(cls, dict: dict[str, Any], device: torch.device | str, dtype: torch.dtype):
        func = next((func for func, n_params in SDF_FUNCS if func.__name__ == dict["type"]), None)
        if func is None:
            raise ValueError(f"No function matching type '{dict["type"]}'")
        dev = torch.device(device)
        
        id = torch.tensor(dict["id"], device=dev, dtype=dtype)
        rotation = torch.tensor(dict["rotation"], device=dev, dtype=dtype)
        translation = torch.tensor(dict["translation"], device=dev, dtype=dtype)
        inflate = torch.tensor(dict["inflate"], device=dev, dtype=dtype)
        smoothing = torch.tensor(dict["smoothing"], device=dev, dtype=dtype)
        sign = torch.tensor(dict["sign"], device=dev, dtype=dtype)
        params = torch.tensor(dict["params"], device=dev, dtype=dtype)
        
        return cls(func, id, rotation, translation, inflate, smoothing, sign, params)
        

@dataclass
class SDF(ix.sdf.SDFProtocol):
    nodes: list[SDFNode]
    color: torch.Tensor # (COLOR_DIM,)
    
    def __call__(self, p: torch.Tensor):
        """Evaluates the function at verts, (..., 3) -> (...)"""
        p_flat = p.flatten(end_dim=-2).unsqueeze(0)
        sdf = self.nodes[0].sign*self.nodes[0](p_flat)
        for i in range(1, len(self.nodes)):
            node = self.nodes[i]

            sdf = node.sign*sdUnion(node.sign*sdf, node(p_flat), node.smoothing)
       
        return sdf.reshape(p.shape[:-1])
    
    def to(self, to: torch.device | torch.dtype | None, other: torch.device | torch.dtype | None = None):
        device = to if isinstance(to, torch.device) else (other if isinstance(other, torch.device) or other is None else None)
        dtype = to if isinstance(to, torch.dtype) else (other if isinstance(other, torch.dtype) or other is None else None)
        new_color = self.color.to(device=device, dtype=dtype)
        new_nodes: list[SDFNode] = []
        for node in self.nodes:
            new_nodes.append(node.to(device, dtype))
            
        return SDF(new_nodes, new_color)
    
    def serialize(self):
        """Converts to a json serializable object"""
        return {
            "nodes": [node.serialize() for node in self.nodes],
            "color": self.color.tolist()
        }
    
    @classmethod
    def deserialize(cls, dict: dict[str, Any], device: torch.device | str, dtype: torch.dtype):
        """Converts from a json object to an SDF"""
        dev = torch.device(device)
        return cls(
            [SDFNode.deserialize(node_dict, device, dtype) for node_dict in dict["nodes"]],
            torch.tensor(dict["color"], device=dev, dtype=dtype)
        )



# ^ does that, but more and harder
class Population:
    # P: population size
    # N: population node count
    # C: number of color dimensions
    # V: number of model vertices
    # M: max param count
    
    device: torch.device
    dtype: torch.dtype
    
    population: list[torch.Tensor] # [P,] arr of tensor, node indices
    node_counts: torch.Tensor # (P,) int, node count of each individual
    node_to_indiv: torch.Tensor # (N,) int, map back to population from nodes
    colors: torch.Tensor # (P, C) float, individual "colors", tracks speciation

    func_ids: torch.Tensor # (N,) int, function id for each node
    ids: torch.Tensor # (N,) float, node ids, tracks unique genes
    rotations: torch.Tensor # (N, 1, 4) float, quaternion rotation applied to input points
    translations: torch.Tensor # (N, 1, 3) float, offset applied to input points
    inflates: torch.Tensor # (N, 1) float, offset applied to the zero of the sdf
    smoothings: torch.Tensor # (N, 1) float, smoothing factors to apply
    signs: torch.Tensor # (N, 1) float {-1, 1}, whether each node is additive or subtractive
    # `a (-) b = -(a (+) -b)`, where `a` and `b` are sdfs, and `(+)` and `(-)` are sdf union and sdf subtraction
    
    params: torch.Tensor # (N, M, 1, 1) params for each function (not all are used for every function type)
    
    
    def train(self, verts: torch.Tensor, callback: Callable[[int, int, int, torch.Tensor, torch.Tensor, torch.Tensor, list[SDF]], None], normals: torch.Tensor | None = None):

        """Main training loop

        Args:
            verts (torch.Tensor): Target model to match (1, V, 3)
            normals (torch.Tensor): Target model to match (1, V, 3)
            callback (Callable[...]): Callback function
        """
        
        P = len(self.population)
        
        species_labels = torch.arange(P, device=self.device, dtype=torch.int64) # (P,) species index for each individual
        species_colors = self.colors.clone() # (S, C), species color per species, sorted by fitness of best member
        species_reps = species_labels.clone() # (S,) population index of best member of each species
        
        for i in range(cfg.train.n_iter):
            if cfg.train.refine and i % cfg.train.refine.refine_every == 0:
                # grad evals the final loss to decide which updates to keep, so we may as well reuse it
                loss = self.grad_desc(verts, cfg.train.refine.refine_steps, cfg.train.refine.refine_lr, normals)
            else:
                batches = self.gen_batches(cfg.setup.max_nodes_per_batch)
                if cfg.loss.normal_weight > 0:
                    loss = self.evaluate(verts, batches, normals).clamp_max(1e20)
                else:
                    loss = self.evaluate(verts, batches, deduplicate=True).clamp_max(1e20)
            
            # ranking based fitness
            order = torch.argsort(loss, descending=False, stable=True)
            fitness = torch.empty_like(loss)
            fitness[order] = torch.arange(P, 0, -1, device=loss.device, dtype=loss.dtype)
            
            # species tracking
            species_colors, species_labels, species_reps, species_counts = self.update_species(order, species_colors)
            
            # trigger callback
            callback(
                i+1, 
                P, 
                species_reps.numel(), 
                species_counts, 
                loss[species_reps[:cfg.report.summary_count]], 
                species_colors[:cfg.report.summary_count, :3].clip(0.0, 1.0), 
                [self.get_individual(i) for i in species_reps[:cfg.report.summary_count]]
            )
            
            # strategy to preserve diversity
            if cfg.train.fitness_sharing:
                fitness /= species_counts[species_labels].to(self.dtype)
            
            keep = species_reps[:cfg.train.keep_best]
            self.crossover(fitness, keep)
            # kept individuals are placed at population[:|keep|]
            self.mutate(keep=torch.arange(keep.numel()))
            if cfg.train.get("targeted"):
                self.targeted_mutate(verts, normals, skip=keep.numel())
    
    
    def update_species(self, fitness_order: torch.Tensor, colors: torch.Tensor):
        """Tracks species updates"""
        P = len(self.population)
        
        # match each individual to its nearest existing species
        dists = torch.cdist(colors, self.colors) # (S, P)
        species_distance, nearest_species = torch.min(dists, dim=0) # (P,), (P,)

        surviving_mask = species_distance < cfg.train.species_thresh
        new_idx = (~surviving_mask).nonzero(as_tuple=True)[0] # (N_new,)
        
        # compact surviving species IDs to contiguous [0, S_surv)
        surviving_old_ids = nearest_species[surviving_mask]
        _, compact_surviving_labels = torch.unique(surviving_old_ids, return_inverse=True)
        num_surviving = int(compact_surviving_labels.max().item()) + 1 if surviving_old_ids.numel() > 0 else 0

        species_labels = torch.empty(P, device=self.device, dtype=torch.int64)
        species_labels[surviving_mask] = compact_surviving_labels
        species_labels[new_idx] = num_surviving + torch.arange(
            new_idx.numel(), device=self.device, dtype=torch.int64
        )

        num_species = num_surviving + new_idx.numel()
        species_counts = torch.bincount(species_labels, minlength=num_species)

        # update species colors to the fittest member of each species
        ordered_species = species_labels[fitness_order]  # (P,)

        # Find the first occurrence of each species along `order`
        first_pos_in_order = torch.full((num_species,), P, device=self.device, dtype=torch.int64)
        first_pos_in_order.scatter_reduce_(0, ordered_species, torch.arange(P, device=self.device), reduce='amin')
        
        sorted_first_pos, old_to_new_species = torch.sort(first_pos_in_order)
        inv_map = torch.empty_like(old_to_new_species)
        inv_map[old_to_new_species] = torch.arange(num_species, device=self.device)

        # Population indices of representatives, ordered by fitness descending:
        reps = fitness_order[sorted_first_pos]  # (S,)

        colors = self.colors[reps]
        counts = species_counts[old_to_new_species]
        labels = inv_map[species_labels]
        
        return colors, labels, reps, counts
    
    
    def get_individual(self, idx: int | torch.Tensor):
        """Returns an individual sdf"""
        nodes = []
        for node in self.population[idx]:
            func, n_params = SDF_FUNCS[self.func_ids[node]]
            node_slice = slice(node, node+1)
            nodes.append(SDFNode(
                func, 
                self.ids[node_slice], 
                self.rotations[node_slice], 
                self.translations[node_slice], 
                self.inflates[node_slice], 
                self.smoothings[node_slice], 
                self.signs[node_slice],
                self.params[node_slice, :n_params]
            ))
        
        return SDF(nodes, self.colors[idx])
        
    
    def __init__(self, 
            std: float,
            p_add: float, 
            min_nodes: int, 
            max_nodes: int, 
            func_weights: list[float], 
            device: torch.device, 
            dtype: torch.dtype
        ):
        
        self.dtype = dtype
        self.device = device
        weights = torch.tensor(func_weights, device=self.device, dtype=dtype)
        
        # figure out how many nodes each individual has
        self.node_counts = torch.randint(min_nodes, max_nodes + 1, (cfg.train.pop_size,), device=self.device, dtype=torch.int64)
        counts_cpu = self.node_counts.tolist()
        self.node_to_indiv = torch.repeat_interleave(
            torch.arange(cfg.train.pop_size, device=self.device, dtype=torch.int64),
            self.node_counts,
        )
        N = self.node_to_indiv.shape[0]
        
        self.population = list(torch.split(torch.arange(N, device=self.device), counts_cpu))
        self.colors = torch.randn((cfg.train.pop_size, COLOR_DIM), device=self.device, dtype=self.dtype)
        
        # generate per node stuff
        self.func_ids = torch.multinomial(weights, N, replacement=True)
        self.ids = torch.rand((N,), device=self.device, dtype=self.dtype)
        self.rotations = quat_random(N, torch.pi, device=self.device, dtype=self.dtype)
        self.translations = torch.normal(0.0, std, (N, 1, 3), device=self.device, dtype=self.dtype)
        self.inflates = torch.normal(0.0, std, (N, 1),device=self.device, dtype=self.dtype)
        self.smoothings = torch.normal(0.0, std,(N, 1), device=self.device, dtype=self.dtype)
        self.signs = torch.where(torch.rand((N, 1)) < p_add, 1.0, -1.0).to(self.dtype).to(self.device)
        self.params = torch.normal(0.0, std, (N, MAX_PARAMS, 1, 1), device=self.device, dtype=self.dtype)


    def evaluate(
        self,
        verts: torch.Tensor,
        batches: list[torch.Tensor],
        target_normals: torch.Tensor | None = None,
        backward: bool = False,
        deduplicate: bool = False,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Returns the loss of each individual on input verts
        (1, V, 3) -> (P,)
        If `residual` (P, V) is given, it is filled with each individual's signed sdf at each vert.
        """
        use_normal = cfg.loss.normal_weight > 0.0
        if use_normal and deduplicate:
            raise ValueError("Set deduplicate=False when normal_weight > 0.")
        if use_normal and target_normals is None:
            raise ValueError("target_normals required for normal_weight > 0.")
        
        V = verts.shape[1]
        losses = torch.empty((len(self.population),), device=self.device, dtype=self.dtype)

        with torch.set_grad_enabled(backward or use_normal):
            for indiv_idx in batches:  # B -> P
                B = indiv_idx.shape[0]
                indivs = [self.population[i] for i in indiv_idx.tolist()]  # B -> (I -> N)

                bnodes = torch.cat(indivs)  # K -> N
                bcounts = self.node_counts[indiv_idx]  # (B,)
                boffsets = torch.cumsum(F.pad(bcounts[:-1], (1, 0)), dim=0)  # B -> K
                max_bcount = cast(int, bcounts.max().item())

                if deduplicate:
                    unique_to_bnodes, bnodes_to_unique = unique_indices(self.ids[bnodes])  # U -> K, K -> U
                    unique_to_nodes = bnodes[unique_to_bnodes]  # U -> N
                else:
                    bnodes_to_unique = None
                    unique_to_nodes = bnodes  # U == K

                U = unique_to_nodes.numel()
                func_ids = self.func_ids[unique_to_nodes]  # (U,)

                if use_normal:
                    # Independent (B, V, 3) input per individual so autograd does not sum across B
                    batch_verts = verts.expand(B, V, 3).clone().requires_grad_(True)
                    node_verts = batch_verts.repeat_interleave(bcounts, dim=0)  # (K, V, 3)
                else:
                    batch_verts = None
                    node_verts = verts  # (1, V, 3)

                transformed = quat_apply(self.rotations[unique_to_nodes], node_verts) - self.translations[unique_to_nodes]  # (U, V, 3)

                node_sdfs = torch.empty((U, V), device=self.device, dtype=self.dtype)  # (U, V)
                for f_id, (func, n_params) in enumerate(SDF_FUNCS):
                    local_idx = (func_ids == f_id).nonzero(as_tuple=True)[0]  # H -> U
                    if local_idx.numel() == 0:
                        continue

                    node_idx = unique_to_nodes[local_idx]  # H -> N
                    params = self.params[node_idx, :n_params].unbind(1)  # n_params x (H, 1, 1)
                    samples = transformed[local_idx]  # (H, V, 3)
                    node_sdfs[local_idx] = func(samples, *params)  # (H, V)

                inflated_sdfs = node_sdfs - self.inflates[unique_to_nodes].abs()

                # step over all indiv nodes at once
                first_idx = bnodes_to_unique[boffsets] if bnodes_to_unique is not None else boffsets
                # apply the first node's sign, matching SDF.__call__
                indiv_sdfs = self.signs[bnodes[boffsets]] * inflated_sdfs[first_idx]  # (B, V)

                for i in range(1, max_bcount):
                    valid_idx = (i < bcounts).nonzero(as_tuple=True)[0]  # B -> R
                    step_offsets = boffsets[valid_idx] + i  # R -> K
                    node_idx = bnodes[step_offsets]  # R -> N
                    s = self.signs[node_idx]
                    k = self.smoothings[node_idx]
                    sdf_idx = bnodes_to_unique[step_offsets] if bnodes_to_unique is not None else step_offsets
                    sdf = inflated_sdfs[sdf_idx]  # (R, V)

                    updated = s * sdUnion(s * indiv_sdfs[valid_idx], sdf, k)
                    indiv_sdfs = indiv_sdfs.index_copy(0, valid_idx, updated)
                    
                #####################
                # loss calculations #
                #####################
                
                if residual is not None:
                    residual[indiv_idx] = indiv_sdfs.detach()

                # sdf loss
                batch_loss = torch.mean(charbonnier_loss(indiv_sdfs, cfg.loss.charbonnier_eps), dim=1)
                
                # normal alignment loss
                if use_normal:
                    assert(target_normals is not None)
                    assert(batch_verts is not None)
                    
                    grads = torch.autograd.grad(
                        outputs=indiv_sdfs,
                        inputs=batch_verts,
                        grad_outputs=torch.ones_like(indiv_sdfs),
                        create_graph=backward,
                        retain_graph=backward,
                    )[0]  # (B, V, 3)

                    grad_norm = torch.sqrt(torch.sum(torch.square(grads), dim=-1) + 1e-12)  # (B, V)
                    normals = grads / grad_norm.unsqueeze(-1)
                    normal_error = torch.sum(1.0 - (normals*target_normals).sum(dim=-1), dim=1)
                    batch_loss += cfg.loss.normal_weight*normal_error
                
                # smoothing regularization
                if cfg.loss.smoothing_weight > 0:
                    batch_indiv = torch.repeat_interleave(
                        torch.arange(B, device=self.device, dtype=torch.int64), bcounts
                    )

                    # Effective smoothing per node (root node at boffsets[b] is never used in sdUnion)
                    node_k = self.smoothings[bnodes].squeeze(-1)  # (K,)
                    active_mask = torch.ones_like(node_k, dtype=torch.bool)
                    active_mask[boffsets] = False
                    active_k = torch.where(active_mask, node_k, 0.0)

                    num_ops = (bcounts - 1).clamp_min(1).to(self.dtype)  # (B,)
                    indiv_smooth = (
                        torch.zeros(B, device=self.device, dtype=self.dtype)
                        .index_add(0, batch_indiv, active_k.abs())
                        / num_ops
                    )

                    batch_loss = batch_loss + cfg.loss.smoothing_weight * indiv_smooth

                # node count regularization
                batch_loss *= 1 + 0.1*bcounts

                if backward:
                    batch_loss.sum().backward()
                losses[indiv_idx] = batch_loss.detach() if backward else batch_loss

        return losses


    def get_node(self, idx: int | torch.Tensor):
        node_slice = slice(idx, idx+1)
        func, n_params = SDF_FUNCS[self.func_ids[idx]]
        return SDFNode(
            func, 
            self.ids[node_slice], 
            self.rotations[node_slice], 
            self.translations[node_slice], 
            self.inflates[node_slice], 
            self.smoothings[node_slice], 
            self.signs[node_slice],
            self.params[node_slice, :n_params]
        )
        
    
    def set_node(self, idx: int | torch.Tensor, node: SDFNode):
        node_slice = slice(idx, idx+1)
        func_id, n_params = [(i, n_params) for i, (func, n_params) in enumerate(SDF_FUNCS) if func == node.func][0]
        self.func_ids[idx] = func_id
        self.ids[node_slice] = node.id
        self.rotations[node_slice] = node.rotation
        self.translations[node_slice] = node.translation
        self.inflates[node_slice] = node.inflate
        self.smoothings[node_slice] = node.smoothing
        self.signs[node_slice] = node.sign
        self.params[node_slice, :n_params] = node.params


    def grad_desc(
        self,
        verts: torch.Tensor,
        steps: int,
        lr: float,
        normals: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """
        Runs Adam on the continuous tensors listed in GRAD_DESC_FIELDS without node
        deduplication, keeping updates per individual only if loss improves.
        Returns updated losses.
        """
        batches = self.gen_batches(cfg.setup.max_nodes_per_batch)

        saved = {n: getattr(self, n).detach().clone() for n in GRAD_DESC_FIELDS}
        tensors = [getattr(self, n) for n in GRAD_DESC_FIELDS]

        for t in tensors:
            t.requires_grad_(True)
        opt = torch.optim.Adam(tensors, lr=lr, fused=(self.device.type == "cuda"))

        start_losses: torch.Tensor | None = None
        for step in range(steps):
            opt.zero_grad(set_to_none=True)
            losses = self.evaluate(verts, batches, normals, backward=True)
            if step == 0:
                start_losses = losses.clone()

            for t in tensors:
                if t.grad is not None:
                    t.grad.nan_to_num_(0.0, posinf=0.0, neginf=0.0)

            opt.step()
            with torch.no_grad():
                self.rotations.copy_(F.normalize(self.rotations, p=2, dim=-1))

        assert start_losses is not None

        for t in tensors:
            t.requires_grad_(False)
            t.grad = None

        # Accept-if-better per candidate
        with torch.no_grad():
            final = self.evaluate(verts, batches, normals, backward=False)
            worse = ~(final <= start_losses)            # NaN counts as worse
            node_worse = worse[self.node_to_indiv]      # (N,)

            for n in GRAD_DESC_FIELDS:
                getattr(self, n)[node_worse] = saved[n][node_worse]

            # Only assign new IDs to nodes that actually changed; preserve shared IDs on reverted individuals
            improved_nodes = (~node_worse).nonzero(as_tuple=True)[0]
            if improved_nodes.numel() > 0:
                self.ids[improved_nodes] = torch.rand((improved_nodes.numel(),), device=self.device, dtype=self.ids.dtype)

            kept = torch.where(worse, start_losses, final)

        return kept


    def refine_top(self, verts: torch.Tensor, normals: torch.Tensor | None = None):
        """Keeps only the top_k lowest-loss individuals and runs deep gradient descent on them."""
        # find top_k candidates with lowest loss
        with torch.no_grad():
            batches = self.gen_batches(cfg.setup.max_nodes_per_batch)
            losses = self.evaluate(verts, batches, normals)
            top_indivs = torch.topk(losses, k=min(cfg.output.top_k, losses.numel()), largest=False).indices

        # create bool mask for nodes belonging to top_indivs
        node_mask = torch.isin(self.node_to_indiv, top_indivs)
        for attr in ["func_ids", "signs", "node_to_indiv", "ids", *GRAD_DESC_FIELDS]:
            if hasattr(self, attr):
                setattr(self, attr, getattr(self, attr)[node_mask])

        # Remap self.population and node indices to the newly sliced arrays (0 .. N_kept - 1)
        old_to_new = torch.full((node_mask.numel(),), -1, device=self.device, dtype=torch.int64)
        old_to_new[node_mask] = torch.arange(int(node_mask.sum()), device=self.device)
        self.population = [old_to_new[self.population[i]] for i in top_indivs.tolist()]
        self.pop_size = len(self.population)
        
        if hasattr(self, "node_counts"):
            self.node_counts = self.node_counts[top_indivs]
        if hasattr(self, "colors"):
            self.colors = self.colors[top_indivs]

        indiv_map = torch.full((losses.numel(),), -1, device=self.device, dtype=torch.int64)
        indiv_map[top_indivs] = torch.arange(top_indivs.numel(), device=self.device)
        self.node_to_indiv = indiv_map[self.node_to_indiv]

        stats = self.grad_desc(verts, cfg.output.steps, cfg.output.lr, normals)

        # Re-order self.population so index 0 is guaranteed to be the best
        with torch.no_grad():
            batches = self.gen_batches(cfg.setup.max_nodes_per_batch)
            final_losses = self.evaluate(verts, batches, normals)
            order = torch.argsort(final_losses, descending=False)
            self.population = [self.population[i] for i in order.tolist()]
            if hasattr(self, "colors"):
                self.colors = self.colors[order]

        return stats
        
        
    def crossover(self, weights: torch.Tensor, keep: torch.Tensor) -> None:
        """
        Applies crossover and preserves specified individuals at the start of the population.
        Args:
            weights (torch.Tensor): Per-individual selection weights (P,)
            keep (torch.Tensor): Indices of individuals to preserve at slots 0..K-1 (K,)
        """
        P = self.node_counts.shape[0]
        keep = keep.to(device=self.device, dtype=torch.int64)
        K = keep.numel()
        if K > P:
            raise ValueError(f"Cannot keep {K} individuals in a population of size {P}.")

        old_offsets = torch.cumsum(F.pad(self.node_counts[:-1], (1, 0)), dim=0)  # (P,)

        def expand_indivs(
            indiv_indices: torch.Tensor, child_offset: int
        ) -> tuple[torch.Tensor, torch.Tensor]:
            n_indivs = indiv_indices.shape[0]
            if n_indivs == 0:
                empty = torch.empty(0, device=self.device, dtype=torch.int64)
                return empty, empty

            counts = self.node_counts[indiv_indices]
            total = int(counts.sum().item())
            local_child = torch.repeat_interleave(
                torch.arange(n_indivs, device=self.device, dtype=torch.int64), counts
            )
            local_offsets = torch.cumsum(F.pad(counts[:-1], (1, 0)), dim=0)
            local_pos = torch.arange(
                total, device=self.device, dtype=torch.int64
            ) - torch.repeat_interleave(local_offsets, counts)
            old_node_idx = old_offsets[indiv_indices][local_child] + local_pos
            return local_child + child_offset, old_node_idx

        # 1. Expand all preserved individuals into child slots 0 .. K - 1
        elite_children, elite_nodes = expand_indivs(keep, child_offset=0)
        num_children = P - K

        if num_children == 0:
            self.colors = self.colors[keep]
            gather_idx = elite_nodes
            new_node_to_indiv = elite_children
        else:
            # 2. Sample parent pairs for the remaining P - K slots (child indices K .. P - 1)
            a = torch.multinomial(weights, num_samples=num_children, replacement=True)
            b = torch.multinomial(weights, num_samples=num_children, replacement=True)
            self.colors = torch.cat(
                [
                    self.colors[keep],
                    0.5 * (self.colors[a] + self.colors[b]),
                ],
                dim=0,
            )

            child_a, nodes_a = expand_indivs(a, child_offset=K)
            keep_a = torch.rand(nodes_a.shape[0], device=self.device) < 0.5
            child_a, nodes_a = child_a[keep_a], nodes_a[keep_a]

            child_b, nodes_b = expand_indivs(b, child_offset=K)
            keep_b = torch.rand(nodes_b.shape[0], device=self.device) < 0.5
            child_b, nodes_b = child_b[keep_b], nodes_b[keep_b]

            # 3. Combine preserved nodes (keys < 2*K) with crossover nodes (keys >= 2*K)
            keys = torch.cat([elite_children * 2, child_a * 2, child_b * 2 + 1])
            selected_nodes = torch.cat([elite_nodes, nodes_a, nodes_b])
            selected_children = torch.cat([elite_children, child_a, child_b])

            # Guarantee every crossover child (indices >= K) has at least 1 node
            counts_check = torch.bincount(selected_children, minlength=P)
            empty_children = (counts_check == 0).nonzero(as_tuple=True)[0]
            if empty_children.numel() > 0:
                fallback_nodes = old_offsets[a[empty_children - K]]
                keys = torch.cat([keys, empty_children * 2])
                selected_nodes = torch.cat([selected_nodes, fallback_nodes])
                selected_children = torch.cat([selected_children, empty_children])

            order = torch.argsort(keys, stable=True)
            gather_idx = selected_nodes[order]
            new_node_to_indiv = selected_children[order]

        # 4. Rebuild structural mappings and gather all per-node tensors
        new_node_counts = torch.bincount(new_node_to_indiv, minlength=P)
        N_new = gather_idx.shape[0]

        self.node_counts = new_node_counts
        self.node_to_indiv = new_node_to_indiv
        self.population = list(
            torch.split(
                torch.arange(N_new, device=self.device, dtype=torch.int64),
                new_node_counts.tolist(),
            )
        )

        self.func_ids = self.func_ids[gather_idx]
        self.ids = self.ids[gather_idx]
        self.rotations = self.rotations[gather_idx]
        self.translations = self.translations[gather_idx]
        self.inflates = self.inflates[gather_idx]
        self.smoothings = self.smoothings[gather_idx]
        self.signs = self.signs[gather_idx]
        self.params = self.params[gather_idx]
    
    
    def mutate(self, keep: torch.Tensor):
        """
        Mutates all nodes with probability p_mut
        Args:
            p_mut (float): Probability each node mutates
            std (float): Standard deviation of mutation magnitude
            max_angle (float): Maximum change in rotation angle
            keep (Tensor): Individuals which may not be mutated
        """
        # Since mutation occurs per node, there is an implicit bias towards shorter solutions
        # a correction is needed to address this
        
        lengths = self.node_counts[self.node_to_indiv].to(self.dtype)
        
        mask = torch.rand(self.func_ids.shape, device=self.device) < cfg.train.mut_p/lengths
        convert_mask = torch.rand(self.func_ids.shape, device=self.device) < cfg.train.convert_p/lengths
        if keep.numel() > 0:
            keep_nodes = torch.cat(self.population[:keep.numel()])
            mask[keep_nodes] = False
            convert_mask[keep_nodes] = False
        
        idx = mask.nonzero(as_tuple=True)[0]
        K = idx.numel()
        
        # get the indices of pop which have changed
        back_idx = torch.unique(self.node_to_indiv[idx])
        D = back_idx.shape[0]
        self.colors[back_idx] += F.normalize(torch.normal(0.0, COLOR_MUT, (D, COLOR_DIM), device=self.device, dtype=self.dtype), p=2, dim=-1)
        
        self.ids[idx] = torch.rand((K,), device=self.device, dtype=self.dtype)
        
        r_offsets = quat_random(K, cfg.train.mut_max_angle, device=self.device, dtype=self.dtype)
        self.rotations[idx] = F.normalize(quat_multiply(self.rotations[idx], r_offsets), p=2, dim=-1)
        
        self.translations[idx] += torch.normal(0.0, cfg.train.mut_std, (K, 1, 3), device=self.device, dtype=self.dtype)
        self.inflates[idx] += torch.normal(0.0, cfg.train.mut_std, (K, 1), device=self.device, dtype=self.dtype)
        self.smoothings[idx] += torch.normal(0.0, cfg.train.mut_std,(K, 1), device=self.device, dtype=self.dtype)
        self.params[idx] += torch.normal(0.0, cfg.train.mut_std, (K, MAX_PARAMS, 1, 1), device=self.device, dtype=self.dtype)
        
        convert_idx = convert_mask.nonzero(as_tuple=True)[0]
        for node_idx in convert_idx:
            updated = self.get_node(node_idx).remap(random.choice(SDF_FUNCS)[0])
            self.set_node(node_idx, updated)
    
    
    def targeted_mutate(self, verts: torch.Tensor, normals: torch.Tensor | None, skip: int):
        """
        Appends a sphere node at a high error vertex to a random subset of individuals.
        Positive residual (target point outside the shape) -> additive sphere just inside the surface,
        negative residual (target point buried in the shape) -> subtractive sphere just outside it.
        Call after crossover and mutation so the error map is that of the individual being modified.
        Args:
            verts (Tensor): (1, V, 3) target points
            normals (Tensor | None): (1, V, 3) target normals
            skip (int): individuals population[:skip] are not mutated
        """
        tc = cfg.train.targeted
        P = len(self.population)
        selected = torch.rand(P, device=self.device) < tc.p
        selected[:skip] = False
        idx = selected.nonzero(as_tuple=True)[0]  # T -> P

        # signed sdf of each selected individual at each target point (rows outside idx stay unused)
        residual = torch.empty((P, verts.shape[1]), device=self.device, dtype=self.dtype)
        batches, batch, batch_nodes = [], [], 0
        for i in idx.tolist():
            n_nodes = len(self.population[i])
            if batch and batch_nodes + n_nodes > cfg.setup.max_nodes_per_batch:
                batches.append(torch.tensor(batch, device=self.device, dtype=torch.int64))
                batch, batch_nodes = [], 0
            batch.append(i)
            batch_nodes += n_nodes
        if batch:
            batches.append(torch.tensor(batch, device=self.device, dtype=torch.int64))
        self.evaluate(verts, batches, normals, residual=residual)
        residual = residual[idx]  # (T, V)

        # individuals whose sdf is non-finite somewhere are skipped (no meaningful error map)
        finite = residual.isfinite().all(dim=1)
        idx, residual = idx[finite], residual[finite]
        T = idx.numel()
        if T == 0:
            return

        # pick one vertex per individual, weighted by error; normalise per row before the
        # power so large (but finite) residuals cannot overflow to inf
        err = residual.abs()
        score = (err/err.amax(dim=1, keepdim=True).clamp_min(1e-30)).pow(tc.alpha) + 1e-12  # (T, V)
        v_idx = torch.multinomial(score, 1).squeeze(1)  # (T,)
        r = residual[torch.arange(T, device=self.device), v_idx]  # (T,)
        v = verts[0, v_idx]  # (T, 3)
        n = normals[0, v_idx] if normals is not None else torch.zeros_like(v)

        sign = torch.where(r > 0, 1.0, -1.0).to(self.dtype)  # (T,)
        radius = r.abs().clamp(tc.min_size, tc.max_size)  # (T,)
        center = v - (sign*radius)[:, None]*n  # sphere touches the target surface at v

        new = {
            "func_ids": torch.full((T,), SDF_FUNCS.index((sdPoint, 0)), device=self.device, dtype=self.func_ids.dtype),
            "ids": torch.rand((T,), device=self.device, dtype=self.dtype),
            "rotations": torch.tensor([0.0, 0.0, 0.0, 1.0], device=self.device, dtype=self.dtype).expand(T, 1, 4),
            "translations": center[:, None, :],
            "inflates": radius[:, None],
            "smoothings": torch.full((T, 1), tc.smoothing, device=self.device, dtype=self.dtype),
            "signs": sign[:, None],
            "params": torch.zeros((T, MAX_PARAMS, 1, 1), device=self.device, dtype=self.dtype),
        }

        # append new nodes at the end of their individual (stable sort keeps existing order)
        owner = torch.cat([self.node_to_indiv, idx])
        order = torch.argsort(owner, stable=True)
        for name, val in new.items():
            setattr(self, name, torch.cat([getattr(self, name), val])[order])
        self.node_to_indiv = owner[order]
        self.node_counts = torch.bincount(self.node_to_indiv, minlength=P)
        self.population = list(torch.split(
            torch.arange(self.node_to_indiv.numel(), device=self.device), self.node_counts.tolist()
        ))
        self.colors[idx] += F.normalize(torch.normal(0.0, COLOR_MUT, (T, COLOR_DIM), device=self.device, dtype=self.dtype), p=2, dim=-1)


    def gen_batches(self, k: int, deduplicate: bool = False) -> list[torch.Tensor]:
        """
        Greedily packs individuals into batches of at most `k` unique (or total, if
        `deduplicate=False`) nodes, breaking ties by minimum combined function types.
        """
        P = len(self.population)
        counts_cpu = self.node_counts.cpu().tolist()
        funcs_cpu = self.func_ids.cpu().tolist()

        # Bitmask of SDF function types used by each individual
        pop_func_masks: list[int] = []
        for indiv in self.population:
            mask = 0
            for idx in indiv.tolist():
                mask |= 1 << funcs_cpu[idx]
            pop_func_masks.append(mask)

        unassigned = set(range(P))
        batches: list[torch.Tensor] = []

        if not deduplicate:
            while unassigned:
                seed = min(unassigned, key=lambda i: (pop_func_masks[i].bit_count(), -counts_cpu[i]))
                unassigned.remove(seed)

                batch = [seed]
                group_nodes = counts_cpu[seed]
                group_func_mask = pop_func_masks[seed]

                while group_nodes < k and unassigned:
                    best_cand: int | None = None
                    best_key: tuple[int, int] | None = None

                    for cand in unassigned:
                        new_total = group_nodes + counts_cpu[cand]
                        if new_total > k:
                            continue

                        combined_types = (group_func_mask | pop_func_masks[cand]).bit_count()
                        # Minimize new function types added, then pack largest fitting individual first
                        key = (combined_types, -counts_cpu[cand])
                        if best_key is None or key < best_key:
                            best_key = key
                            best_cand = cand

                    if best_cand is None:
                        break

                    batch.append(best_cand)
                    unassigned.remove(best_cand)
                    group_nodes += counts_cpu[best_cand]
                    group_func_mask |= pop_func_masks[best_cand]

                batches.append(torch.tensor(batch, device=self.device, dtype=torch.int64))

            return batches

        ids_cpu: list[float] = self.ids.cpu().tolist()
        pop_ids: list[set[float]] = [
            {ids_cpu[idx] for idx in indiv.tolist()} for indiv in self.population
        ]

        while unassigned:
            seed = min(unassigned, key=lambda i: pop_func_masks[i].bit_count())
            unassigned.remove(seed)

            batch = [seed]
            group_ids = set(pop_ids[seed])
            group_func_mask = pop_func_masks[seed]

            while len(group_ids) < k and unassigned:
                best_cand: int | None = None
                best_key: tuple[int, int] | None = None

                for cand in unassigned:
                    cand_ids = pop_ids[cand]
                    new_nodes = len(cand_ids - group_ids)
                    if len(group_ids) + new_nodes > k:
                        continue

                    shared_nodes = len(cand_ids) - new_nodes
                    combined_types = (group_func_mask | pop_func_masks[cand]).bit_count()
                    key = (-shared_nodes, combined_types)

                    if best_key is None or key < best_key:
                        best_key = key
                        best_cand = cand

                if best_cand is None:
                    break

                batch.append(best_cand)
                unassigned.remove(best_cand)
                group_ids.update(pop_ids[best_cand])
                group_func_mask |= pop_func_masks[best_cand]

            batches.append(torch.tensor(batch, device=self.device, dtype=torch.int64))

        return batches