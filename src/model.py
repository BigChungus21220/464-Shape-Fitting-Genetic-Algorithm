# crossover / mutation operators, gene definitions

from dataclasses import dataclass
from collections.abc import Callable
from typing import cast, Any, Self
import torch
import inspect
import torch.nn.functional as F
import isoext as ix

from config import cfg
from sdf import sdUnion, sdBox, sdRingSegment, sdSegment, sdCappedCylinder, sdCappedCone, sdPoint, SdfType
from utils import quat_random, quat_multiply, quat_apply, quat_from_matrix, unique_indices, charbonnier_loss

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
BOX_ID = next(i for i, (func, _) in enumerate(SDF_FUNCS) if func is sdBox)
COLOR_DIM = 8
# review: has no effect: _mutate_colors normalizes the noise to unit length, so this std is irrelevant. Logic bug: each step (1.0) exceeds species_thresh (0.7), so every mutated individual becomes its own species (measured on dog: ~100 color steps/gen, 100-130 singleton species/gen), and fitness_sharing then divides by 1, boosting every fresh mutant. The intended step was probably COLOR_MUT
COLOR_MUT = 0.01
GRAD_DESC_FIELDS = ("rotations", "translations", "inflates", "smoothings", "params")
# every tensor indexed by node (N, ...)
PER_NODE_FIELDS = ("func_ids", "ids", "signs", *GRAD_DESC_FIELDS)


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
    
    # review: device/dtype parsing is copied in SDF.to; extract a helper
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
        # review: n_params is unused, `dict` shadows the builtin, and the nested same-quote f-string below needs Python 3.12+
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
        sdf = self.nodes[0](p_flat)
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
        # review: dev is only used for color; SDFNode.deserialize gets the raw `device` and converts it again
        dev = torch.device(device)
        return cls(
            [SDFNode.deserialize(node_dict, device, dtype) for node_dict in dict["nodes"]],
            torch.tensor(dict["color"], device=dev, dtype=dtype)
        )



# review: stray or stale comment, means nothing here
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
            # review: copied docstring: normals are target normals, not 'Target model to match'. Arg order also differs from the signature
            normals (torch.Tensor): Target model to match (1, V, 3)
            callback (Callable[...]): Callback function
        """
        
        P = len(self.population)
        
        # review: species_labels and species_reps get overwritten by update_species before they are used; only species_colors needs initializing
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
                # review: comprehension reuses `i`, the name of the generation loop variable (confusing)
                [self.get_individual(i) for i in species_reps[:cfg.report.summary_count]]
            )
            
            # strategy to preserve diversity
            if cfg.train.fitness_sharing:
                fitness /= species_counts[species_labels].to(self.dtype)
            
            keep = species_reps[:cfg.train.keep_best]
            self.crossover(fitness, keep)
            # kept individuals are placed at population[:|keep|]
            # review: mutate takes a keep tensor but only uses keep.numel() and assumes kept indivs sit at population[:K]; mutate_structure takes keep_count:int. Inconsistent API
            self.mutate(keep=torch.arange(keep.numel()))
            # review: cfg.train.get('targeted') here vs attribute access cfg.train.refine above; inconsistent
            if cfg.train.get("targeted"):
                self.mutate_structure(verts, normals, keep_count=keep.numel())
    
    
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
    
    
    # review: duplicates get_node; could be SDF([self.get_node(n) for n in self.population[idx]], self.colors[idx])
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
            extent: float,
            device: torch.device, 
            dtype: torch.dtype
        ):
        
        self.dtype = dtype
        self.device = device
        self.extent = extent # largest half-width of the target, sets the scale of inserted nodes
        weights = torch.tensor(func_weights, device=self.device, dtype=dtype)
        self.func_weights = weights
        
        # figure out how many nodes each individual has
        # review: mixes passed-in args (std, p_add, min/max_nodes, ...) with direct cfg reads (train.pop_size, init.do_smoothing); pick one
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
        if cfg.init.do_smoothing:
            self.smoothings = torch.normal(0.0, std,(N, 1), device=self.device, dtype=self.dtype)
        else:
            self.smoothings = torch.full((N, 1), 0.0, device=self.device, dtype=self.dtype)
        # review: torch.rand has no device, so it is built on CPU then moved. Also the first node's sign is ignored since 3da75df, so its random sign does nothing
        self.signs = torch.where(torch.rand((N, 1)) < p_add, 1.0, -1.0).to(self.dtype).to(self.device)
        self.params = torch.normal(0.0, std, (N, MAX_PARAMS, 1, 1), device=self.device, dtype=self.dtype)


    def _fold_batch(
        self,
        indiv_idx: torch.Tensor,
        verts: torch.Tensor,
        per_indiv_verts: bool = False,
        deduplicate: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Evaluates the sdf of each individual in a batch at verts.

        Args:
            indiv_idx (torch.Tensor): (B,) population indices of the batch
            verts (torch.Tensor): (1, V, 3) shared points, or (B, V, 3) per individual if `per_indiv_verts`
            per_indiv_verts (bool): whether each individual gets its own copy of the points
            deduplicate (bool): evaluate nodes with shared ids once (not with `per_indiv_verts`)

        Returns:
            indiv_sdfs (B, V), bnodes (K,) batch node -> N, bcounts (B,), boffsets (B,) individual -> batch node
        """
        if per_indiv_verts and deduplicate:
            raise ValueError("deduplicate is not supported with per_indiv_verts.")

        V = verts.shape[1]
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

        node_verts = verts.repeat_interleave(bcounts, dim=0) if per_indiv_verts else verts  # (K, V, 3) or (1, V, 3)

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
        indiv_sdfs = inflated_sdfs[first_idx]  # (B, V)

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

        return indiv_sdfs, bnodes, bcounts, boffsets


    def evaluate(
        self,
        verts: torch.Tensor,
        batches: list[torch.Tensor],
        target_normals: torch.Tensor | None = None,
        backward: bool = False,
        deduplicate: bool = False,
    ) -> torch.Tensor:
        """
        Returns the loss of each individual on input verts
        (1, V, 3) -> (P,)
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

                if use_normal:
                    # Independent (B, V, 3) input per individual so autograd does not sum across B
                    batch_verts = verts.expand(B, V, 3).clone().requires_grad_(True)
                    indiv_sdfs, bnodes, bcounts, boffsets = self._fold_batch(indiv_idx, batch_verts, per_indiv_verts=True)
                else:
                    batch_verts = None
                    indiv_sdfs, bnodes, bcounts, boffsets = self._fold_batch(indiv_idx, verts, deduplicate=deduplicate)

                #####################
                # loss calculations #
                #####################
                
                # sdf loss
                # review: the loss only samples target surface points, so extra geometry away from the target costs nothing (only node_count_weight pushes back). Design limitation, not a bug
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
                    # review: summed over V while the sdf loss is a mean over V, so normal_weight effectively scales with the sample count; inconsistent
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

                    batch_loss += cfg.loss.smoothing_weight*indiv_smooth

                # node count regularization
                batch_loss *= 1 + cfg.loss.node_count_weight*bcounts

                if backward:
                    batch_loss.sum().backward()
                # review: with use_normal and not backward, batch_loss still holds an autograd graph (grad is enabled for normals). Writing it into `losses` keeps every batch's graph alive. Always detach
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
        # review: linear search on every call; precompute a func -> (id, n_params) dict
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
        # review: this hand-rolled re-layout could be _apply_layout(gather_idx, new_node_to_indiv, k), like crossover / mutate_structure; that would also fix the node_counts mismatch after the reorder below
        node_mask = torch.isin(self.node_to_indiv, top_indivs)
        # review: list duplicates PER_NODE_FIELDS + node_to_indiv
        for attr in ["func_ids", "signs", "node_to_indiv", "ids", *GRAD_DESC_FIELDS]:
            setattr(self, attr, getattr(self, attr)[node_mask])

        # Remap self.population and node indices to the newly sliced arrays (0 .. N_kept - 1)
        old_to_new = torch.full((node_mask.numel(),), -1, device=self.device, dtype=torch.int64)
        old_to_new[node_mask] = torch.arange(int(node_mask.sum()), device=self.device)
        self.population = [old_to_new[self.population[i]] for i in top_indivs.tolist()]
        # review: self.pop_size is never read; other code uses cfg.train.pop_size or len(self.population)
        self.pop_size = len(self.population)
        
        self.node_counts = self.node_counts[top_indivs]
        self.colors = self.colors[top_indivs]

        indiv_map = torch.full((losses.numel(),), -1, device=self.device, dtype=torch.int64)
        indiv_map[top_indivs] = torch.arange(top_indivs.numel(), device=self.device)
        self.node_to_indiv = indiv_map[self.node_to_indiv]

        # review: `stats` is just the losses, and train.py ignores the return value
        stats = self.grad_desc(verts, cfg.output.steps, cfg.output.lr, normals)

        # Re-order self.population so index 0 is guaranteed to be the best
        with torch.no_grad():
            batches = self.gen_batches(cfg.setup.max_nodes_per_batch)
            final_losses = self.evaluate(verts, batches, normals)
            order = torch.argsort(final_losses, descending=False)
            # review: reorders population and colors but not node_counts / node_to_indiv, so node_counts[i] no longer matches population[i] afterwards. Harmless today because only get_individual runs after this
            self.population = [self.population[i] for i in order.tolist()]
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

        # review: the `cumsum(F.pad(counts[:-1], (1, 0)))` exclusive-offsets idiom appears 4x (_fold_batch, crossover x2, mutate_structure); add a helper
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
            # review: a crossover child's first node can come from a subtractive parent node, whose sign is then silently ignored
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
        self._apply_layout(gather_idx, new_node_to_indiv, P)


    def _apply_layout(self, gather_idx: torch.Tensor, new_node_to_indiv: torch.Tensor, P: int) -> None:
        """
        Replaces the node layout: new node j is old node `gather_idx[j]` and belongs to individual
        `new_node_to_indiv[j]`. `new_node_to_indiv` must be sorted so each individual's nodes are contiguous.
        Args:
            gather_idx (torch.Tensor): (N_new,) old node index for each new node
            new_node_to_indiv (torch.Tensor): (N_new,) sorted individual index of each new node
            P (int): population size
        """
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

        for field in PER_NODE_FIELDS:
            setattr(self, field, getattr(self, field)[gather_idx])
    
    
    def _mutate_colors(self, indivs: torch.Tensor) -> None:
        """Moves each given individual's color by a random unit-length step (tracks speciation)."""
        self.colors[indivs] += F.normalize(torch.normal(0.0, COLOR_MUT, (indivs.numel(), COLOR_DIM), device=self.device, dtype=self.dtype), p=2, dim=-1)


    def mutate(self, keep: torch.Tensor):
        # review: docstring is stale: p_mut, std and max_angle come from cfg, not args; keep is described as indices but only keep.numel() is used
        """
        Mutates all nodes with probability p_mut
        Args:
            p_mut (float): Probability each node mutates
            std (float): Standard deviation of mutation magnitude
            max_angle (float): Maximum change in rotation angle
            keep (Tensor): Individuals which may not be mutated
        """
        # review: reads like a TODO, but the length correction is already applied just below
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
        # review: individuals that only get a conversion (convert_mask) don't have their color mutated, unlike param and structural mutations
        self._mutate_colors(back_idx)
        
        self.ids[idx] = torch.rand((K,), device=self.device, dtype=self.dtype)
        
        r_offsets = quat_random(K, cfg.train.mut_max_angle, device=self.device, dtype=self.dtype)
        self.rotations[idx] = F.normalize(quat_multiply(self.rotations[idx], r_offsets), p=2, dim=-1)
        
        self.translations[idx] += torch.normal(0.0, cfg.train.mut_std, (K, 1, 3), device=self.device, dtype=self.dtype)
        self.inflates[idx] += torch.normal(0.0, cfg.train.mut_std, (K, 1), device=self.device, dtype=self.dtype)
        if cfg.init.do_smoothing:
            self.smoothings[idx] += torch.normal(0.0, cfg.train.mut_std,(K, 1), device=self.device, dtype=self.dtype)
        # review: signs are never mutated anywhere (only set at init, by targeted_nodes, and copied in crossover), so a node can never switch between additive and subtractive
        self.params[idx] += torch.normal(0.0, cfg.train.mut_std, (K, MAX_PARAMS, 1, 1), device=self.device, dtype=self.dtype)
        
        convert_idx = convert_mask.nonzero(as_tuple=True)[0]
        if convert_idx.numel() > 0:
            targets = torch.multinomial(self.func_weights, convert_idx.numel(), replacement=True).tolist()
            # review: iterates a CUDA tensor, so each node_idx is a 0-d cuda tensor and get_node/set_node sync the GPU per node; iterate convert_idx.tolist()
            for node_idx, target in zip(convert_idx, targets):
                self.set_node(node_idx, self.get_node(node_idx).remap(SDF_FUNCS[target][0]))
            # remap copies the source id, but the node changed so deduplication must not treat it as the original
            self.ids[convert_idx] = torch.rand((convert_idx.numel(),), device=self.device, dtype=self.dtype)
    
    
    def residuals(self, verts: torch.Tensor, indivs: torch.Tensor) -> torch.Tensor:
        """
        Signed sdf of each given individual at each target point (no grad).
        Positive means the point is outside the individual (missing material), negative inside (extra material).
        Args:
            verts (torch.Tensor): (1, V, 3) target points
            indivs (torch.Tensor): (A,) population indices
        Returns:
            (A, V) sdf values
        """
        A, V = indivs.numel(), verts.shape[1]
        out = torch.empty((A, V), device=self.device, dtype=self.dtype)
        row_of = {i: r for r, i in enumerate(indivs.tolist())}
        with torch.no_grad():
            for indiv_idx in self.gen_batches(cfg.setup.max_nodes_per_batch, indivs=list(row_of)):
                sdfs, _, _, _ = self._fold_batch(indiv_idx, verts, deduplicate=True)
                rows = torch.tensor([row_of[i] for i in indiv_idx.tolist()], device=self.device, dtype=torch.int64)
                out[rows] = sdfs
        return out


    def targeted_nodes(self, verts: torch.Tensor, normals: torch.Tensor | None, indivs: torch.Tensor, res: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Builds one new node per individual that covers a high error patch of the target surface.

        A seed point is sampled proportionally to the individual's error, and its nearest high error
        neighbours with the same error sign form a cluster. An oriented bounding box is fit to the cluster:
        its thin axis is the mean target normal, its other axes come from PCA in the tangent plane, and its
        thickness is the mean |sdf| so it spans from the target surface to the current surface. The box is
        additive where material is missing (sdf > 0) and subtractive where there is extra (sdf < 0). The node
        stays a box: the box -> other type mappings fit the box's overall size, which distorts thin slabs.

        Args:
            verts (torch.Tensor): (1, V, 3) target points
            normals (torch.Tensor | None): (1, V, 3) target normals; if None the smallest PCA axis is used
            indivs (torch.Tensor): (A,) population indices to build nodes for
            res (torch.Tensor): (A, V) their residuals (see `residuals`); must be finite
        Returns:
            dict of PER_NODE_FIELDS -> (A, ...) tensors for the new nodes
        """
        tc = cfg.train.targeted
        A, V = indivs.numel(), verts.shape[1]
        pts_all = verts[0]  # (V, 3)
        r_min, r_max = tc.r_min*self.extent, tc.r_max*self.extent

        err = charbonnier_loss(res, cfg.loss.charbonnier_eps)  # (A, V)

        # seed sampled proportionally to error
        seed = torch.multinomial(err + 1e-12, 1).squeeze(1)  # (A,)
        rows = torch.arange(A, device=self.device)
        seed_sign = torch.where(res[rows, seed] >= 0, 1.0, -1.0).to(self.dtype)  # (A,)

        # candidate cluster members: same error sign and above the error quantile (the seed always qualifies)
        thresh = torch.quantile(err, tc.err_quantile, dim=1, keepdim=True)  # (A, 1)
        candidate = (torch.sign(res) == seed_sign[:, None]) & (err >= thresh)
        candidate[rows, seed] = True
        dists = torch.linalg.vector_norm(pts_all[None, :, :] - pts_all[seed][:, None, :], dim=-1)  # (A, V)
        dists = torch.where(candidate, dists, torch.inf)
        k = min(int(tc.k_neighbors), V)
        near_d, near = torch.topk(dists, k, dim=1, largest=False)  # (A, k)
        w = torch.isfinite(near_d).to(self.dtype)  # (A, k) valid cluster members
        w_sum = w.sum(dim=1, keepdim=True)  # (A, 1) >= 1

        pts = pts_all[near]  # (A, k, 3)
        centroid = (w[..., None]*pts).sum(dim=1)/w_sum  # (A, 3)
        offs = (pts - centroid[:, None, :])*w[..., None]  # (A, k, 3), zero for invalid members
        cov = offs.transpose(1, 2) @ offs/w_sum[..., None]  # (A, 3, 3)
        _, eigvecs = torch.linalg.eigh(cov)  # ascending eigenvalues, (A, 3, 3) columns

        # thin axis: mean target normal, falling back to the smallest PCA axis
        axis_n = eigvecs[:, :, 0]
        if normals is not None:
            mean_n = (w[..., None]*normals[0][near]).sum(dim=1)
            mean_len = torch.linalg.vector_norm(mean_n, dim=-1, keepdim=True)
            axis_n = torch.where(mean_len > 1e-3, mean_n/mean_len.clamp_min(1e-12), axis_n)
        axis_n = F.normalize(axis_n, p=2, dim=-1)

        # first tangent axis: largest PCA axis of the cluster projected onto the tangent plane
        tan_offs = offs - (offs*axis_n[:, None, :]).sum(dim=-1, keepdim=True)*axis_n[:, None, :]
        tan_cov = tan_offs.transpose(1, 2) @ tan_offs  # (A, 3, 3)
        axis_u = torch.linalg.eigh(tan_cov)[1][:, :, 2]
        axis_u = axis_u - (axis_u*axis_n).sum(dim=-1, keepdim=True)*axis_n
        # degenerate clusters (e.g. a single point): any direction perpendicular to the normal
        helper = torch.where(axis_n[:, :1].abs() < 0.9, axis_n.new_tensor([1.0, 0.0, 0.0]), axis_n.new_tensor([0.0, 1.0, 0.0]))
        fallback_u = torch.linalg.cross(axis_n, helper, dim=-1)
        axis_u = torch.where(torch.linalg.vector_norm(axis_u, dim=-1, keepdim=True) > 1e-6, axis_u, fallback_u)
        axis_u = F.normalize(axis_u, p=2, dim=-1)
        axis_v = torch.linalg.cross(axis_n, axis_u, dim=-1)  # right handed: u x v = n

        # half extents: tangent spread of the cluster, thickness from the error magnitude
        half_u = (offs*axis_u[:, None, :]).sum(dim=-1).abs().amax(dim=1)
        half_v = (offs*axis_v[:, None, :]).sum(dim=-1).abs().amax(dim=1)
        depth = (w*res.gather(1, near).abs()).sum(dim=1)/w_sum.squeeze(1)  # mean |sdf| of the cluster
        half_n = 0.5*depth
        half = torch.stack([half_u, half_v, half_n], dim=-1).clamp(r_min, r_max)  # (A, 3)

        # additive boxes sit inward of the target surface, subtractive ones outward
        center = centroid - (seed_sign*half[:, 2])[:, None]*axis_n  # (A, 3)

        # local = R^T (p - center) = quat_apply(q, p) - t  with  q = quat(R^T), t = R^T center
        R = torch.stack([axis_u, axis_v, axis_n], dim=-1)  # (A, 3, 3) columns are the box axes
        Rt = R.transpose(1, 2)
        rotation = quat_from_matrix(Rt)[:, None, :]  # (A, 1, 4)
        translation = (Rt @ center[..., None]).squeeze(-1)[:, None, :]  # (A, 1, 3)

        params = torch.zeros((A, MAX_PARAMS, 1, 1), device=self.device, dtype=self.dtype)
        params[:, :3, 0, 0] = half
        # small nonzero inflate / smoothing so gradient descent can move them (|x| has zero grad at 0)
        inflate = torch.full((A, 1), 0.1*r_min, device=self.device, dtype=self.dtype)
        if cfg.init.do_smoothing:
            smoothing = 0.25*half.amin(dim=-1, keepdim=True)
        else:
            smoothing = torch.zeros((A, 1), device=self.device, dtype=self.dtype)

        return {
            "func_ids": torch.full((A,), BOX_ID, device=self.device, dtype=self.func_ids.dtype),
            "ids": torch.rand((A,), device=self.device, dtype=self.dtype),
            "signs": seed_sign[:, None],
            "rotations": rotation,
            "translations": translation,
            "inflates": inflate,
            "smoothings": smoothing,
            "params": params,
        }


    def mutate_structure(self, verts: torch.Tensor, normals: torch.Tensor | None, keep_count: int) -> None:
        """
        Targeted structural mutation. Each individual except the first `keep_count` either gains a node
        covering a high error region (appended last, see `targeted_nodes`), loses a random node, or is unchanged.
        Args:
            verts (torch.Tensor): (1, V, 3) target points
            normals (torch.Tensor | None): (1, V, 3) target normals
            keep_count (int): individuals at population[:keep_count] are not mutated
        """
        tc = cfg.train.targeted
        P = len(self.population)
        counts = self.node_counts
        N = self.node_to_indiv.numel()

        u = torch.rand((P,), device=self.device)
        u[:keep_count] = 2.0  # never selected
        add = (u < tc.add_p) & (counts < tc.max_nodes)
        if self.func_weights[BOX_ID] <= 0:
            add[:] = False  # targeted nodes are boxes, which func_weights excludes
        delete = (u >= tc.add_p) & (u < tc.add_p + tc.delete_p) & (counts > 1)
        add_indivs = add.nonzero(as_tuple=True)[0]
        del_indivs = delete.nonzero(as_tuple=True)[0]
        if add_indivs.numel() == 0 and del_indivs.numel() == 0:
            return

        offsets = torch.cumsum(F.pad(counts[:-1], (1, 0)), dim=0)  # (P,)
        survive = torch.ones((N,), device=self.device, dtype=torch.bool)
        # review: stale reasoning: since 3da75df the first node's sign is not applied, so promoting a subtractive node makes it additive rather than inverting the shape
        # never delete position 0: the first node's sign applies to the whole sdf, so removing it could
        # promote a subtractive node to first and invert the shape (counts > 1 here, so 1..count-1 is non-empty)
        del_pos = 1 + (torch.rand((del_indivs.numel(),), device=self.device)*(counts[del_indivs] - 1)).long().clamp_max(counts[del_indivs] - 2)
        survive[offsets[del_indivs] + del_pos] = False

        new: dict[str, torch.Tensor] | None = None
        if add_indivs.numel() > 0:
            # individuals whose sdf is nan / inf somewhere have no usable error signal, so they get no node
            res = self.residuals(verts, add_indivs)
            finite = torch.isfinite(res).all(dim=1)
            add_indivs, res = add_indivs[finite], res[finite]
            if add_indivs.numel() > 0:
                new = self.targeted_nodes(verts, normals, add_indivs, res)
        if add_indivs.numel() == 0 and del_indivs.numel() == 0:
            return

        A = add_indivs.numel()
        if new is not None:
            for field in PER_NODE_FIELDS:
                setattr(self, field, torch.cat([getattr(self, field), new[field].to(getattr(self, field).dtype)]))

        # order nodes by (individual, position); new nodes go after the last node of their individual
        S = int(counts.max().item()) + 1
        pos = torch.arange(N, device=self.device) - offsets[self.node_to_indiv]
        old_idx = survive.nonzero(as_tuple=True)[0]
        keys = torch.cat([self.node_to_indiv[old_idx]*S + pos[old_idx], add_indivs*S + counts[add_indivs]])
        node_idx = torch.cat([old_idx, N + torch.arange(A, device=self.device)])
        node_indiv = torch.cat([self.node_to_indiv[old_idx], add_indivs])
        order = torch.argsort(keys)
        self._apply_layout(node_idx[order], node_indiv[order], P)

        self._mutate_colors(torch.cat([add_indivs, del_indivs]))


    # review: no caller passes deduplicate=True, so the dedup branch below is dead, even though evaluate (deduplicate=True) and residuals dedup inside _fold_batch and would get bigger batches from it
    def gen_batches(self, k: int, deduplicate: bool = False, indivs: list[int] | None = None) -> list[torch.Tensor]:
        """
        Greedily packs individuals into batches of at most `k` unique (or total, if
        `deduplicate=False`) nodes, breaking ties by minimum combined function types.
        Packs only `indivs` if given, otherwise the whole population.
        """
        P = len(self.population)
        members = list(range(P)) if indivs is None else indivs
        counts_cpu = self.node_counts.cpu().tolist()
        funcs_cpu = self.func_ids.cpu().tolist()

        # Bitmask of SDF function types used by each individual
        pop_func_masks: dict[int, int] = {}
        for i in members:
            mask = 0
            for idx in self.population[i].tolist():
                mask |= 1 << funcs_cpu[idx]
            pop_func_masks[i] = mask

        unassigned = set(members)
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
        pop_ids: dict[int, set[float]] = {
            i: {ids_cpu[idx] for idx in self.population[i].tolist()} for i in members
        }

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