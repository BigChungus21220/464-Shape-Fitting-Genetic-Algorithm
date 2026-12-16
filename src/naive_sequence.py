"""The naive implementation of the sdf sequence. Used for single individual reconstruction."""

import random
import torch
from dataclasses import dataclass, field
import isoext as ix
from typing import Any, Self
import colorsys

from sdf import SdfType, SDF_FUNCS, fusedSdUnion, sdUnionInterpolant
from utils import quat_apply

@dataclass
class SDFNode(ix.sdf.SDFProtocol):
    func: SdfType
    rotation: torch.Tensor # (1, 1, 4)
    translation: torch.Tensor # (1, 1, 3)
    inflate: torch.Tensor # (1, 1)
    smoothing: torch.Tensor # (1, 1)
    sign: torch.Tensor # (1, 1)
    params: torch.Tensor # (1, C, 1, 1)
    
    def __post_init__(self):
        rng = random.Random(self.rotation[0,0,0].cpu().item())
        self.color = torch.tensor(colorsys.hsv_to_rgb(rng.random(), 1.0, 1.0), device=self.rotation.device, dtype=self.rotation.dtype)
    
    def __call__(self, p: torch.Tensor):
        transformed = quat_apply(self.rotation, p) - self.translation
        return (self.func(transformed, *self.params.unbind(1)) - self.inflate.abs())
    
    def to(self, to: torch.device | torch.dtype | None, other: torch.device | torch.dtype | None = None):
        device = to if isinstance(to, torch.device) else (other if isinstance(other, torch.device) or other is None else None)
        dtype = to if isinstance(to, torch.dtype) else (other if isinstance(other, torch.dtype) or other is None else None)
        return SDFNode(
            self.func,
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
            "rotation": self.rotation.tolist(),
            "translation": self.translation.tolist(),
            "inflate": self.inflate.tolist(),
            "smoothing": self.smoothing.tolist(),
            "sign": self.sign.tolist(),
            "params": self.params.tolist()
        }
    
    @classmethod
    def deserialize(cls, obj: dict[str, Any], device: torch.device | str, dtype: torch.dtype):
        func = next((func for func, _, _ in SDF_FUNCS if func.__name__ == obj["type"]), None)
        if func is None:
            raise ValueError(f"No function matching type '{obj['type']}'")
        dev = torch.device(device)
        
        rotation = torch.tensor(obj["rotation"], device=dev, dtype=dtype)
        translation = torch.tensor(obj["translation"], device=dev, dtype=dtype)
        inflate = torch.tensor(obj["inflate"], device=dev, dtype=dtype)
        smoothing = torch.tensor(obj["smoothing"], device=dev, dtype=dtype)
        sign = torch.tensor(obj["sign"], device=dev, dtype=dtype)
        params = torch.tensor(obj["params"], device=dev, dtype=dtype)
        
        return cls(func, rotation, translation, inflate, smoothing, sign, params)
        

@dataclass
class SDF(ix.sdf.SDFProtocol):
    nodes: list[SDFNode]
    color: torch.Tensor # (COLOR_DIM,)
    bounds: list[list[float]] = field(default_factory=lambda: [[-1,-1,-1], [1,1,1]])
    
    def __post_init__(self):
        for i, node in enumerate(self.nodes):
            node.color = torch.tensor(colorsys.hsv_to_rgb(i/len(self.nodes), 1.0, 1.0), device=self.color.device, dtype=self.color.dtype)
    
    def __call__(self, p: torch.Tensor):
        """Evaluates the function at verts, (..., 3) -> (...)"""
        p_flat = p.flatten(end_dim=-2).unsqueeze(0)
        sdf = self.nodes[0](p_flat)
        for i in range(1, len(self.nodes)):
            node = self.nodes[i]
            sdf = fusedSdUnion(sdf, node(p_flat), node.sign.contiguous(), node.smoothing.contiguous())
       
        return sdf.reshape(p.shape[:-1])
    
    def colored(self, p: torch.Tensor) -> torch.Tensor:
        """Evaluates the function at verts, (..., 3) -> (..., 3). Returns interpolated node colors"""
        p_flat = p.flatten(end_dim=-2).unsqueeze(0)
        sdf = self.nodes[0](p_flat)
        color = self.nodes[0].color.view(1, 1, 3).expand(*sdf.shape, 3)
        for i in range(1, len(self.nodes)):
            node = self.nodes[i]
            sign = node.sign.contiguous()
            smoothing = node.smoothing.contiguous()
            node_sdf = node(p_flat)
            weight = sdUnionInterpolant(sign*sdf, node_sdf, smoothing).unsqueeze(-1)
            sdf = fusedSdUnion(sdf, node_sdf, sign, smoothing)
            color = color*weight + node.color*(1.0 - weight)

        return color.reshape(*p.shape[:-1], 3)
    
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
            "color": self.color.tolist(),
            "bounds": self.bounds
        }
    
    @classmethod
    def deserialize(cls, dict: dict[str, Any], device: torch.device | str, dtype: torch.dtype):
        """Converts from a json object to an SDF"""
        dev = torch.device(device)
        return cls(
            [SDFNode.deserialize(node_dict, dev, dtype) for node_dict in dict["nodes"]],
            torch.tensor(dict["color"], device=dev, dtype=dtype),
            dict.get("bounds", [[-1,-1,-1], [1,1,1]])
        )