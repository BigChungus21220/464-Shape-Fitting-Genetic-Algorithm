"""sdf definitions and operators"""

from collections.abc import Callable
import torch
import inspect
import torch._dynamo.config
torch._dynamo.config.fail_on_cache_limit_hit = False
torch._dynamo.config.cache_size_limit = 32

from utils import norm, norm2, dot, cat

SdfType = Callable[..., torch.Tensor]


@torch.compile(fullgraph=True, dynamic=True)
def sdPoint(p: torch.Tensor):
    """
    (B,V,3) -> (B,V)
    """
    return norm(p).squeeze(-1)

# Smooth boolean operations and sdf primitives by Inigo Quilez
# Modified for batched use

# The MIT License
# Copyright © 2018 Inigo Quilez
# Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions: The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software. THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.

# mostly a straight port from the original glsl
@torch.compile(fullgraph=True, dynamic=True)
def sdUnion(d1: torch.Tensor, d2: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    (B,V), (B,V), (B,1) -> (B,V)
    """
    ka = torch.abs(k).clamp(min=1e-6)
    h = torch.square(torch.clip(ka - torch.abs(d1 - d2), min=0.0))
    return torch.minimum(d1, d2) - h/(4.0*ka)

# specialized version derived from sdUnion
@torch.compile(fullgraph=True, dynamic=True)
def fusedSdUnion(acc: torch.Tensor, d: torch.Tensor, s: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """sdUnion with a sign applied for iteritive addition / subtraction"""
    sa = s*acc
    ka = torch.abs(k).clamp(min=1e-6)
    h = torch.square(torch.clip(ka - torch.abs(sa - d), min=0.0))
    return s*(torch.minimum(sa, d) - h/(4.0*ka))

# specialized version derived from sdUnion
@torch.compile(fullgraph=True, dynamic=True)
def sdUnionInterpolant(d1: torch.Tensor, d2: torch.Tensor, k: torch.Tensor) -> torch.Tensor:
    """
    Proportion of sdUnion output attributable to d1
    (B,V), (B,V), (B,1) -> (B,V)
    """
    ka = torch.abs(k).clamp(min=1e-6)
    return ((1.0 + (d2 - d1)/ka)*0.5).clip(0.0, 1.0)


# https://iquilezles.org/articles/distfunctions/

@torch.compile(fullgraph=True, dynamic=True)
def sdBox(p: torch.Tensor, h: torch.Tensor, w: torch.Tensor, l: torch.Tensor):
    """
    (B,V,3), (B,1,1), (B,1,1), (B,1,1) -> (B,V)
    """
    b = cat([h,w,l])
    q = torch.abs(p) - torch.abs(b)
    res = norm(torch.clip(q, min=0.0)) + torch.clip(torch.amax(q, dim=-1, keepdim=True), max=0)
    return res.squeeze(-1)

# modified from sdCappedTorus
@torch.compile(fullgraph=True, dynamic=True)
def sdRingSegment(p: torch.Tensor, theta: torch.Tensor, r: torch.Tensor):
    """
    (B,V,3), (B,1,1), (B,1,1) -> (B,V)
    """
    px = torch.abs(p[:,:,0:1])
    py = p[:,:,1:2]
    
    half_theta = torch.clip(torch.abs(theta), max=2.0*torch.pi)/2.0
    c = torch.cos(half_theta)
    s = torch.sin(half_theta)
    k = torch.where(px*c > py*s, px*s + py*c, norm(p[:,:,:2]))
    q = norm2(p) + r*r - 2.0*torch.abs(r)*k
    res = torch.sqrt(q.clamp_min(0.0))
    return res.squeeze(-1)

# modified from sdVerticalCapsule
@torch.compile(fullgraph=True, dynamic=True)
def sdSegment(p: torch.Tensor, h: torch.Tensor):
    """
    (B,V,3), (B,1,1) -> (B,V)
    """
    p2 = p.clone()
    p2[:,:,1:2] -= torch.clip(p[:,:,1:2], torch.zeros_like(h), torch.abs(h))
    return norm(p2).squeeze(-1)

@torch.compile(fullgraph=True, dynamic=True)
def sdCappedCylinder(p: torch.Tensor, r: torch.Tensor, h: torch.Tensor):
    """
    (B,V,3), (B,1,1), (B,1,1) -> (B,V)
    """
    d = torch.abs(cat([norm(p[:,:,:2]), p[:,:,2:]])) - torch.abs(cat([r, h]))
    res = torch.clip(torch.amax(d, dim=-1, keepdim=True), max=0) + norm(torch.clip(d, min=0))
    return res.squeeze(-1)

@torch.compile(fullgraph=True, dynamic=True)
def sdCappedCone(p: torch.Tensor, h: torch.Tensor, r1: torch.Tensor, r2: torch.Tensor):
    """
    (B,V,3), (B,1,1), (B,1,1), (B,1,1) -> (B,V)
    """
    ha = torch.abs(h)
    r1a = torch.abs(r1)
    r2a = torch.abs(r2)
    q = cat([norm(p[:,:,:2]), p[:,:,2:]])
    k1 = cat([r2a, ha])
    k2 = cat([r2a-r1a, 2.0*ha])
    ca = cat([q[:,:,0:1] - torch.minimum(q[:,:,0:1], torch.where(q[:,:,1:2] < 0.0, r1a, r2a)), torch.abs(q[:,:,1:2]) - ha])
    cb = q - k1 + k2*torch.clip(dot(k1-q, k2)/norm2(k2).clamp_min(1e-6), 0.0, 1.0)
    s = torch.where((cb[:,:,0:1] < 0.0) & (ca[:,:,1:2] < 0.0), -1.0, 1.0)
    res = s*torch.sqrt(torch.minimum(norm2(ca), norm2(cb)))
    return res.squeeze(-1)


SDF_FUNCS: list[tuple[SdfType, int, str]] = [(func, len(inspect.signature(func).parameters) - 1, shorthand) for func, shorthand in [
    (sdBox, "box"),
    (sdRingSegment, "arc"),
    (sdSegment, "segment"),
    (sdCappedCylinder, "cylinder"),
    (sdCappedCone, "capped_cone"),
    (sdPoint, "point")
]]