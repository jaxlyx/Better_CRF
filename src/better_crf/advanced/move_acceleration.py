"""Float64 CUDA evaluation of the original single/swap/three-cycle gains.

This changes execution only: all candidates, arithmetic order, hard domains,
tie-breaking, move budgets and CPU full-score verification are retained.
"""
from __future__ import annotations

import time
import weakref

import numpy as np
import torch


class CudaMoveGains:
    def __init__(self, problem, device):
        self.device = torch.device(device)
        required = problem.factors.nbytes
        if required + 64 * 1024**2 > torch.cuda.mem_get_info(self.device)[0] * .65:
            raise MemoryError("Insufficient free VRAM for the optional move cache.")
        # Keep canonical float32 factors; convert each gathered value to
        # float64 BEFORE subtraction, exactly as the NumPy reference does.
        self.factors = torch.as_tensor(problem.factors, device=self.device)
        self.edge_index = torch.as_tensor(problem.edge_index, device=self.device)
        self.allowed = torch.as_tensor(problem.allowed, device=self.device)
        self.topology = {}
        self.calls = 0
        self.seconds = 0.

    def _rows(self, rows):
        key = id(rows)
        cached = self.topology.get(key)
        if cached is not None and cached[0]() is rows:
            return cached[1], cached[2]
        # No in-place mutation of the caller's candidate rows.
        tensor = torch.tensor(rows, dtype=torch.long, device=self.device)
        pairs = {}
        for a in range(rows.shape[1]):
            for b in range(a+1, rows.shape[1]):
                i, j = tensor[:, a], tensor[:, b]
                edge = self.edge_index[i, j]
                pairs[a, b] = (edge.clamp_min(0), edge >= 0, i < j)
        # Each problem normally reuses just the pair and triple candidate rows.
        if len(self.topology) >= 4:
            self.topology.clear()
        self.topology[key] = (weakref.ref(rows), tensor, pairs)
        return tensor, pairs

    def _pair(self, topology, a, b):
        edge, good, forward = topology
        value = self.factors[edge, torch.where(forward, a, b),
                             torch.where(forward, b, a)].double()
        return value.masked_fill(~good, 0.)

    @torch.no_grad()
    def gains(self, y, rows, states, fields):
        started = time.perf_counter()
        candidate_rows, topology = self._rows(rows)
        yy = torch.as_tensor(y, dtype=torch.long, device=self.device)
        new = torch.as_tensor(states, dtype=torch.long, device=self.device)
        old = yy[candidate_rows]
        values = torch.as_tensor(fields, dtype=torch.float64, device=self.device)
        differences = values[candidate_rows, new] - values[candidate_rows, old]
        # Explicit left-to-right addition matches np.sum over 1--3 columns.
        gain = torch.zeros(len(rows), dtype=torch.float64, device=self.device)
        for column in range(rows.shape[1]):
            gain = gain + differences[:, column]
        for a in range(rows.shape[1]):
            for b in range(a+1, rows.shape[1]):
                pair = topology[a, b]
                correction = self._pair(pair, new[:, a], new[:, b])
                correction = correction - self._pair(pair, new[:, a], old[:, b])
                correction = correction - self._pair(pair, old[:, a], new[:, b])
                correction = correction + self._pair(pair, old[:, a], old[:, b])
                gain = gain + correction
        gain.masked_fill_(~self.allowed[candidate_rows, new].all(dim=1), -torch.inf)
        result = gain.cpu().numpy()
        self.calls += 1
        self.seconds += time.perf_counter()-started
        return result


def accelerated_gains(problem, y, rows, states, fields):
    """Return None for the original CPU path when acceleration is unavailable."""
    device = getattr(problem, "move_backend", "cpu")
    if (not str(device).startswith("cuda") or len(rows) < 1000
            or rows.shape[1] not in {1, 2, 3} or not len(problem.edges)
            or getattr(problem, "_move_cuda_unavailable", False)):
        return None
    try:
        accelerator = getattr(problem, "_move_cuda", None)
        if accelerator is None:
            accelerator = CudaMoveGains(problem, device)
            problem._move_cuda = accelerator
        return accelerator.gains(y, rows, states, fields)
    except (torch.cuda.OutOfMemoryError, MemoryError) as error:
        problem._move_cuda = None
        problem._move_cuda_unavailable = True
        problem._move_cuda_fallback = str(error)
        return None
