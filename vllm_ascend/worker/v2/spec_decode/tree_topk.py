# SPDX-License-Identifier: Apache-2.0
"""Optional AscendC candidate selection for the Domino Tree proposal loop."""

import ctypes
from pathlib import Path

import torch
import torch_npu


class AscendTreeTopK:
    TILE = 2048
    OUTPUT_WIDTH = 32
    MAX_ROWS = 40
    ALIGNMENT = 64

    def __init__(self, library: str, device: torch.device):
        path = Path(library).expanduser().resolve()
        try:
            self.library = ctypes.CDLL(str(path))
            abi = self.library.tree_topk_a2_abi
            launch = self.library.tree_topk_a2_launch
        except (OSError, AttributeError) as exc:
            raise RuntimeError(f"Could not load the Ascend Tree TopK bridge at {path}") from exc
        abi.argtypes = []
        abi.restype = ctypes.c_uint32
        if abi() != 1:
            raise RuntimeError(f"Unsupported Ascend Tree TopK ABI at {path}")
        launch.argtypes = [ctypes.c_void_p] * 5 + [
            ctypes.c_uint32, ctypes.c_uint32, ctypes.c_uint64,
        ]
        launch.restype = ctypes.c_int
        self.launch = launch
        self.ramp = torch.arange(self.TILE, dtype=torch.int32, device=device)

    def supports(self, logits: torch.Tensor, width: int) -> bool:
        if logits.ndim != 2 or logits.device.type != "npu" or logits.dtype != torch.bfloat16:
            return False
        rows, vocab = logits.shape
        return (
            0 < width <= self.OUTPUT_WIDTH
            and 0 < rows <= self.MAX_ROWS
            and self.OUTPUT_WIDTH <= vocab < 2 ** 31
            and vocab % self.ALIGNMENT == 0
            and logits.stride(1) == 1
            and logits.stride(0) >= vocab
            and logits.stride(0) % self.ALIGNMENT == 0
            and logits.data_ptr() % 32 == 0
            and int(torch_npu.get_npu_format(logits)) == int(torch_npu.Format.ND)
        )

    def __call__(self, logits: torch.Tensor, width: int) -> tuple[torch.Tensor, torch.Tensor]:
        rows, vocab = logits.shape
        shape = (rows, self.OUTPUT_WIDTH)
        values = torch.empty(shape, dtype=torch.bfloat16, device=logits.device)
        ids = torch.empty(shape, dtype=torch.int32, device=logits.device)
        stream = torch.npu.current_stream(logits.device)
        status = self.launch(
            stream.npu_stream, logits.data_ptr(), values.data_ptr(), ids.data_ptr(),
            self.ramp.data_ptr(), rows, vocab, logits.stride(0),
        )
        if status:
            raise RuntimeError(f"Ascend Tree TopK launch rejected its arguments (status={status})")
        # Raw ACL launch bypasses PyTorch's allocator stream tracking.
        logits.record_stream(stream)
        self.ramp.record_stream(stream)
        return values[:, :width].float(), ids[:, :width].long()
