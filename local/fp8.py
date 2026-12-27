"""Run models stored in scaled 8-bit files that are larger than the graphics card.

Weights are grouped in Shelves, which move to the GPU as one block. That is far faster than
tensor by tensor. Each weight becomes 16-bit only while its layer runs.
"""
import json
import struct

import torch
import torch.nn.functional as F
from torch import nn

DTYPES = {"BF16": torch.bfloat16, "F32": torch.float32, "F8_E4M3": torch.float8_e4m3fn}


class ScaledLinear(nn.Module):
    """nn.Linear whose 8-bit weight is multiplied by a scale."""

    def __init__(self, bias):
        super().__init__()
        self.weight = self.scale = None
        self.bias = None
        self.has_bias = bias

    def forward(self, x):
        return F.linear(x, self.weight.to(x.dtype) * self.scale.to(x.dtype), self.bias)


def read_header(path):
    """Tensor name -> (dtype, shape, start, end) in the file.

    Read by hand because safetensors maps the file, and Windows then reserves its whole size
    a second time while the weights are copied.
    """
    with open(path, "rb") as f:
        size = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(size))
    header.pop("__metadata__", None)
    return {name: (DTYPES[t["dtype"]], t["shape"], *(8 + size + o for o in t["data_offsets"]))
            for name, t in header.items()}


class Shelf:
    """A set of tensors that is on the GPU between load() and unload().

    In between it waits in RAM, or with in_ram=False only in its file. The second is for what is
    needed once per job: Windows still caches the file, but gives that memory up when asked.
    """

    CHUNK = 64 << 20

    def __init__(self, in_ram=True):
        self.slots = []  # (module, attribute, dtype, shape, offset, bytes, position in the file)
        self.size = 0
        self.in_ram = in_ram
        self.ram = self.path = None

    def add(self, module, attribute, dtype, shape, start, end):
        self.slots.append((module, attribute, dtype, shape, self.size, end - start, start))
        self.size += (end - start + 255) // 256 * 256

    def open(self, path):
        self.path = path
        if self.in_ram:
            self.ram = torch.empty(self.size, dtype=torch.uint8, pin_memory=True)
            self._read(memoryview(self.ram.numpy()))
        self.unload()

    def _read(self, view=None, gpu=None):
        """From the file into RAM, or through a small buffer to the GPU."""
        buffer = None if gpu is None else torch.empty(self.CHUNK, dtype=torch.uint8, pin_memory=True)
        with open(self.path, "rb", buffering=0) as f:
            for *_, offset, length, position in sorted(self.slots, key=lambda slot: slot[-1]):
                f.seek(position)
                for start in range(offset, offset + length, self.CHUNK):
                    size = min(self.CHUNK, offset + length - start)
                    target = view[start:start + size] if gpu is None else memoryview(buffer.numpy())[:size]
                    if f.readinto(target) != size:
                        raise EOFError(f"{self.path} is shorter than its header says; run setup again")
                    if gpu is not None:
                        gpu[start:start + size].copy_(buffer[:size])

    def _point_at(self, block):
        for module, attribute, dtype, shape, offset, length, _ in self.slots:
            tensor = block[offset:offset + length].view(dtype).view(shape)
            if attribute in module._parameters:
                module._parameters[attribute] = nn.Parameter(tensor, requires_grad=False)
            else:
                setattr(module, attribute, tensor)

    def load(self):
        if self.in_ram:
            block = self.ram.to("cuda")
        else:
            block = torch.empty(self.size, dtype=torch.uint8, device="cuda")
            self._read(gpu=block)
        self._point_at(block)

    def unload(self):
        self._point_at(self.ram if self.in_ram else torch.empty(self.size, dtype=torch.uint8, device="meta"))


def fill(model, path, scale_name, shelf_for, rename=lambda name: name):
    """Put the file's weights into `model`, which was built without any.

    shelf_for(name) says which Shelf a tensor belongs to, or None to leave it out.
    """
    header = {rename(name): entry for name, entry in read_header(path).items()}
    shelves = {}
    for name, entry in header.items():
        shelf = shelf_for(name)
        owner, _, attribute = name.rpartition(".")
        if shelf is None or attribute not in ("weight", "bias"):
            continue
        scale = header.get(f"{owner}.{scale_name}")
        module = model.get_submodule(owner)
        if scale and not isinstance(module, ScaledLinear):
            parent, _, child = owner.rpartition(".")
            module = ScaledLinear(module.bias is not None)
            setattr(model.get_submodule(parent), child, module)
            shelf.add(module, "scale", *scale)
        shelf.add(module, attribute, *entry)
        shelves[id(shelf)] = shelf
    missing = [name for name, _ in model.named_parameters() if name not in header]
    if missing:
        raise ValueError(f"{path} lacks {len(missing)} weights, such as {missing[0]}")
    for shelf in shelves.values():
        shelf.open(path)
    for module in model.modules():  # small tables that are computed, not stored
        for name, buffer in module._buffers.items():
            module._buffers[name] = buffer.to("cuda") if buffer is not None else None
    return model.eval()


class Streamed:
    """Keeps as many layers on the GPU as fit, and passes the others through one at a time."""

    def __init__(self, layers, shelves, spare_gb):
        self.shelves, self.spare = shelves, spare_gb * 1e9
        self.passing = set()
        for layer, shelf in zip(layers, shelves):
            layer.register_forward_pre_hook(lambda *_, s=shelf: s.load() if id(s) in self.passing else None)
            layer.register_forward_hook(lambda *_, s=shelf: s.unload() if id(s) in self.passing else None)

    def load(self):
        torch.cuda.empty_cache()
        room = torch.cuda.mem_get_info()[0] - self.spare
        staying = max(0, min(len(self.shelves), int(room // self.shelves[0].size)))
        self.passing = {id(s) for s in self.shelves[staying:]}
        for shelf in self.shelves[:staying]:
            shelf.load()
        print(f"{staying} of {len(self.shelves)} layers stay on the GPU", flush=True)

    def unload(self):
        for shelf in self.shelves:
            shelf.unload()
        torch.cuda.empty_cache()
