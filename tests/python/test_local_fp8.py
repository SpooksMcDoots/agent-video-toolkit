"""Scaled 8-bit weights for local models. Needs torch and a GPU, so it runs only in a tool's own environment:

    .local-gpu/envs/image_edit/Scripts/python -m unittest discover -s tests/python -p test_local_fp8.py
"""
import json
import struct
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "local"))

try:
    import torch
    ready = torch.cuda.is_available()
except ImportError:
    ready = False


@unittest.skipUnless(ready, "needs torch and an NVIDIA GPU")
class Fp8(unittest.TestCase):
    def _file(self, folder, tensors):
        """A safetensors file, without needing the library."""
        import fp8
        names = {v: k for k, v in fp8.DTYPES.items()}
        header, body = {}, b""
        for name, tensor in tensors.items():
            raw = tensor.contiguous().view(-1).view(torch.uint8).numpy().tobytes()
            header[name] = {"dtype": names[tensor.dtype], "shape": list(tensor.shape),
                            "data_offsets": [len(body), len(body) + len(raw)]}
            body += raw
        text = json.dumps(header).encode()
        path = Path(folder) / "m.safetensors"
        path.write_bytes(struct.pack("<Q", len(text)) + text + body)
        return path

    def test_layers_give_the_same_answer_staying_or_passing_and_leave_the_gpu_after(self):
        import fp8
        torch.manual_seed(0)
        tensors, expected = {}, torch.randn(5, 64, dtype=torch.bfloat16)
        x = expected.cuda()
        expected = x
        for i in range(3):
            weight, scale = torch.randn(64, 64).to(torch.float8_e4m3fn), torch.rand(64, 1).to(torch.bfloat16)
            bias = torch.randn(64, dtype=torch.bfloat16)
            tensors |= {f"{i}.weight": weight, f"{i}.weight_scale": scale, f"{i}.bias": bias}
            real = weight.to(torch.bfloat16) * scale
            expected = torch.nn.functional.linear(expected, real.cuda(), bias.cuda())
        with tempfile.TemporaryDirectory() as tmp, torch.no_grad():
            path = self._file(tmp, tensors)
            for spare_gb, passing, in_ram in ((0, 0, True), (1000, 3, True), (0, 0, False)):
                model = torch.nn.Sequential(*(torch.nn.Linear(64, 64, device="meta") for _ in range(3)))
                shelves = [fp8.Shelf(in_ram) for _ in range(3)]
                fp8.fill(model, path, "weight_scale", lambda name: shelves[int(name[0])])
                fp8.Shelf.CHUNK = 1000  # smaller than a weight
                streamed = fp8.Streamed(list(model), shelves, spare_gb)
                streamed.load()
                self.assertEqual(len(streamed.passing), passing)
                self.assertTrue(torch.equal(model(x), expected))
                streamed.unload()
                self.assertTrue(all(layer.weight.device.type != "cuda" for layer in model))

    def test_a_file_without_all_weights_is_refused(self):
        import fp8
        with tempfile.TemporaryDirectory() as tmp:
            path = self._file(tmp, {"weight": torch.zeros(4, 4, dtype=torch.bfloat16)})
            shelf = fp8.Shelf()
            with self.assertRaisesRegex(ValueError, "bias"):
                fp8.fill(torch.nn.Linear(4, 4, device="meta"), path, "weight_scale", lambda _: shelf)


if __name__ == "__main__":
    unittest.main()
