"""Binary .rflxq8 Q8_0 pre-packed weight format (Track A serializer).

Exact mirror of android/app/src/main/cpp/reflex_decision_scorer.h.
Header (96 B, little-endian):
  magic[8]="RFLXQ8V1", u32 arch,layers,d,d_ff,heads,kv_heads,vocab_size,
  max_L,K,num_globals,num_hazards,lineage_origin, f32 temperature,conformal_q,
  f32 hazard_thresholds[4], u32 header_size, u32 reserved, u64 payload_bytes.
Payload (deterministic order, sizes derived from header):
  embedding_q  : vocab*d int8 (row-major)
  embedding_sc : vocab f32 (per-row Q8_0 scales)
  per layer: qkv,o,up,gate,down -- each = pre-packed 32x4 SME2 int8 panel
    bytes (layout of native/sme2_gemm_packed.S: [n_tiles][k_steps][128B],
    each 128B = 2x64B halves, each 64B = 16 cols x 4 k-bytes) + out f32 scales.
  listwise_head [K+num_globals+1, d], copy_span_head [2, d],
  hazard_head [num_hazards, d] -- same packed+scales form.
Stdlib only.
"""
from __future__ import annotations

import struct
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence

MAGIC = b"RFLXQ8V1"
ARCH_MODERNBERT_149M = 1
ARCH_QWEN3_0_6B_BIDIR = 2
LINEAGE_CLEAN_PUBLIC = 0x01
LINEAGE_TEACHER_DISTILLED_PRIVATE = 0xFF
HEADER_SIZE = 96
_HEADER = struct.Struct("<8s12I2f4fIIQ")
assert _HEADER.size == HEADER_SIZE
LAYER_TENSORS = ("qkv", "o", "up", "gate", "down")
HEAD_TENSORS = ("listwise_head", "copy_span_head", "hazard_head")


def _ceil_div(a: int, b: int) -> int:
    return -(-a // b)


def packed_bytes(out_features: int, in_features: int) -> int:
    """Bytes of one pre-packed 32x4 SME2 panel tensor [out, in]."""
    return _ceil_div(out_features, 32) * _ceil_div(in_features, 4) * 128


def pack_matrix_32x4(matrix: Sequence[Sequence[int]]) -> bytes:
    """Pack int8 matrix [N][K] into sme2_gemm_packed.S B-panel layout."""
    n = len(matrix)
    kdim = len(matrix[0]) if n else 0
    if any(len(r) != kdim for r in matrix):
        raise ValueError("ragged matrix")
    n_tiles, k_steps = _ceil_div(n, 32), _ceil_div(kdim, 4)
    out = bytearray(n_tiles * k_steps * 128)
    for ni in range(n):
        row = matrix[ni]
        for ki in range(kdim):
            v = int(row[ki])
            if not -128 <= v <= 127:
                raise ValueError(f"int8 out of range: {v}")
            tile, within = divmod(ni, 32)
            step, krem = divmod(ki, 4)
            half, col = divmod(within, 16)
            off = (tile * k_steps + step) * 128 + half * 64 + col * 4 + krem
            out[off] = v & 0xFF
    return bytes(out)


def pack_flat_32x4(flat: bytes | Sequence[int], n: int, kdim: int) -> bytes:
    if len(flat) != n * kdim:
        raise ValueError("flat size mismatch")
    rows = []
    for i in range(n):
        seg = flat[i * kdim:(i + 1) * kdim]
        rows.append([b - 256 if isinstance(b, int) and b > 127 else int(b) for b in seg]
                    if isinstance(flat, (bytes, bytearray)) else [int(x) for x in seg])
    return pack_matrix_32x4(rows)


def unpack_matrix_32x4(data: bytes, n: int, kdim: int) -> list[list[int]]:
    if len(data) != packed_bytes(n, kdim):
        raise ValueError(f"packed size {len(data)} != expected {packed_bytes(n, kdim)}")
    k_steps = _ceil_div(kdim, 4)
    out = [[0] * kdim for _ in range(n)]
    for ni in range(n):
        for ki in range(kdim):
            tile, within = divmod(ni, 32)
            step, krem = divmod(ki, 4)
            half, col = divmod(within, 16)
            b = data[(tile * k_steps + step) * 128 + half * 64 + col * 4 + krem]
            out[ni][ki] = b - 256 if b > 127 else b
    return out


@dataclass
class PackedTensor:
    packed: bytes
    scales: list[float]
    out_features: int
    in_features: int

    @classmethod
    def from_matrix(cls, matrix: Sequence[Sequence[int]], scales: Sequence[float]) -> "PackedTensor":
        if len(scales) != len(matrix):
            raise ValueError("scales/out mismatch")
        return cls(pack_matrix_32x4(matrix), [float(s) for s in scales],
                   len(matrix), len(matrix[0]) if matrix else 0)

    def to_matrix(self) -> list[list[int]]:
        return unpack_matrix_32x4(self.packed, self.out_features, self.in_features)


@dataclass
class RflxQ8Header:
    arch: int = ARCH_MODERNBERT_149M
    layers: int = 1
    d: int = 32
    d_ff: int = 64
    heads: int = 4
    kv_heads: int = 2
    vocab_size: int = 128
    max_L: int = 384
    K: int = 48
    num_globals: int = 7
    num_hazards: int = 4
    lineage_origin: int = LINEAGE_CLEAN_PUBLIC
    temperature: float = 1.0
    conformal_q: float = 0.1
    hazard_thresholds: tuple[float, float, float, float] = (0.5, 0.5, 0.5, 0.5)

    @property
    def head_dim(self) -> int:
        return self.d // self.heads if self.heads else 0

    @property
    def qkv_out(self) -> int:
        return (self.heads + 2 * self.kv_heads) * self.head_dim

    @property
    def listwise_out(self) -> int:
        return self.K + self.num_globals + 1  # candidates + globals + ABSTAIN

    def validate(self) -> None:
        if self.arch not in (ARCH_MODERNBERT_149M, ARCH_QWEN3_0_6B_BIDIR):
            raise ValueError(f"bad arch {self.arch}")
        if self.lineage_origin not in (LINEAGE_CLEAN_PUBLIC, LINEAGE_TEACHER_DISTILLED_PRIVATE):
            raise ValueError(f"bad lineage_origin {self.lineage_origin:#x}")
        if not (1 <= self.layers <= 64 and 1 <= self.d <= 8192 and 1 <= self.d_ff <= 32768):
            raise ValueError("dims out of range")
        if self.heads < 1 or self.d % self.heads != 0 or not (1 <= self.kv_heads <= self.heads):
            raise ValueError("bad heads/kv_heads")
        if self.num_globals != 7 or self.num_hazards != 4:
            raise ValueError("num_globals must be 7 and num_hazards 4")
        if not (1 <= self.K <= 48 and 16 <= self.max_L <= 8192 and self.vocab_size >= 1):
            raise ValueError("K/max_L/vocab out of range")
        if not (self.temperature > 0 and 0.0 <= self.conformal_q <= 1.0):
            raise ValueError("bad temperature/conformal_q")
        if len(self.hazard_thresholds) != 4:
            raise ValueError("hazard_thresholds must have 4 entries")

    def tensor_shapes(self) -> dict[str, tuple[int, int]]:
        shapes = {"qkv": (self.qkv_out, self.d), "o": (self.d, self.d),
                  "up": (self.d_ff, self.d), "gate": (self.d_ff, self.d),
                  "down": (self.d, self.d_ff),
                  "listwise_head": (self.listwise_out, self.d),
                  "copy_span_head": (2, self.d), "hazard_head": (self.num_hazards, self.d)}
        return shapes

    def expected_payload_bytes(self) -> int:
        total = self.vocab_size * self.d + self.vocab_size * 4
        shapes = self.tensor_shapes()
        for _ in range(self.layers):
            for name in LAYER_TENSORS:
                o, i = shapes[name]
                total += packed_bytes(o, i) + o * 4
        for name in HEAD_TENSORS:
            o, i = shapes[name]
            total += packed_bytes(o, i) + o * 4
        return total

    def pack(self, payload_bytes: int) -> bytes:
        self.validate()
        return _HEADER.pack(MAGIC, self.arch, self.layers, self.d, self.d_ff, self.heads,
                            self.kv_heads, self.vocab_size, self.max_L, self.K,
                            self.num_globals, self.num_hazards, self.lineage_origin,
                            float(self.temperature), float(self.conformal_q),
                            *[float(x) for x in self.hazard_thresholds],
                            HEADER_SIZE, 0, int(payload_bytes))

    @classmethod
    def unpack(cls, data: bytes) -> tuple["RflxQ8Header", int]:
        if len(data) < HEADER_SIZE:
            raise ValueError("truncated .rflxq8 header")
        vals = _HEADER.unpack_from(data, 0)
        if vals[0] != MAGIC:
            raise ValueError(f"bad magic {vals[0]!r}")
        if vals[19] != HEADER_SIZE:
            raise ValueError(f"bad header_size {vals[19]}")
        h = cls(arch=vals[1], layers=vals[2], d=vals[3], d_ff=vals[4], heads=vals[5],
                kv_heads=vals[6], vocab_size=vals[7], max_L=vals[8], K=vals[9],
                num_globals=vals[10], num_hazards=vals[11], lineage_origin=vals[12],
                temperature=vals[13], conformal_q=vals[14],
                hazard_thresholds=(vals[15], vals[16], vals[17], vals[18]))
        h.validate()
        return h, int(vals[21])


@dataclass
class RflxQ8Model:
    header: RflxQ8Header
    embedding_q: bytes = b""               # vocab*d int8 bytes (unsigned storage)
    embedding_scales: list[float] = field(default_factory=list)
    layers: list[dict[str, PackedTensor]] = field(default_factory=list)
    heads: dict[str, PackedTensor] = field(default_factory=dict)

    def to_bytes(self) -> bytes:
        h = self.header
        h.validate()
        if len(self.embedding_q) != h.vocab_size * h.d:
            raise ValueError("embedding size mismatch")
        if len(self.embedding_scales) != h.vocab_size:
            raise ValueError("embedding scales mismatch")
        if len(self.layers) != h.layers:
            raise ValueError("layer count mismatch")
        shapes = h.tensor_shapes()
        parts: list[bytes] = [bytes(self.embedding_q),
                              struct.pack(f"<{h.vocab_size}f", *self.embedding_scales)]
        def emit(t: PackedTensor, name: str) -> None:
            o, i = shapes[name]
            if (t.out_features, t.in_features) != (o, i) or len(t.packed) != packed_bytes(o, i) \
                    or len(t.scales) != o:
                raise ValueError(f"tensor {name} shape mismatch")
            parts.append(t.packed)
            parts.append(struct.pack(f"<{o}f", *t.scales))
        for layer in self.layers:
            for name in LAYER_TENSORS:
                emit(layer[name], name)
        for name in HEAD_TENSORS:
            emit(self.heads[name], name)
        payload = b"".join(parts)
        if len(payload) != h.expected_payload_bytes():
            raise ValueError("payload size mismatch")
        return h.pack(len(payload)) + payload

    @classmethod
    def from_bytes(cls, data: bytes) -> "RflxQ8Model":
        h, payload_bytes = RflxQ8Header.unpack(data)
        if payload_bytes != h.expected_payload_bytes():
            raise ValueError("payload_bytes != expected from header dims")
        if len(data) != HEADER_SIZE + payload_bytes:
            raise ValueError("file size != header+payload")
        off = HEADER_SIZE
        emb_n = h.vocab_size * h.d
        emb = bytes(data[off:off + emb_n]); off += emb_n
        emb_sc = list(struct.unpack_from(f"<{h.vocab_size}f", data, off)); off += h.vocab_size * 4
        shapes = h.tensor_shapes()
        def take(name: str) -> PackedTensor:
            nonlocal off
            o, i = shapes[name]
            n = packed_bytes(o, i)
            packed = bytes(data[off:off + n]); off += n
            scales = list(struct.unpack_from(f"<{o}f", data, off)); off += o * 4
            return PackedTensor(packed, scales, o, i)
        layers = [{name: take(name) for name in LAYER_TENSORS} for _ in range(h.layers)]
        heads = {name: take(name) for name in HEAD_TENSORS}
        if off != len(data):
            raise ValueError("trailing bytes")
        return cls(h, emb, emb_sc, layers, heads)

    def write(self, path: str | Path) -> Path:
        p = Path(path)
        p.write_bytes(self.to_bytes())
        return p

    @classmethod
    def read(cls, path: str | Path) -> "RflxQ8Model":
        return cls.from_bytes(Path(path).read_bytes())


def quantize_row_q8_0(values: Sequence[float]) -> tuple[list[int], float]:
    """Per-row symmetric Q8_0 quantize -> (int8 codes, scale)."""
    amax = max((abs(float(v)) for v in values), default=0.0)
    scale = amax / 127.0 if amax > 0 else 1.0
    codes = [max(-127, min(127, int(round(float(v) / scale)))) for v in values]
    return codes, scale


def make_tiny_model(seed: int = 7, **header_kw) -> RflxQ8Model:
    """Deterministic small model for tests/exporter smoke (no trained weights)."""
    import random
    h = RflxQ8Header(**header_kw)
    rng = random.Random(seed)
    emb = bytes(rng.randrange(256) for _ in range(h.vocab_size * h.d))
    emb_sc = [0.02] * h.vocab_size
    shapes = h.tensor_shapes()
    def tensor(name: str) -> PackedTensor:
        o, i = shapes[name]
        mat = [[rng.randint(-8, 8) for _ in range(i)] for _ in range(o)]
        return PackedTensor.from_matrix(mat, [0.05] * o)
    layers = [{name: tensor(name) for name in LAYER_TENSORS} for _ in range(h.layers)]
    heads = {name: tensor(name) for name in HEAD_TENSORS}
    return RflxQ8Model(h, emb, emb_sc, layers, heads)


__all__ = ["MAGIC", "HEADER_SIZE", "ARCH_MODERNBERT_149M", "ARCH_QWEN3_0_6B_BIDIR",
           "LINEAGE_CLEAN_PUBLIC", "LINEAGE_TEACHER_DISTILLED_PRIVATE", "LAYER_TENSORS",
           "HEAD_TENSORS", "PackedTensor", "RflxQ8Header", "RflxQ8Model", "packed_bytes",
           "pack_matrix_32x4", "pack_flat_32x4", "unpack_matrix_32x4",
           "quantize_row_q8_0", "make_tiny_model"]
