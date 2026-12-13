"""Image-to-LaTeX transformer: CNN encoder + autoregressive transformer
decoder cross-attending over image features.

The encoder is the trained symbol classifier's conv trunk with its
classification head AND its global pool removed. The pool matters: in
SymbolClassifier the AdaptiveAvgPool2d(1) lives at the end of `features`,
not in `classifier`, so dropping only the head would collapse every image to
a single 1x1 feature and destroy the spatial layout the decoder needs.
`features[:-1]` keeps a (128, H/4, W/4) grid.

Warm start is mandatory: `build_from_classifier` refuses to run without the
trained checkpoint rather than silently falling back to a random encoder.

v2 adds an optional context encoder: transformer self-attention layers over
the CNN grid. The trunk only sees ~18px around each cell, so without them no
image region ever learns about another (e.g. "I'm inside a numerator") until
the decoder cross-attends. `num_encoder_layers=0` is exactly the v1 model.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import torch
from torch import nn

from src.data.latex_tokenizer import BOS, EOS, PAD, TOKEN_TO_ID, VOCAB
from src.models.classifier import SymbolClassifier

TRUNK_CHANNELS = 128
TRUNK_STRIDE = 4


def _sinusoid(positions: int, dim: int, device=None) -> torch.Tensor:
    """(positions, dim) standard sinusoidal table; dim must be even."""
    pos = torch.arange(positions, device=device, dtype=torch.float32).unsqueeze(1)
    div = torch.exp(torch.arange(0, dim, 2, device=device, dtype=torch.float32) * (-math.log(10000.0) / dim))
    table = torch.zeros(positions, dim, device=device)
    table[:, 0::2] = torch.sin(pos * div)
    table[:, 1::2] = torch.cos(pos * div)
    return table


class PositionalEncoding2D(nn.Module):
    """Separate sinusoidal encodings for row and column, each d_model/2,
    concatenated -- NOT a 1D encoding over the flattened grid. Superscript
    vs subscript is purely a vertical offset, so row position has to be an
    explicit, independent signal rather than something the decoder would
    have to recover from a raster-scan index."""

    def __init__(self, d_model: int) -> None:
        super().__init__()
        if d_model % 4:
            raise ValueError("d_model must be divisible by 4 (two sin/cos halves)")
        self.half = d_model // 2

    def forward(self, feats: torch.Tensor) -> torch.Tensor:
        """feats: (B, d_model, H, W) -> same shape with PE added."""
        _, _, h, w = feats.shape
        rows = _sinusoid(h, self.half, feats.device)  # (H, d/2)
        cols = _sinusoid(w, self.half, feats.device)  # (W, d/2)
        pe = torch.cat(
            [rows[:, None, :].expand(h, w, self.half), cols[None, :, :].expand(h, w, self.half)], dim=-1
        )  # (H, W, d)
        return feats + pe.permute(2, 0, 1).unsqueeze(0)


class Im2LatexModel(nn.Module):
    def __init__(
        self,
        trunk: nn.Sequential,
        vocab_size: int = len(VOCAB),
        d_model: int = 256,
        num_layers: int = 4,
        nhead: int = 8,
        dim_feedforward: int = 1024,
        dropout: float = 0.2,
        max_len: int = 96,
        freeze_trunk_batchnorm: bool = True,
        num_encoder_layers: int = 0,
        encoder_stride: int = TRUNK_STRIDE,
    ) -> None:
        super().__init__()
        self.trunk = trunk
        self.freeze_trunk_batchnorm = freeze_trunk_batchnorm
        self.proj = nn.Conv2d(TRUNK_CHANNELS, d_model, kernel_size=1)
        self.pos2d = PositionalEncoding2D(d_model)
        self.enc_dropout = nn.Dropout(dropout)

        # Context encoder over the grid. Self-attention cost grows with the
        # square of the cell count, so it can run on a 2x-pooled grid
        # (encoder_stride=8); its output is then upsampled and added back to
        # the full-resolution stride-4 features the decoder reads.
        if encoder_stride % TRUNK_STRIDE or encoder_stride < TRUNK_STRIDE:
            raise ValueError(f"encoder_stride must be a multiple of {TRUNK_STRIDE}")
        self.context_pool = encoder_stride // TRUNK_STRIDE
        self.context = None
        if num_encoder_layers:
            enc_layer = nn.TransformerEncoderLayer(
                d_model, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True
            )
            self.context = nn.TransformerEncoder(enc_layer, num_encoder_layers, enable_nested_tensor=False)

        self.d_model = d_model
        self.max_len = max_len
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=TOKEN_TO_ID[PAD])
        self.register_buffer("pos1d", _sinusoid(max_len, d_model), persistent=False)
        self.dec_dropout = nn.Dropout(dropout)
        layer = nn.TransformerDecoderLayer(
            d_model, nhead, dim_feedforward, dropout, batch_first=True, norm_first=True
        )
        self.decoder = nn.TransformerDecoder(layer, num_layers, norm=nn.LayerNorm(d_model))
        self.out = nn.Linear(d_model, vocab_size)

    def train(self, mode: bool = True):
        """The trunk's BatchNorm running stats come from tightly-cropped
        single symbols; full expressions are mostly whitespace. Updating
        those stats on expression batches would silently shift the warm-
        started features, so BN stays in eval mode (weights still train)."""
        super().train(mode)
        if self.freeze_trunk_batchnorm:
            for m in self.trunk.modules():
                if isinstance(m, nn.BatchNorm2d):
                    m.eval()
        return self

    def encode(self, images: torch.Tensor, image_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """images: (B, 1, H, W) normalized; image_mask: (B, H, W) True = real pixel.
        Returns memory (B, H'*W', d) and memory_key_padding_mask (B, H'*W'),
        True = padding (PyTorch's convention)."""
        feats = self.proj(self.trunk(images))  # (B, d, H', W')
        feats = self.enc_dropout(self.pos2d(feats))
        b, d, h, w = feats.shape
        valid = nn.functional.max_pool2d(image_mask[:, None].float(), TRUNK_STRIDE)[:, 0] > 0
        valid = valid[:, :h, :w]
        if self.context is not None:
            feats = feats + self._context(feats, valid)
        memory = feats.flatten(2).transpose(1, 2)
        return memory, ~valid.reshape(b, h * w)

    def _context(self, feats: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
        """What self-attention adds on top of the local features: the
        encoder's output minus its input (the sum of its residual branches),
        upsampled back to the stride-4 grid when it ran on a pooled one."""
        b, d, h, w = feats.shape
        k = self.context_pool
        x, v = feats, valid
        if k > 1:
            x = nn.functional.avg_pool2d(feats, k, ceil_mode=True)
            v = nn.functional.max_pool2d(valid[:, None].float(), k, ceil_mode=True)[:, 0] > 0
        hh, ww = x.shape[-2:]
        tokens = x.flatten(2).transpose(1, 2)
        delta = self.context(tokens, src_key_padding_mask=~v.reshape(b, hh * ww)) - tokens
        delta = delta.transpose(1, 2).reshape(b, d, hh, ww)
        if k > 1:
            delta = nn.functional.interpolate(delta, scale_factor=k, mode="nearest")[:, :, :h, :w]
        return delta

    def _decode_step(self, tgt: torch.Tensor, memory: torch.Tensor, memory_pad: torch.Tensor) -> torch.Tensor:
        seq = tgt.shape[1]
        x = self.embed(tgt) * math.sqrt(self.d_model) + self.pos1d[:seq]
        causal = torch.triu(torch.ones(seq, seq, dtype=torch.bool, device=tgt.device), diagonal=1)
        x = self.decoder(
            self.dec_dropout(x),
            memory,
            tgt_mask=causal,
            tgt_key_padding_mask=tgt == TOKEN_TO_ID[PAD],
            memory_key_padding_mask=memory_pad,
        )
        return self.out(x)

    def forward(self, images: torch.Tensor, image_mask: torch.Tensor, tgt_in: torch.Tensor) -> torch.Tensor:
        """Teacher-forced logits (B, T, vocab) for input tokens tgt_in (B, T)."""
        memory, memory_pad = self.encode(images, image_mask)
        return self._decode_step(tgt_in, memory, memory_pad)

    @torch.no_grad()
    def greedy_decode(self, images: torch.Tensor, image_mask: torch.Tensor, max_len: int | None = None) -> list[list[int]]:
        max_len = min(max_len or self.max_len, self.max_len)
        memory, memory_pad = self.encode(images, image_mask)
        b = images.shape[0]
        seq = torch.full((b, 1), TOKEN_TO_ID[BOS], dtype=torch.long, device=images.device)
        done = torch.zeros(b, dtype=torch.bool, device=images.device)
        banned = [TOKEN_TO_ID[PAD], TOKEN_TO_ID[BOS], TOKEN_TO_ID["<unk>"]]  # never valid outputs
        for _ in range(max_len - 1):
            logits = self._decode_step(seq, memory, memory_pad)[:, -1]
            logits[:, banned] = float("-inf")
            next_tok = logits.argmax(-1)
            next_tok = torch.where(done, torch.full_like(next_tok, TOKEN_TO_ID[PAD]), next_tok)
            seq = torch.cat([seq, next_tok[:, None]], dim=1)
            done |= next_tok == TOKEN_TO_ID[EOS]
            if done.all():
                break
        return seq[:, 1:].tolist()

    @torch.no_grad()
    def beam_decode(
        self,
        images: torch.Tensor,
        image_mask: torch.Tensor,
        beam_size: int = 5,
        max_len: int | None = None,
        length_penalty: float = 0.6,
    ) -> list[list[int]]:
        """Beam search, one image at a time. Keeps the `beam_size` best
        partial sequences instead of committing to the argmax at every step
        -- greedy decoding can't recover from one early mistake, which is
        why its errors pile up on long expressions. Finished hypotheses are
        ranked by log-probability / ((5 + length) / 6) ** length_penalty
        (GNMT), so shorter outputs aren't favoured just for being short.
        Returns ids ending in <eos>, like greedy_decode."""
        max_len = min(max_len or self.max_len, self.max_len)
        memory, memory_pad = self.encode(images, image_mask)
        bos, eos = TOKEN_TO_ID[BOS], TOKEN_TO_ID[EOS]
        banned = [TOKEN_TO_ID[PAD], bos, TOKEN_TO_ID["<unk>"]]
        results = []
        for b in range(images.shape[0]):
            beams: list[tuple[list[int], float]] = [([bos], 0.0)]
            finished: list[tuple[list[int], float]] = []
            for _ in range(max_len - 1):
                seqs = torch.tensor([s for s, _ in beams], dtype=torch.long, device=images.device)
                n = len(beams)
                logits = self._decode_step(seqs, memory[b : b + 1].expand(n, -1, -1), memory_pad[b : b + 1].expand(n, -1))[:, -1]
                logits[:, banned] = float("-inf")
                logp = torch.log_softmax(logits.float(), dim=-1).cpu()
                scores = torch.tensor([sc for _, sc in beams])[:, None] + logp
                vocab = scores.shape[1]
                top = scores.flatten().topk(min(2 * beam_size, scores.numel()))
                new_beams = []
                for score, flat in zip(top.values.tolist(), top.indices.tolist()):
                    origin, tok = divmod(flat, vocab)
                    seq = beams[origin][0] + [tok]
                    (finished if tok == eos else new_beams).append((seq, score))
                    if len(new_beams) == beam_size:
                        break
                beams = new_beams
                if len(finished) >= beam_size or not beams:
                    break
            pool = finished or [(s + [eos], sc) for s, sc in beams]
            best = max(pool, key=lambda f: f[1] / (((5 + len(f[0]) - 1) / 6) ** length_penalty))
            results.append(best[0][1:])
        return results

    @torch.no_grad()
    def cross_attention(self, images: torch.Tensor, image_mask: torch.Tensor, token_ids: list[int]) -> torch.Tensor:
        """Where the decoder looked while emitting each token of one image's
        output: (T, H', W') cross-attention over the encoder grid, averaged
        over heads and layers, for the T = len(token_ids) tokens. Query t is
        fed <bos> + token_ids[:t] -- exactly the state in which greedy
        decoding produced token_ids[t]. Needs eval mode (no dropout)."""
        memory, memory_pad = self.encode(images[:1], image_mask[:1])
        h, w = self.trunk_grid(images.shape[-2:])
        tgt = torch.tensor([[TOKEN_TO_ID[BOS], *token_ids[:-1]]], dtype=torch.long, device=images.device)

        captured: list[torch.Tensor] = []
        originals = []
        for layer in self.decoder.layers:
            mha = layer.multihead_attn
            originals.append(mha.forward)

            def forward_with_weights(*args, _orig=mha.forward, **kwargs):
                kwargs["need_weights"] = True
                kwargs["average_attn_weights"] = True
                out, weights = _orig(*args, **kwargs)
                captured.append(weights)
                return out, weights

            mha.forward = forward_with_weights
        try:
            self._decode_step(tgt, memory, memory_pad)
        finally:
            for layer, original in zip(self.decoder.layers, originals):
                layer.multihead_attn.forward = original
        attn = torch.stack(captured).mean(0)[0]  # (T, H'*W')
        return attn.reshape(len(token_ids), h, w)

    def trunk_grid(self, image_hw: torch.Size | tuple[int, int]) -> tuple[int, int]:
        """Encoder grid size for an input of (H, W) pixels."""
        return image_hw[0] // TRUNK_STRIDE, image_hw[1] // TRUNK_STRIDE


def load_classifier_trunk(classifier_run_dir: Path) -> nn.Sequential:
    """The trained classifier's conv trunk minus its global pool. Raises if
    the checkpoint is missing -- no random-init fallback, by design."""
    checkpoint = classifier_run_dir / "model.pt"
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"No classifier checkpoint at {checkpoint}. The im2latex encoder must be warm-started "
            "from the trained symbol classifier; train it first (src.training.train_classifier)."
        )
    with open(classifier_run_dir / "class_mapping.json") as f:
        num_classes = len(json.load(f)["class_names"])
    classifier = SymbolClassifier(num_classes=num_classes)
    classifier.load_state_dict(torch.load(checkpoint, map_location="cpu"))
    trunk = classifier.features[:-1]
    if isinstance(trunk[-1], nn.AdaptiveAvgPool2d):  # defensive: never hand the decoder a 1x1 grid
        raise RuntimeError("trunk still ends in a global pool")
    return trunk


def build_from_classifier(classifier_run_dir: Path, **model_kwargs) -> Im2LatexModel:
    return Im2LatexModel(load_classifier_trunk(classifier_run_dir), **model_kwargs)
