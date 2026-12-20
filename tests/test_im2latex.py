from pathlib import Path

import pytest
import torch
from torch import nn

from src.data.latex_tokenizer import VOCAB
from src.models.classifier import SymbolClassifier
from src.models.im2latex import Im2LatexModel, PositionalEncoding2D, load_classifier_trunk


def _untrained_trunk() -> nn.Sequential:
    # Test-only: shape/behavior checks don't need trained weights. The
    # production builder (load_classifier_trunk) refuses to run without them.
    return SymbolClassifier(num_classes=25).features[:-1]


def _small_model() -> Im2LatexModel:
    return Im2LatexModel(_untrained_trunk(), d_model=64, num_layers=1, nhead=4, dim_feedforward=128)


def test_2d_positional_encoding_separates_rows_and_columns():
    d = 64
    pe = PositionalEncoding2D(d)(torch.zeros(1, d, 5, 7))[0]  # (d, H, W)
    row_half, col_half = pe[: d // 2], pe[d // 2 :]
    # Row half depends only on the row; column half only on the column --
    # that independence is the point of 2D (vs flattened 1D) encoding.
    assert torch.allclose(row_half[:, :, 0:1].expand_as(row_half), row_half)
    assert torch.allclose(col_half[:, 0:1, :].expand_as(col_half), col_half)
    assert not torch.allclose(row_half[:, 0], row_half[:, 1])


def test_2d_positional_encoding_requires_d_model_divisible_by_4():
    with pytest.raises(ValueError):
        PositionalEncoding2D(250)


def test_warm_start_refuses_missing_checkpoint(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_classifier_trunk(tmp_path)


def test_trunk_keeps_a_spatial_grid():
    # SymbolClassifier's global pool lives in `features`; dropping only the
    # head would collapse the grid to 1x1.
    out = _untrained_trunk()(torch.zeros(1, 1, 64, 256))
    assert out.shape == (1, 128, 16, 64)


def test_forward_shapes_and_padding_mask():
    model = _small_model()
    images = torch.zeros(2, 1, 32, 64)
    mask = torch.ones(2, 32, 64, dtype=torch.bool)
    mask[1, :, 32:] = False  # second image is only half as wide
    memory, memory_pad = model.encode(images, mask)
    assert memory.shape == (2, 8 * 16, 64)
    assert not memory_pad[0].any()
    assert memory_pad[1].reshape(8, 16)[:, 8:].all() and not memory_pad[1].reshape(8, 16)[:, :8].any()
    logits = model(images, mask, torch.zeros(2, 5, dtype=torch.long))
    assert logits.shape == (2, 5, len(VOCAB))


def test_trunk_batchnorm_stays_frozen_in_train_mode():
    model = _small_model().train()
    bns = [m for m in model.trunk.modules() if isinstance(m, nn.BatchNorm2d)]
    assert bns and all(not bn.training for bn in bns)
    assert model.decoder.training


def test_greedy_decode_returns_one_sequence_per_image():
    model = _small_model().eval()
    out = model.greedy_decode(torch.zeros(3, 1, 32, 64), torch.ones(3, 32, 64, dtype=torch.bool), max_len=6)
    assert len(out) == 3 and all(len(s) <= 5 for s in out)


def test_history_from_log_rebuilds_epochs_for_legacy_resume(tmp_path):
    from src.training.train_im2latex import history_from_log

    log = tmp_path / "train.log"
    log.write_text(
        "2026-09-27 22:44:20,564 INFO epoch 1  train_loss=2.2962  val_loss=1.6447  val_exact=0.0510  (1300s)\n"
        "2026-09-27 22:45:00,000 INFO   step 200/2599  loss=0.8737  (54s)\n"
        "2026-09-27 22:56:52,628 INFO epoch 2  train_loss=1.7119  val_loss=1.0570  val_exact=0.1473  (752s)\n"
    )
    history = history_from_log(log)
    assert [r["epoch"] for r in history] == [1, 2]
    assert history[1]["val_exact_match"] == 0.1473 and history[0]["epoch_seconds"] == 1300
    assert history_from_log(tmp_path / "missing.log") == []


def test_cross_attention_gives_one_distribution_per_token_and_restores_the_decoder():
    model = _small_model().eval()
    images, mask = torch.randn(1, 1, 32, 96), torch.ones(1, 32, 96, dtype=torch.bool)
    before = model.greedy_decode(images, mask, max_len=6)
    token_ids = [VOCAB.index("x"), VOCAB.index("^"), VOCAB.index("{")]
    attn = model.cross_attention(images, mask, token_ids)
    assert attn.shape == (3, 8, 24)  # (tokens, H/4, W/4)
    assert torch.allclose(attn.sum(dim=(1, 2)), torch.ones(3), atol=1e-5)
    # The temporary need_weights patch must not leak into normal decoding.
    assert all("forward_with_weights" not in repr(layer.multihead_attn.forward) for layer in model.decoder.layers)
    assert model.greedy_decode(images, mask, max_len=6) == before


_RUN_DIR = Path(__file__).resolve().parent.parent / "models/im2latex_v1"
_MANIFEST = Path(__file__).resolve().parent.parent / "data/processed/expressions/manifest.jsonl"


@pytest.mark.skipif(
    not ((_RUN_DIR / "model.pt").exists() and _MANIFEST.exists()),
    reason="needs the trained checkpoint (models/im2latex_v1) and the built expression dataset",
)
def test_trained_checkpoint_accuracy_floor_on_human_test_set():
    # Regression guard for the shipped model: exact match on the 165 held-out
    # human-written test expressions was 50.9% at release. Greedy decoding on
    # CPU is deterministic, so a drop below the floor means preprocessing,
    # tokenization or the checkpoint changed -- not noise.
    from PIL import Image

    from src.data.expression_dataset import load_manifest
    from src.data.latex_tokenizer import canonicalize
    from src.recognition.transformer_engine import TransformerRecognizer

    recognizer = TransformerRecognizer.load(_RUN_DIR, device=torch.device("cpu"))
    records = [r for r in load_manifest(_MANIFEST, ["test"]) if r["source"] != "hasy_synth"]
    assert len(records) == 165
    correct = 0
    for rec in records:
        result = recognizer.recognize(Image.open(_MANIFEST.parent / rec["image"]).convert("L"))
        correct += result is not None and canonicalize(result.tokens) == rec["tokens"]
    assert correct / len(records) >= 0.45


def test_context_encoder_keeps_the_decoder_memory_grid():
    images, mask = torch.randn(2, 1, 52, 100), torch.ones(2, 52, 100, dtype=torch.bool)
    for stride in (4, 8):
        model = Im2LatexModel(
            _untrained_trunk(),
            d_model=64,
            num_layers=1,
            nhead=4,
            dim_feedforward=128,
            num_encoder_layers=2,
            encoder_stride=stride,
        ).eval()
        memory, pad = model.encode(images, mask)
        assert memory.shape == (2, (52 // 4) * (100 // 4), 64) and pad.shape == memory.shape[:2]
    # num_encoder_layers=0 is exactly v1: same parameters, so v1 checkpoints load.
    assert set(_small_model().state_dict()) == set(
        Im2LatexModel(
            _untrained_trunk(), d_model=64, num_layers=1, nhead=4, dim_feedforward=128, num_encoder_layers=0
        ).state_dict()
    )


def test_beam_search_of_width_one_is_greedy_and_ends_in_eos():
    from src.data.latex_tokenizer import LEGACY, TOKEN_TO_ID

    torch.manual_seed(0)
    model = _small_model().eval()
    images, mask = torch.randn(3, 1, 32, 96), torch.ones(3, 32, 96, dtype=torch.bool)
    greedy = model.greedy_decode(images, mask, max_len=10)
    beam1 = model.beam_decode(images, mask, beam_size=1, max_len=10)
    assert [LEGACY.decode(g) for g in greedy] == [LEGACY.decode(b) for b in beam1]
    for seq in model.beam_decode(images, mask, beam_size=4, max_len=10):
        assert seq[-1] == TOKEN_TO_ID["<eos>"] and len(seq) <= 10
        assert TOKEN_TO_ID["<pad>"] not in seq and TOKEN_TO_ID["<bos>"] not in seq


def test_residual_trunk_blocks_start_as_identity_and_keep_the_grid():
    from src.models.im2latex import ResidualConvBlock

    block = ResidualConvBlock(128)
    x = torch.randn(2, 128, 8, 16)
    assert torch.equal(block(x), x)  # zero-init second conv: warm-started features pass through unchanged
    torch.manual_seed(0)
    base = Im2LatexModel(_untrained_trunk(), d_model=64, num_layers=1, nhead=4, dim_feedforward=128).eval()
    torch.manual_seed(0)
    deep = Im2LatexModel(
        _untrained_trunk(), d_model=64, num_layers=1, nhead=4, dim_feedforward=128, trunk_res_blocks=2
    ).eval()
    deep.load_state_dict({**deep.state_dict(), **base.state_dict()})
    images, mask = torch.rand(2, 1, 32, 64), torch.ones(2, 32, 64, dtype=torch.bool)
    (m0, p0), (m1, p1) = base.encode(images, mask), deep.encode(images, mask)
    assert torch.allclose(m0, m1) and torch.equal(p0, p1)
    assert not any(isinstance(m, nn.BatchNorm2d) for m in deep.trunk_extra.modules())


def test_cosine_schedule_is_unchanged():
    import math

    from src.training.train_im2latex import lr_multiplier

    warm, total = 100, 1000
    assert lr_multiplier(0, "cosine", warm, total) == pytest.approx(1 / warm)
    assert lr_multiplier(warm, "cosine", warm, total) == pytest.approx(1.0)
    mid = warm + (total - warm) // 2
    assert lr_multiplier(mid, "cosine", warm, total) == pytest.approx(0.5 * (1 + math.cos(math.pi * 0.5)))
    assert lr_multiplier(total + 50, "cosine", warm, total) == pytest.approx(0.0)


def test_wsd_schedule_is_flat_until_a_branch_decays_it_to_zero():
    import math

    from src.training.train_im2latex import lr_multiplier

    warm = 100
    assert lr_multiplier(49, "wsd", warm) == pytest.approx(0.5)
    # Trunk: constant forever, independent of total_steps (so the trunk can be extended safely).
    assert all(lr_multiplier(s, "wsd", warm, total_steps=t) == 1.0 for s in (100, 5_000, 10**6) for t in (0, 10))
    start, steps = 5_000, 1_000
    f = lambda s: lr_multiplier(s, "wsd", warm, 0, start, steps)
    assert f(start - 1) == 1.0 and f(start) == 1.0
    assert f(start + steps // 4) == pytest.approx(0.5)  # 1 - sqrt(1/4)
    assert f(start + steps // 2) == pytest.approx(1 - math.sqrt(0.5))
    assert f(start + steps) == 0.0 and f(start + 3 * steps) == 0.0
    assert all(f(a) >= f(b) for a, b in zip(range(start, start + steps), range(start + 1, start + steps + 1)))
    with pytest.raises(ValueError):
        lr_multiplier(500, "linear", warm)


def test_densenet_encoder_matches_the_comer_standard_and_its_grid():
    from src.models.im2latex import DenseNetEncoder

    enc = DenseNetEncoder()  # k=24, 3 x 16 bottlenecks, compression 0.5
    assert enc.out_channels == 684 and enc.stride == 16  # 48 -> 432 -> 216 -> 600 -> 300 -> 684
    assert DenseNetEncoder(growth_rate=32).out_channels == 912
    for stride in (8, 16):
        e = DenseNetEncoder(growth_rate=4, num_layers=2, stride=stride).eval()
        for h, w in [(64, 256), (67, 301), (17, 33)]:
            assert tuple(e(torch.zeros(1, 1, h, w)).shape[-2:]) == e.grid(h, w)


def test_build_model_densenet_masks_padding_and_reloads(tmp_path):
    import json

    from src.models.im2latex import build_model
    from src.recognition.transformer_engine import TransformerRecognizer

    cfg = dict(
        d_model=64,
        num_layers=1,
        nhead=4,
        dim_feedforward=128,
        max_len=32,
        num_encoder_layers=1,
        encoder_type="densenet",
        densenet_growth_rate=4,
        densenet_layers=2,
        vocab_size=len(VOCAB),
        freeze_trunk_batchnorm=False,
    )
    model = build_model(cfg).eval()
    images, mask = torch.rand(2, 1, 64, 128), torch.ones(2, 64, 128, dtype=torch.bool)
    mask[1, :, 64:] = False
    memory, pad = model.encode(images, mask)
    assert memory.shape == (2, 4 * 8, 64)
    assert pad[1].reshape(4, 8)[:, 4:].all() and not pad[1].reshape(4, 8)[:, :4].any() and not pad[0].any()
    (tmp_path / "model_config.json").write_text(json.dumps(cfg))
    torch.save(model.state_dict(), tmp_path / "model.pt")
    loaded = TransformerRecognizer.load(tmp_path).model
    assert loaded.trunk_stride == 16
    assert torch.allclose(loaded.encode(images, mask)[0], memory)
    with pytest.raises(ValueError):
        build_model({**cfg, "freeze_trunk_batchnorm": True})
    with pytest.raises(ValueError):
        build_model({"densenet_growth_rate": 24})  # densenet keys on the classifier encoder
