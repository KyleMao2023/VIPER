"""Unit and end-to-end tests for the VIPER Playground package and CLIs."""

import json
from pathlib import Path
import subprocess
import sys

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np
from PIL import Image
import pytest
import torch
from torch import nn
from transformers import ViTConfig, ViTForImageClassification, ViTModel

from viper_playground import (
    FEATURE_INTERFACES,
    BaselineInverseNet,
    CompositeInversionLoss,
    ImageFolderDataset,
    InverseViT,
    ReconstructionMetrics,
    SaraDecoder,
    SyntheticPrimitivesDataset,
    count_parameters,
    create_inverter,
    extract_vit_tokens,
    generate_synthetic_image,
    load_inverter_checkpoint,
    summarize_metrics,
    to_unit_interval,
)


def _tiny_config() -> ViTConfig:
    return ViTConfig(
        image_size=224,
        patch_size=16,
        num_channels=3,
        hidden_size=192,
        num_hidden_layers=2,
        num_attention_heads=3,
        intermediate_size=384,
        num_labels=4,
    )


@pytest.mark.parametrize("kind,cls", [
    ("viper", InverseViT),
    ("self_attention", InverseViT),
    ("sara", SaraDecoder),
    ("sara_decoder", SaraDecoder),
    ("upconv", BaselineInverseNet),
    ("mlp_cnn", BaselineInverseNet),
])
@pytest.mark.parametrize("num_tokens", [197, 196])
def test_inverter_forward_shapes_and_param_counts(kind, cls, num_tokens):
    cfg = _tiny_config()
    model = create_inverter(cfg, kind=kind, layers=2, heads=3)
    assert isinstance(model, cls)
    assert count_parameters(model) > 0
    assert count_parameters(model, trainable_only=True) == count_parameters(model)

    tokens = torch.randn(2, num_tokens, cfg.hidden_size)
    out = model(tokens)
    assert out.shape == (2, 3, 224, 224)
    assert torch.isfinite(out).all()


def test_state_dict_compatibility_keys():
    cfg = _tiny_config()
    viper = create_inverter(cfg, kind="viper", layers=2, heads=3)
    viper_keys = set(viper.state_dict().keys())
    for expected in (
        "norm_start.weight",
        "norm_start.bias",
        "blocks.0.norm1.weight",
        "blocks.0.attn.q.weight",
        "blocks.0.attn.k.weight",
        "blocks.0.attn.v.weight",
        "blocks.0.attn.proj.weight",
        "blocks.0.mlp.fc1.weight",
        "blocks.0.mlp.fc2.weight",
        "norm_end.weight",
        "decoder.proj.weight",
    ):
        assert expected in viper_keys

    sara = create_inverter(cfg, kind="sara")
    sara_keys = set(sara.state_dict().keys())
    assert "proj.weight" in sara_keys
    assert "decoder.0.weight" in sara_keys
    assert "decoder.12.weight" in sara_keys

    upconv = create_inverter(cfg, kind="upconv")
    upconv_keys = set(upconv.state_dict().keys())
    assert "mlp.0.weight" in upconv_keys
    assert "decoder.4.weight" in upconv_keys


def test_feature_interfaces_pre_and_post_layernorm():
    cfg = _tiny_config()
    cls_model = ViTForImageClassification(cfg).eval()
    # Perturb final layernorm so pre-LN and post-LN outputs differ noticeably
    with torch.no_grad():
        cls_model.vit.layernorm.weight.fill_(2.5)
        cls_model.vit.layernorm.bias.fill_(0.25)

    x = torch.randn(2, 3, 224, 224)
    with torch.inference_mode():
        pre_ln = extract_vit_tokens(cls_model, x, interface="encoder_pre_final_ln")
        post_ln, logits = extract_vit_tokens(
            cls_model, x, interface="last_hidden_state_post_final_ln", return_logits=True
        )
        raw_vit = ViTModel(cfg).eval()
        raw_pre = extract_vit_tokens(raw_vit, x, interface="encoder_pre_final_ln")
        raw_post = extract_vit_tokens(raw_vit, x, interface="last_hidden_state_post_final_ln")

    assert FEATURE_INTERFACES == ("encoder_pre_final_ln", "last_hidden_state_post_final_ln")
    assert pre_ln.shape == (2, 197, cfg.hidden_size)
    assert post_ln.shape == (2, 197, cfg.hidden_size)
    assert logits.shape == (2, cfg.num_labels)
    assert not torch.allclose(pre_ln, post_ln)
    assert raw_pre.shape == raw_post.shape == (2, 197, cfg.hidden_size)

    with pytest.raises(ValueError):
        extract_vit_tokens(cls_model, x, interface="invalid_interface")


def test_synthetic_data_and_image_folder(tmp_path):
    img1 = generate_synthetic_image(image_size=224, seed=123)
    img2 = generate_synthetic_image(image_size=224, seed=123)
    assert img1.size == (224, 224)
    assert np.array_equal(np.asarray(img1), np.asarray(img2))

    ds = SyntheticPrimitivesDataset(num_samples=6, image_size=224, seed=7)
    t0, label0 = ds[0]
    assert t0.shape == (3, 224, 224)
    assert float(t0.min()) >= -1.0001 and float(t0.max()) <= 1.0001
    assert isinstance(label0, int)

    # Save images to folder and load via ImageFolderDataset
    for idx in range(3):
        generate_synthetic_image(image_size=128, seed=idx).save(tmp_path / f"sample_{idx}.png")
    folder_ds = ImageFolderDataset(tmp_path, image_size=224)
    assert len(folder_ds) == 3
    ft, fl = folder_ds[0]
    assert ft.shape == (3, 224, 224)
    assert fl == 0


def test_composite_loss_and_metrics():
    class DummyPerceptual(nn.Module):
        def forward(self, a, b):
            return (a - b).abs().mean(dim=(1, 2, 3))

    pred = torch.full((2, 3, 32, 32), 0.5, requires_grad=True)
    target = torch.zeros((2, 3, 32, 32))

    loss_fn = CompositeInversionLoss(
        l1_weight=1.0,
        mse_weight=1.0,
        lpips_weight=0.15,
        use_lpips=True,
        perceptual_model=DummyPerceptual(),
    )
    loss, terms = loss_fn(pred, target)
    expected = 0.5 + 0.25 + 0.15 * 0.5
    assert loss_fn.lpips_active
    assert abs(float(loss.item()) - expected) < 1e-6
    assert abs(terms["l1"] - 0.5) < 1e-6
    assert abs(terms["mse"] - 0.25) < 1e-6
    assert abs(terms["lpips"] - 0.5) < 1e-6
    loss.backward()
    assert pred.grad is not None

    # No-LPIPS fallback mode
    loss_no_lpips = CompositeInversionLoss(use_lpips=False)
    assert not loss_no_lpips.lpips_active
    l_val, t_val = loss_no_lpips(pred.detach(), target)
    assert abs(float(l_val.item()) - 0.75) < 1e-6
    assert t_val["lpips"] is None

    # Metrics on [0, 1] tensors
    orig_01 = to_unit_interval(target)
    evaluator = ReconstructionMetrics(perceptual=DummyPerceptual())
    exact_rows = evaluator.compute(orig_01, orig_01)
    assert exact_rows[0]["mse"] == 0.0
    assert exact_rows[0]["psnr"] == float("inf")
    assert abs(exact_rows[0]["ssim"] - 1.0) < 1e-6
    exact_summary = summarize_metrics(exact_rows)
    assert exact_summary["psnr"]["mean"] == "Infinity"

    noisy_01 = (orig_01 + 0.1).clamp(0.0, 1.0)
    noisy_rows = evaluator.compute(orig_01, noisy_01)
    noisy_summary = summarize_metrics(noisy_rows)
    assert noisy_summary["mse"]["mean"] > 0.0
    assert noisy_summary["psnr"]["mean"] > 0.0
    assert noisy_summary["lpips"]["mean"] > 0.0


def test_checkpoint_roundtrip(tmp_path):
    cfg = _tiny_config()
    model = create_inverter(cfg, kind="viper", layers=2, heads=3)
    plain_path = tmp_path / "plain.pth"
    torch.save(model.state_dict(), plain_path)
    loaded_plain, _ = load_inverter_checkpoint(plain_path, config=cfg, kind="viper", layers=2, heads=3)
    x = torch.randn(1, 197, cfg.hidden_size)
    with torch.inference_mode():
        assert torch.allclose(model(x), loaded_plain(x))


def test_end_to_end_playground_and_infer_cli(tmp_path):
    demo_out = tmp_path / "demo_run"
    cmd_demo = [
        sys.executable,
        str(REPO_ROOT / "playground_demo.py"),
        "--offline-tiny-vit",
        "--inverter",
        "viper",
        "--inverter-layers",
        "2",
        "--train-samples",
        "12",
        "--eval-samples",
        "4",
        "--epochs",
        "2",
        "--batch-size",
        "4",
        "--finetune-steps",
        "2",
        "--no-lpips",
        "--device",
        "cpu",
        "--output-dir",
        str(demo_out),
    ]
    proc = subprocess.run(cmd_demo, capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"playground_demo.py failed:\n{proc.stdout}\n{proc.stderr}"

    summary_path = demo_out / "summary.json"
    ckpt_path = demo_out / "inverter.pt"
    grid_path = demo_out / "comparison_grid.png"
    assert summary_path.is_file()
    assert ckpt_path.is_file()
    assert grid_path.is_file()

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["public_inversion_metrics"]["n"] == 4
    assert summary["private_transfer_metrics"]["n"] == 4
    assert "mean_relative_l2_drift" in summary["representation_drift"]

    with Image.open(grid_path) as grid_img:
        assert grid_img.size[0] > 100 and grid_img.size[1] > 100

    # Prepare a tiny image folder and run infer.py using the saved checkpoint
    img_dir = tmp_path / "custom_imgs"
    img_dir.mkdir()
    for i in range(3):
        generate_synthetic_image(image_size=224, seed=500 + i).save(img_dir / f"img_{i}.png")

    infer_out = tmp_path / "infer_run"
    cmd_infer = [
        sys.executable,
        str(REPO_ROOT / "infer.py"),
        "--offline-tiny-vit",
        "--checkpoint",
        str(ckpt_path),
        "--image-dir",
        str(img_dir),
        "--no-lpips",
        "--save-individual",
        "--device",
        "cpu",
        "--output-dir",
        str(infer_out),
    ]
    proc_infer = subprocess.run(cmd_infer, capture_output=True, text=True, check=False)
    assert proc_infer.returncode == 0, f"infer.py failed:\n{proc_infer.stdout}\n{proc_infer.stderr}"
    assert (infer_out / "metrics.json").is_file()
    assert (infer_out / "reconstructions_grid.png").is_file()
    assert len(list((infer_out / "reconstructions").glob("*.png"))) == 3
