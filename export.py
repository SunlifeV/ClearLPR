from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn.utils.fusion import fuse_conv_bn_eval

from models import CosineClassifier, build_model
from models.blocks import ConvNormAct
from tools import PlateVocab, load_checkpoint, load_config


def _fold_head_to_linear(head: nn.Module) -> nn.Linear:
    """Fold CosineClassifier or Linear head into a standard nn.Linear for export."""
    if isinstance(head, CosineClassifier):
        num_classes, in_dim = head.weight.shape
        linear = nn.Linear(in_dim, num_classes, bias=False)
        with torch.no_grad():
            w_norm = F.normalize(head.weight.detach(), p=2, dim=-1)
            linear.weight.copy_(head.scale.detach() * w_norm)
        return linear
    if isinstance(head, nn.Linear):
        return head
    raise TypeError(f"Unsupported head type for Linear folding: {type(head)}")


class NPUExportWrapper(nn.Module):
    """Fused inference wrapper omitting training-only AuxCTC (output: N, K, C)."""

    def __init__(self, model: nn.Module, apply_softmax: bool = False) -> None:
        super().__init__()
        self.model = model
        self.classifier = _fold_head_to_linear(model.spatial_head.classifier)
        self.apply_softmax = apply_softmax

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        feat_2d = self.model.forward_2d_features(images)
        slot_feats, _ = self.model.spatial_head.extract_slot_features(feat_2d)
        logits = self.classifier(slot_feats)  # (N, K, C)
        if self.apply_softmax:
            return F.softmax(logits, dim=-1)
        return logits


def fuse_model(model: nn.Module) -> nn.Module:
    """Fuse all Conv2d + BatchNorm2d pairs into Conv2d."""
    model.eval()
    for module in model.modules():
        if isinstance(module, ConvNormAct) and isinstance(module.norm, nn.BatchNorm2d):
            module.conv = fuse_conv_bn_eval(module.conv, module.norm)
            module.norm = nn.Identity()
    return model


def onnx_stats(path: Path) -> tuple[int, int, Counter[str]]:
    import onnx

    model = onnx.load(str(path))
    onnx.checker.check_model(model)
    operators = Counter(node.op_type for node in model.graph.node)
    return len(model.graph.node), path.stat().st_size, operators


def simplify_onnx(path: Path, input_shape: tuple[int, int, int, int]) -> None:
    import onnx
    from onnxsim import simplify

    model = onnx.load(str(path))
    simplified, check_ok = simplify(
        model, test_input_shapes={"images": list(input_shape)}
    )
    if not check_ok:
        raise RuntimeError("ONNX simplifier validation failed.")
    onnx.checker.check_model(simplified)
    onnx.save(simplified, str(path))


def _resolve_config_path(weights: Path, config_arg: Path | None) -> Path:
    if config_arg is not None:
        return config_arg
    run_cfg = (
        weights.parent.parent / "config.yaml"
        if weights.parent.name == "weights"
        else weights.parent / "config.yaml"
    )
    if run_cfg.exists():
        return run_cfg
    return Path("configs/ccpd_cblprd.yaml")


def main() -> None:
    parser = argparse.ArgumentParser(description="Export unified PlateRecognizer to ONNX")
    parser.add_argument(
        "--config",
        type=Path,
        default=None,
        help="Path to YAML config (default: auto-detect runs/<exp>/config.yaml)",
    )
    parser.add_argument("--weights", required=True, type=Path)
    parser.add_argument(
        "--output",
        type=Path,
        default=None,
        help="Output ONNX path (default: <weights>.onnx alongside weights)",
    )
    parser.add_argument("--opset", type=int, default=17)
    parser.add_argument("--dynamic", action="store_true")
    parser.add_argument("--probs", action="store_true", help="Append Softmax along class dim")
    parser.add_argument(
        "--simplify",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Simplify and validate the exported ONNX graph",
    )
    args = parser.parse_args()

    config_path = _resolve_config_path(args.weights, args.config)
    output_path = args.output if args.output is not None else args.weights.with_suffix(".onnx")
    config = load_config(config_path)
    ckpt = torch.load(args.weights, map_location="cpu", weights_only=False)
    vocab_chars = ckpt.get("vocab_chars") if isinstance(ckpt, dict) else None
    vocab = PlateVocab(chars=vocab_chars) if vocab_chars else PlateVocab(
        extra_chars=config.data.get("extra_chars", ()) or ()
    )

    img_h = int(config.data.img_h)
    img_w = int(config.data.img_w)
    model = build_model(config.model, vocab.size, img_h=img_h, img_w=img_w)
    load_checkpoint(args.weights, model, map_location="cpu")

    wrapper = NPUExportWrapper(
        fuse_model(model).requires_grad_(False),
        apply_softmax=args.probs,
    ).requires_grad_(False).eval()

    input_shape = (1, 3, img_h, img_w)
    output_name = "probs" if args.probs else "logits"
    dynamic_axes = {"images": {0: "batch"}, output_name: {0: "batch"}} if args.dynamic else None

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode():
        torch.onnx.export(
            wrapper,
            torch.zeros(input_shape),
            output_path,
            input_names=["images"],
            output_names=[output_name],
            dynamic_axes=dynamic_axes,
            opset_version=args.opset,
            do_constant_folding=True,
            dynamo=False,
        )

    try:
        nodes_before, size_before, _ = onnx_stats(output_path)
        if args.simplify:
            simplify_onnx(output_path, input_shape)
        nodes_after, size_after, ops_after = onnx_stats(output_path)
        print(
            f"Exported: {output_path.resolve()} (config={config_path}) | "
            f"nodes: {nodes_before} -> {nodes_after} | "
            f"size: {size_before / (1024 * 1024):.2f} -> {size_after / (1024 * 1024):.2f} MiB"
        )
        print(f"ONNX operators: {dict(ops_after)}")
    except ImportError as exc:
        print(f"Exported: {output_path.resolve()} (skipped ONNX check/simplify: {exc})")


if __name__ == "__main__":
    main()
