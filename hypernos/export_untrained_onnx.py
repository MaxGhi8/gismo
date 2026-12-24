"""Export a randomly initialized SPD Schur-operator model (timing studies only).

The exported graph is identical to export_onnx.py, so the C++ driver can load
it and the inference cost is representative of a trained model of the same
capacity. The predicted matrices are meaningless.
"""

from __future__ import annotations

import argparse

import onnx
import torch

from export_onnx import _CacheableExport, _CheckpointNormalizer
from model import GeometryConditionedLinearOperator, PatchInvariantGeometryNormalizer


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--n-dofs", type=int, required=True, help="S_max")
    parser.add_argument("--n-control-points", type=int, required=True, help="N_max")
    parser.add_argument("--hidden-dim", type=int, default=192)
    parser.add_argument("--n-heads", type=int, default=4)
    parser.add_argument("--n-layers", type=int, default=2)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    torch.manual_seed(0)
    model = GeometryConditionedLinearOperator(
        n_dofs=args.n_dofs,
        n_control_points=args.n_control_points,
        hidden_dim=args.hidden_dim,
        n_heads=args.n_heads,
        n_heads_A=1,
        n_layers_geo=args.n_layers,
        dropout_rate=0.0,
        activation_str="gelu",
        zero_mean=False,
        example_input_normalizer=PatchInvariantGeometryNormalizer(),
        example_output_normalizer=_CheckpointNormalizer((args.n_dofs,)),
        device="cpu",
    )
    export_model = _CacheableExport(model.eval()).eval()
    rhs = torch.randn(1, args.n_dofs)
    geometry = torch.randn(1, args.n_control_points, 4)
    geometry[..., 3] = 1.0
    torch.onnx.export(
        export_model, (rhs, geometry), args.output,
        input_names=["input", "obj.1"],
        output_names=["u", "Q", "K_scaled", "epsilon"],
        dynamic_axes={k: {0: "patch_batch"} for k in ("input", "obj.1", "u", "Q", "K_scaled")},
        opset_version=18, do_constant_folding=True, dynamo=False,
    )
    onnx.checker.check_model(onnx.load(args.output))
    print("exported", args.output)


if __name__ == "__main__":
    main()
