import argparse
import tempfile
from pathlib import Path

import onnx
import torch
from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
from transformers import Wav2Vec2ForCTC


MODEL_ID = "ctl/wav2vec2-large-xlsr-cantonese"


class LogitOutput(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, audio):
        return self.model(audio).logits


def clear_export_metadata(model):
    objects = [model, model.graph, *model.graph.node, *model.graph.initializer]
    objects.extend((*model.graph.input, *model.graph.output))
    for item in objects:
        item.doc_string = ""
        if hasattr(item, "metadata_props"):
            del item.metadata_props[:]


def export_model(output_path, model_id):
    model = Wav2Vec2ForCTC.from_pretrained(
        model_id,
        attn_implementation="eager",
    ).eval()
    dynamic_length = torch.export.Dim(
        "audio_samples",
        min=6_400,
        max=480_000,
    )
    wrapper = LogitOutput(model)

    with tempfile.TemporaryDirectory(dir=output_path.parent) as temporary_dir:
        full_precision_path = Path(temporary_dir) / "full_precision.onnx"
        torch.onnx.export(
            wrapper,
            (torch.randn(1, 48_000),),
            str(full_precision_path),
            input_names=["audio"],
            output_names=["logits"],
            dynamic_shapes={"audio": {1: dynamic_length}},
            opset_version=18,
            dynamo=True,
            external_data=True,
        )

        full_precision_model = onnx.load(
            full_precision_path,
            load_external_data=True,
        )
        quantizer = MatMulNBitsQuantizer(
            full_precision_model,
            bits=4,
            block_size=32,
            is_symmetric=True,
            accuracy_level=4,
        )
        quantizer.process()
        browser_model = quantizer.model.model
        clear_export_metadata(browser_model)
        onnx.checker.check_model(browser_model)
        onnx.save(browser_model, output_path)


def main():
    parser = argparse.ArgumentParser(
        description="Export a browser-sized 4-bit Cantonese CTC model."
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="A local Hugging Face model directory or model ID.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(".browser-model/cantonese-ctc-int4.onnx"),
    )
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    export_model(args.output, args.model_id)
    print(
        f"Created {args.output} "
        f"({args.output.stat().st_size / 1_000_000:.1f} MB)."
    )


if __name__ == "__main__":
    main()
