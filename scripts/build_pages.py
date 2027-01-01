import argparse
import hashlib
import json
import re
import shutil
from pathlib import Path

from transformers import Wav2Vec2Processor


ROOT = Path(__file__).resolve().parent.parent
MODEL_ID = "ctl/wav2vec2-large-xlsr-cantonese"
RUNTIME_ASSETS = (
    "ort.webgpu.min.mjs",
    "ort.wasm.min.mjs",
    "ort-wasm-simd-threaded.asyncify.mjs",
    "ort-wasm-simd-threaded.asyncify.wasm",
    "ort-wasm-simd-threaded.mjs",
    "ort-wasm-simd-threaded.wasm",
)


def write_tokenizer_metadata(output_path: Path, model_id: str) -> None:
    processor = Wav2Vec2Processor.from_pretrained(model_id)
    tokenizer = processor.tokenizer
    vocabulary = {
        token: token_id
        for token, token_id in tokenizer.get_vocab().items()
        if token_id < tokenizer.vocab_size
    }
    ids = sorted(vocabulary.values())
    if ids != list(range(tokenizer.vocab_size)):
        raise ValueError("The model tokenizer vocabulary IDs must be contiguous.")
    if tokenizer.pad_token_id is None:
        raise ValueError("The model tokenizer does not define a CTC blank token.")

    metadata = {
        "vocabulary": vocabulary,
        "vocabularySize": tokenizer.vocab_size,
        "blankTokenId": tokenizer.pad_token_id,
        "wordDelimiterToken": tokenizer.word_delimiter_token,
        "specialTokens": tokenizer.all_special_tokens,
    }
    output_path.write_text(
        json.dumps(metadata, ensure_ascii=False, separators=(",", ":")),
        encoding="utf-8",
    )


def split_model(
    model_path: Path,
    output_dir: Path,
    chunk_size: int,
    model_id: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    previous_manifest = output_dir / "manifest.json"
    if previous_manifest.is_file():
        try:
            previous_parts = json.loads(
                previous_manifest.read_text(encoding="utf-8")
            ).get("parts", [])
        except (json.JSONDecodeError, OSError):
            previous_parts = []
        for part in previous_parts:
            name = part.get("file") if isinstance(part, dict) else None
            if isinstance(name, str) and re.fullmatch(r"part-\d{3}\.bin", name):
                (output_dir / name).unlink(missing_ok=True)

    parts = []
    offset = 0
    with model_path.open("rb") as model_file:
        index = 0
        while data := model_file.read(chunk_size):
            name = f"part-{index:03}.bin"
            (output_dir / name).write_bytes(data)
            parts.append({
                "file": name,
                "offset": offset,
                "sizeBytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            })
            offset += len(data)
            index += 1

    if offset != model_path.stat().st_size:
        raise OSError("The static model parts do not match the source model size.")
    manifest = {
        "modelId": model_id,
        "license": "Apache-2.0",
        "sizeBytes": offset,
        "parts": parts,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def prepare_page(source: Path, destination: Path) -> None:
    html = source.read_text(encoding="utf-8")
    html = html.replace('href="/style.css"', 'href="./style.css"')
    old_scripts = (
        '    <script src="./node_modules/to-jyutping/dist/index.js" defer></script>\n'
        '    <script src="./app.js" defer></script>'
    )
    if old_scripts not in html:
        raise ValueError("The expected application script tags were not found in index.html.")
    html = html.replace(
        old_scripts,
        '    <script type="module" src="./browser-entry.mjs"></script>',
    )
    html = html.replace(
        "首次使用時會從 Hugging Face 下載公開模型。",
        "首次使用時會下載約 243 MB 公開模型。",
    )
    destination.write_text(html, encoding="utf-8")


def build(output_dir: Path, model_path: Path, model_id: str, chunk_size: int) -> None:
    if not model_path.is_file():
        raise FileNotFoundError(
            f"Browser model not found at {model_path}; export it first."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    for filename in (
        "app.js",
        "browser-client.mjs",
        "browser-entry.mjs",
        "browser_scoring.mjs",
        "browser-worker.mjs",
        "style.css",
    ):
        shutil.copy2(ROOT / filename, output_dir / filename)

    prepare_page(ROOT / "index.html", output_dir / "index.html")

    runtime_source = ROOT / "node_modules/onnxruntime-web/dist"
    runtime_destination = output_dir / "node_modules/onnxruntime-web/dist"
    runtime_destination.mkdir(parents=True, exist_ok=True)
    for filename in RUNTIME_ASSETS:
        source = runtime_source / filename
        if not source.is_file():
            raise FileNotFoundError(f"ONNX Runtime browser asset is missing: {source}")
        shutil.copy2(source, runtime_destination / filename)

    jyutping_source = ROOT / "node_modules/to-jyutping/dist/index.mjs"
    jyutping_destination = output_dir / "node_modules/to-jyutping/dist"
    jyutping_destination.mkdir(parents=True, exist_ok=True)
    shutil.copy2(jyutping_source, jyutping_destination / "index.mjs")

    model_output = output_dir / "model"
    model_output.mkdir(parents=True, exist_ok=True)
    write_tokenizer_metadata(model_output / "tokenizer.json", model_id)
    split_model(model_path, model_output, chunk_size, model_id)
    print(
        f"Built static site in {output_dir} "
        f"({model_path.stat().st_size / 1_000_000:.1f} MB model, "
        f"{len(RUNTIME_ASSETS)} ONNX Runtime assets)."
    )


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build a GitHub Pages site with all speech analysis in the browser."
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / ".pages-build",
        help="Output directory for the static site.",
    )
    parser.add_argument(
        "--model",
        type=Path,
        default=ROOT / ".browser-model/cantonese-ctc-int4.onnx",
        help="Path to the exported 4-bit ONNX model.",
    )
    parser.add_argument(
        "--model-id",
        default=MODEL_ID,
        help="Local Hugging Face model directory or model ID for tokenizer metadata.",
    )
    parser.add_argument(
        "--chunk-size-mb",
        type=int,
        default=20,
        help="Maximum size of each static model file.",
    )
    args = parser.parse_args()
    if args.chunk_size_mb <= 0 or args.chunk_size_mb >= 100:
        parser.error("--chunk-size-mb must be between 1 and 99.")

    model_path = args.model if args.model.is_absolute() else ROOT / args.model
    output_dir = args.output if args.output.is_absolute() else ROOT / args.output
    build(
        output_dir.resolve(),
        model_path.resolve(),
        args.model_id,
        args.chunk_size_mb * 1_000_000,
    )


if __name__ == "__main__":
    main()
