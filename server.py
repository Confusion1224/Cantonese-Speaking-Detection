import io
import json
import logging
import os
import subprocess
import threading
import unicodedata
from functools import partial
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import unquote, urlsplit

from scoring_core import (
    audio_clip_bounds,
    align_expected_to_recognized,
    ctc_forced_alignment_frames,
    extract_pitch_contours,
    jyutping_components,
    parse_jyutping_syllables,
    score_jyutping_components,
    target_han_characters,
)


ROOT = Path(__file__).resolve().parent
MODEL_ID = "ctl/wav2vec2-large-xlsr-cantonese"
MODEL_LICENSE = "Apache-2.0"
SAMPLE_RATE = 16_000
MAX_AUDIO_BYTES = 1_000_000
MAX_TEXT_BYTES = 20_000
HOST = "127.0.0.1"
PORT = int(os.environ.get("PORT", "8765"))
LOGGER = logging.getLogger("cantonese_pronunciation_lab")
MODEL_BUNDLE = None
MODEL_LOCK = threading.Lock()
INFERENCE_LOCK = threading.Lock()


class MissingDependenciesError(Exception):
    pass


class ModelLoadError(Exception):
    pass


class JyutpingSuggestionError(Exception):
    pass


class InvalidAudioError(ValueError):
    pass


def choose_device(torch):
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def load_character_pronunciations(vocabulary):
    characters = [
        token
        for token in vocabulary
        if len(token) == 1
        and "CJK" in unicodedata.name(token, "")
        and unicodedata.category(token).startswith("L")
    ]
    helper = ROOT / "jyutping_lexicon.js"
    try:
        result = subprocess.run(
            [os.environ.get("NODE_BINARY", "node"), str(helper)],
            input=json.dumps(characters, ensure_ascii=False),
            text=True,
            capture_output=True,
            check=True,
            timeout=120,
        )
    except FileNotFoundError as error:
        raise ModelLoadError(
            "Node.js is required to load the Jyutping character dictionary."
        ) from error
    except subprocess.CalledProcessError as error:
        LOGGER.error(
            "Could not load the Jyutping character dictionary: %s",
            error.stderr.strip(),
        )
        raise ModelLoadError(
            "The Jyutping character dictionary could not be loaded."
        ) from error
    except subprocess.TimeoutExpired as error:
        raise ModelLoadError(
            "Loading the Jyutping character dictionary timed out."
        ) from error

    try:
        pronunciations = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise ModelLoadError(
            "The Jyutping character dictionary returned invalid data."
        ) from error
    if not isinstance(pronunciations, dict):
        raise ModelLoadError(
            "The Jyutping character dictionary returned invalid data."
        )
    return pronunciations


def suggest_jyutping(text):
    helper = ROOT / "jyutping_lexicon.js"
    try:
        result = subprocess.run(
            [os.environ.get("NODE_BINARY", "node"), str(helper)],
            input=json.dumps({"text": text}, ensure_ascii=False),
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
    except FileNotFoundError as error:
        raise JyutpingSuggestionError(
            "Node.js is required to suggest Jyutping."
        ) from error
    except subprocess.CalledProcessError as error:
        LOGGER.error("Could not suggest Jyutping: %s", error.stderr.strip())
        raise JyutpingSuggestionError(
            "Jyutping could not be generated from this text."
        ) from error
    except subprocess.TimeoutExpired as error:
        raise JyutpingSuggestionError(
            "Generating Jyutping timed out."
        ) from error

    try:
        suggestion = json.loads(result.stdout)
    except json.JSONDecodeError as error:
        raise JyutpingSuggestionError(
            "The Jyutping dictionary returned invalid data."
        ) from error
    if (
        not isinstance(suggestion, dict)
        or not isinstance(suggestion.get("jyutping"), str)
        or not isinstance(suggestion.get("unresolvedCharacters"), list)
    ):
        raise JyutpingSuggestionError(
            "The Jyutping dictionary returned invalid data."
        )
    return suggestion


def load_model_bundle():
    global MODEL_BUNDLE
    if MODEL_BUNDLE is not None:
        return MODEL_BUNDLE

    with MODEL_LOCK:
        if MODEL_BUNDLE is not None:
            return MODEL_BUNDLE
        try:
            import torch
            from transformers import Wav2Vec2ForCTC, Wav2Vec2Processor
        except ImportError as error:
            raise MissingDependenciesError(
                "Install the local model dependencies from requirements.txt."
            ) from error

        LOGGER.info(
            "Loading the ungated %s model. The first request may download about 1.2 GB.",
            MODEL_ID,
        )
        try:
            processor = Wav2Vec2Processor.from_pretrained(MODEL_ID)
            tokenizer = processor.tokenizer
            character_pronunciations = load_character_pronunciations(
                tokenizer.get_vocab()
            )
            device = choose_device(torch)
            model = Wav2Vec2ForCTC.from_pretrained(MODEL_ID).eval().to(device)
        except OSError as error:
            raise ModelLoadError(
                "The public Cantonese ASR model could not be downloaded or loaded. "
                "Check network access, available memory, and the local log."
            ) from error
        except RuntimeError as error:
            raise ModelLoadError(
                "The model could not be initialized on this device. Check the local log."
            ) from error

        MODEL_BUNDLE = {
            "model": model,
            "processor": processor,
            "tokenizer": tokenizer,
            "characterPronunciations": character_pronunciations,
            "device": device,
            "torch": torch,
        }
        LOGGER.info("Cantonese ASR model is ready on %s.", device)
        return MODEL_BUNDLE


def score_audio(audio_bytes, expected_text, expected_jyutping):
    try:
        import soundfile as sf
    except ImportError as error:
        raise MissingDependenciesError(
            "Install the local model dependencies from requirements.txt."
        ) from error

    parsed_jyutping = parse_jyutping_syllables(expected_jyutping)
    if any(tone is None for _, tone in parsed_jyutping):
        raise ValueError(
            "Each Jyutping syllable must include a tone number from 1 to 6."
        )
    syllables = [syllable for syllable, _ in parsed_jyutping]
    syllables_with_tones = [
        f"{syllable}{tone}" for syllable, tone in parsed_jyutping
    ]
    characters = target_han_characters(expected_text)
    if len(characters) != len(syllables):
        raise ValueError(
            "The written target and Jyutping must have the same number of syllables."
        )

    try:
        audio, sample_rate = sf.read(
            io.BytesIO(audio_bytes),
            dtype="float32",
            always_2d=True,
        )
    except (RuntimeError, OSError) as error:
        raise InvalidAudioError("The recording is not a readable WAV file.") from error

    if sample_rate != SAMPLE_RATE:
        raise InvalidAudioError("The recording must be 16 kHz WAV audio.")
    if audio.shape[1] == 0:
        raise InvalidAudioError("The recording contains no audio channels.")
    mono_audio = audio.mean(axis=1)
    if len(mono_audio) < SAMPLE_RATE // 5:
        raise InvalidAudioError("The recording is too short to analyze.")

    bundle = load_model_bundle()
    processor = bundle["processor"]
    tokenizer = bundle["tokenizer"]
    vocabulary = tokenizer.get_vocab()
    encoded_target = [
        vocabulary.get(character, tokenizer.unk_token_id)
        for character in characters
    ]
    if tokenizer.unk_token_id in encoded_target:
        raise ValueError("The written target contains a character unknown to this model.")

    features = processor(
        mono_audio,
        sampling_rate=SAMPLE_RATE,
        return_tensors="pt",
    )
    input_values = features.input_values.to(bundle["device"])
    attention_mask = (
        features.attention_mask.to(bundle["device"])
        if getattr(features, "attention_mask", None) is not None
        else None
    )
    with INFERENCE_LOCK:
        with bundle["torch"].inference_mode():
            logits = bundle["model"](
                input_values=input_values,
                attention_mask=attention_mask,
            ).logits
            log_probabilities = bundle["torch"].log_softmax(
                logits[0].float(),
                dim=-1,
            ).cpu().tolist()
            recognized_text = processor.batch_decode(logits.argmax(dim=-1))[0]

    recognized_characters = [
        character
        for character in target_han_characters(recognized_text)
        if vocabulary.get(character) not in (None, tokenizer.pad_token_id)
    ]
    recognized_token_ids = [
        vocabulary[character]
        for character in recognized_characters
    ]
    recognized_frames = (
        ctc_forced_alignment_frames(
            log_probabilities,
            recognized_token_ids,
            tokenizer.pad_token_id,
        )
        if recognized_token_ids
        else []
    )
    alignment = align_expected_to_recognized(
        characters,
        syllables,
        recognized_characters,
        bundle["characterPronunciations"],
    )
    matched_pairs = [
        (expected_index, recognized_index)
        for expected_index, recognized_index in alignment
        if expected_index is not None and recognized_index is not None
    ]
    aligned_frames = [
        recognized_frames[recognized_index]
        for _, recognized_index in matched_pairs
    ]
    matched_scores = (
        score_jyutping_components(
            log_probabilities,
            aligned_frames,
            [
                syllables_with_tones[expected_index]
                for expected_index, _ in matched_pairs
            ],
            [
                characters[expected_index]
                for expected_index, _ in matched_pairs
            ],
            vocabulary,
            bundle["characterPronunciations"],
            tokenizer.pad_token_id,
        )
        if matched_pairs
        else []
    )
    pitch_contours = extract_pitch_contours(
        mono_audio,
        aligned_frames,
        len(log_probabilities),
        SAMPLE_RATE,
    )

    def percentage(value):
        return round(float(value) * 100, 1)

    scores_by_target = {
        expected_index: (
            score,
            pitch,
            *audio_clip_bounds(
                recognized_frames[recognized_index],
                len(log_probabilities),
                len(mono_audio),
                SAMPLE_RATE,
            ),
        )
        for (expected_index, recognized_index), score, pitch in zip(
            matched_pairs,
            matched_scores,
            pitch_contours,
        )
    }
    results = []
    for index, (character, (syllable, tone_number)) in enumerate(
        zip(characters, parsed_jyutping)
    ):
        aligned = scores_by_target.get(index)
        if aligned:
            item, pitch_points, audio_start, audio_end = aligned
            onset = item["onset"]
            rime = item["rime"]
            tone = item["tone"]
            results.append(
                {
                    "character": item["character"],
                    "syllable": item["symbol"],
                    "confidence": percentage(item["confidence"]),
                    "onset": {
                        "symbol": onset["symbol"],
                        "heard": onset["heard"],
                        "confidence": percentage(onset["confidence"]),
                    },
                    "rime": (
                        {
                            "symbol": rime["symbol"],
                            "heard": rime["heard"],
                            "confidence": percentage(rime["confidence"]),
                        }
                        if rime
                        else None
                    ),
                    "tone": {
                        "symbol": tone["symbol"],
                        "heard": tone["heard"],
                        "confidence": percentage(tone["confidence"]),
                    },
                    "pitch": [
                        {
                            "time": round(float(time), 3),
                            "hz": round(float(hz), 1) if hz is not None else None,
                        }
                        for time, hz in pitch_points
                    ],
                    "audioStart": audio_start,
                    "audioEnd": audio_end,
                    "missing": False,
                }
            )
            continue

        expected_onset, expected_rime = jyutping_components(syllable)
        results.append(
            {
                "character": character,
                "syllable": syllable,
                "confidence": 0,
                "onset": {
                    "symbol": expected_onset or "∅",
                    "heard": "—",
                    "confidence": 0,
                },
                "rime": (
                    {
                        "symbol": expected_rime,
                        "heard": "—",
                        "confidence": 0,
                    }
                    if expected_rime
                    else None
                ),
                "tone": {
                    "symbol": str(tone_number),
                    "heard": "—",
                    "confidence": 0,
                },
                "pitch": [],
                "missing": True,
            }
        )

    return {
        "model": MODEL_ID,
        "scoreType": "ctc-jyutping-tone-component-posterior",
        "recognizedText": recognized_text,
        "toneScored": True,
        "coverage": {
            "spoken": len(matched_pairs),
            "total": len(characters),
            "missingCharacters": [
                characters[index]
                for index in range(len(characters))
                if index not in scores_by_target
            ],
        },
        "syllables": results,
        "device": str(bundle["device"]),
    }


class RequestHandler(SimpleHTTPRequestHandler):
    def do_GET(self):
        if urlsplit(self.path).path == "/api/status":
            self.send_json(
                200,
                {
                    "ready": MODEL_BUNDLE is not None,
                    "model": MODEL_ID,
                    "license": MODEL_LICENSE,
                    "gated": False,
                    "toneScored": True,
                    "audioStaysLocal": True,
                },
            )
            return
        super().do_GET()

    def do_POST(self):
        path = urlsplit(self.path).path
        if path == "/api/jyutping":
            self.handle_jyutping_suggestion()
            return
        if path != "/api/score":
            self.send_json(404, {"error": "Unknown endpoint."})
            return
        if not self.headers.get("Content-Type", "").startswith("audio/wav"):
            self.send_json(415, {"error": "Send a 16 kHz WAV recording."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid recording length."})
            return
        if content_length <= 0 or content_length > MAX_AUDIO_BYTES:
            self.send_json(413, {"error": "The recording is empty or too large."})
            return

        expected_text = unquote(self.headers.get("X-Expected-Text", "")).strip()
        expected_jyutping = unquote(
            self.headers.get("X-Expected-Jyutping", "")
        ).strip()
        if not expected_text or not expected_jyutping:
            self.send_json(400, {"error": "Enter both the target text and Jyutping."})
            return

        try:
            result = score_audio(
                self.rfile.read(content_length),
                expected_text,
                expected_jyutping,
            )
        except MissingDependenciesError as error:
            LOGGER.error("%s", error)
            self.send_json(503, {"error": str(error)})
        except ModelLoadError as error:
            LOGGER.exception("Could not load the Cantonese ASR model.")
            self.send_json(503, {"error": str(error)})
        except InvalidAudioError as error:
            self.send_json(400, {"error": str(error)})
        except ValueError as error:
            self.send_json(422, {"error": str(error)})
        except RuntimeError as error:
            LOGGER.exception("Cantonese scoring failed.")
            self.send_json(
                500,
                {"error": "The model could not analyze this recording. Check the server log."},
            )
        else:
            self.send_json(200, result)

    def handle_jyutping_suggestion(self):
        if not self.headers.get("Content-Type", "").startswith("application/json"):
            self.send_json(415, {"error": "Send the text as JSON."})
            return
        try:
            content_length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            self.send_json(400, {"error": "Invalid text length."})
            return
        if content_length <= 0 or content_length > MAX_TEXT_BYTES:
            self.send_json(413, {"error": "The text is empty or too long."})
            return
        try:
            payload = json.loads(self.rfile.read(content_length))
        except (json.JSONDecodeError, UnicodeDecodeError):
            self.send_json(400, {"error": "The text request is not valid JSON."})
            return
        if not isinstance(payload, dict) or not isinstance(payload.get("text"), str):
            self.send_json(400, {"error": "Enter Cantonese text to get Jyutping."})
            return
        text = payload["text"].strip()
        if not text:
            self.send_json(400, {"error": "Enter Cantonese text to get Jyutping."})
            return
        try:
            suggestion = suggest_jyutping(text)
        except JyutpingSuggestionError as error:
            LOGGER.exception("Could not generate Jyutping.")
            self.send_json(503, {"error": str(error)})
        else:
            self.send_json(200, suggestion)

    def send_json(self, status, payload):
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format_string, *args):
        LOGGER.info("%s - %s", self.address_string(), format_string % args)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    server = ThreadingHTTPServer(
        (HOST, PORT),
        partial(RequestHandler, directory=str(ROOT)),
    )
    LOGGER.info("Open http://%s:%s to use the standalone app.", HOST, PORT)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        LOGGER.info("Stopping the local app.")
    finally:
        server.server_close()
