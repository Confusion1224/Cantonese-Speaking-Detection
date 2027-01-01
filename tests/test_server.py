import sys
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import server


class _Audio:
    shape = (16_000, 1)

    def mean(self, axis):
        return [0.0] * self.shape[0]


class _Tensor:
    def to(self, device):
        return self


class _Logits:
    def __getitem__(self, index):
        return self

    def float(self):
        return self

    def argmax(self, dim):
        return self


class _LogProbabilities:
    def cpu(self):
        return self

    def tolist(self):
        return [[-2.0, -0.1]]


class _Tokenizer:
    pad_token_id = 0
    unk_token_id = 2

    def get_vocab(self):
        return {"[PAD]": 0, "好": 1}


class _Processor:
    def __call__(self, audio, sampling_rate, return_tensors):
        return SimpleNamespace(input_values=_Tensor(), attention_mask=None)

    def batch_decode(self, logits):
        return ["好"]


class _Torch:
    @staticmethod
    def inference_mode():
        return nullcontext()

    @staticmethod
    def log_softmax(logits, dim):
        return _LogProbabilities()


class _Model:
    def __call__(self, **kwargs):
        return SimpleNamespace(logits=_Logits())


class ServerScoringTests(unittest.TestCase):
    def test_preserves_tone_when_passing_jyutping_to_component_scorer(self):
        score = {
            "character": "好",
            "symbol": "hou2",
            "confidence": 0.9,
            "onset": {"symbol": "h", "heard": "h", "confidence": 0.9},
            "rime": {"symbol": "ou", "heard": "ou", "confidence": 0.9},
            "tone": {"symbol": "2", "heard": "2", "confidence": 0.9},
        }
        bundle = {
            "processor": _Processor(),
            "tokenizer": _Tokenizer(),
            "characterPronunciations": {"好": ["hou2"]},
            "device": "cpu",
            "torch": _Torch(),
            "model": _Model(),
        }
        soundfile = SimpleNamespace(
            read=lambda *args, **kwargs: (_Audio(), server.SAMPLE_RATE)
        )
        with (
            patch.dict(sys.modules, {"soundfile": soundfile}),
            patch.object(server, "load_model_bundle", return_value=bundle),
            patch.object(
                server,
                "ctc_forced_alignment_frames",
                return_value=[[0]],
            ),
            patch.object(
                server,
                "align_expected_to_recognized",
                return_value=[(0, 0)],
            ),
            patch.object(
                server,
                "score_jyutping_components",
                return_value=[score],
            ) as component_scorer,
            patch.object(
                server,
                "extract_pitch_contours",
                return_value=[[(0.5, 180.0)]],
            ),
            patch.object(server, "audio_clip_bounds", return_value=(0.1, 0.5)),
        ):
            result = server.score_audio(b"wav", "好", "hou2")

        self.assertEqual(component_scorer.call_args.args[2], ["hou2"])
        self.assertEqual(result["syllables"][0]["audioStart"], 0.1)
        self.assertEqual(result["syllables"][0]["audioEnd"], 0.5)


if __name__ == "__main__":
    unittest.main()
