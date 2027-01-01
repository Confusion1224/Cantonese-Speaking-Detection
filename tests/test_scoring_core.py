import math
import unittest

from scoring_core import (
    audio_clip_bounds,
    align_expected_to_recognized,
    ctc_forced_alignment_frames,
    extract_pitch_contours,
    jyutping_components,
    parse_jyutping_syllables,
    remove_jyutping_tones,
    score_jyutping_components,
    target_han_characters,
)


class JyutpingTests(unittest.TestCase):
    def test_removes_tones_and_splits_onset_and_rime(self):
        self.assertEqual(remove_jyutping_tones("gwong2 faa1"), "gwong faa")
        self.assertEqual(
            parse_jyutping_syllables("gwong2 faa1"),
            [("gwong", 2), ("faa", 1)],
        )
        self.assertEqual(jyutping_components("gwong2"), ("gw", "ong"))
        self.assertEqual(jyutping_components("aa1"), ("", "aa"))
        self.assertEqual(jyutping_components("ng5"), ("ng", ""))

    def test_extracts_han_characters(self):
        self.assertEqual(target_han_characters("花 一"), ["花", "一"])
        with self.assertRaises(ValueError):
            target_han_characters(" ")


class AlignmentTests(unittest.TestCase):
    def test_computes_padded_audio_bounds_for_an_aligned_syllable(self):
        self.assertEqual(
            audio_clip_bounds([10, 11], 100, 16_000, 16_000),
            (0.06, 0.16),
        )
        self.assertEqual(
            audio_clip_bounds([0, 99], 100, 16_000, 16_000),
            (0.0, 1.0),
        )
        with self.assertRaises(ValueError):
            audio_clip_bounds([], 100, 16_000, 16_000)

    def test_aligns_a_missing_syllable_without_shifting_following_words(self):
        alignment = align_expected_to_recognized(
            ["我", "屋", "企", "有", "四", "個", "人"],
            ["ngo5", "uk1", "kei2", "jau5", "sei3", "go3", "jan4"],
            ["俄", "屋", "企", "四", "個", "人"],
            {
                "我": ["ngo5"],
                "俄": ["ngo4"],
                "屋": ["uk1"],
                "企": ["kei2"],
                "有": ["jau5"],
                "四": ["sei3"],
                "個": ["go3"],
                "人": ["jan4"],
            },
        )
        self.assertEqual(
            alignment,
            [(0, 0), (1, 1), (2, 2), (3, None), (4, 3), (5, 4), (6, 5)],
        )

    def test_aligns_expected_tokens_to_frame_indexes(self):
        log_probabilities = [
            [math.log(0.9), math.log(0.05), math.log(0.05)],
            [math.log(0.05), math.log(0.9), math.log(0.05)],
            [math.log(0.9), math.log(0.05), math.log(0.05)],
            [math.log(0.05), math.log(0.05), math.log(0.9)],
        ]
        self.assertEqual(
            ctc_forced_alignment_frames(log_probabilities, [1, 2], blank_id=0),
            [[1], [3]],
        )

    def test_repeated_targets_need_a_blank_frame_between(self):
        log_probabilities = [
            [math.log(0.05), math.log(0.9)],
            [math.log(0.9), math.log(0.05)],
            [math.log(0.05), math.log(0.9)],
        ]
        self.assertEqual(
            ctc_forced_alignment_frames(log_probabilities, [1, 1], blank_id=0),
            [[0], [2]],
        )
        with self.assertRaises(ValueError):
            ctc_forced_alignment_frames(log_probabilities[:2], [1, 1], blank_id=0)


class ComponentScoringTests(unittest.TestCase):
    def test_groups_character_posteriors_by_syllable_onset_rime_and_tone(self):
        log_probabilities = [
            [math.log(0.1), math.log(0.4), math.log(0.3), math.log(0.2)],
            [math.log(0.1), math.log(0.4), math.log(0.3), math.log(0.2)],
        ]
        results = score_jyutping_components(
            log_probabilities,
            [[0, 1]],
            ["faa1"],
            ["花"],
            {"[PAD]": 0, "花": 1, "怕": 2, "呀": 3},
            {"花": ["faa1"], "怕": ["paa1"], "呀": ["aa3"]},
            blank_id=0,
        )
        self.assertAlmostEqual(results[0]["confidence"], 0.4)
        self.assertAlmostEqual(results[0]["onset"]["confidence"], 0.4)
        self.assertAlmostEqual(results[0]["rime"]["confidence"], 0.9)
        self.assertAlmostEqual(results[0]["tone"]["confidence"], 0.7)
        self.assertEqual(results[0]["tone"]["symbol"], "1")
        self.assertEqual(results[0]["onset"]["heard"], "f")
        self.assertEqual(results[0]["rime"]["heard"], "aa")
        self.assertEqual(results[0]["tone"]["heard"], "1")

    def test_reports_most_likely_posterior_components_as_heard(self):
        log_probabilities = [[
            math.log(0.05),
            math.log(0.15),
            math.log(0.6),
            math.log(0.2),
        ]]
        result = score_jyutping_components(
            log_probabilities,
            [[0]],
            ["faa1"],
            ["花"],
            {"[PAD]": 0, "花": 1, "怕": 2, "疤": 3},
            {"花": ["faa1"], "怕": ["paa1"], "疤": ["baa2"]},
            blank_id=0,
        )[0]
        self.assertEqual(result["onset"]["heard"], "p")
        self.assertEqual(result["rime"]["heard"], "aa")
        self.assertEqual(result["tone"]["heard"], "1")

    def test_estimates_pitch_for_aligned_synthetic_tone_and_ignores_silence(self):
        sample_rate = 16_000
        samples = [
            (
                0.4 * math.sin(2 * math.pi * 180 * index / sample_rate)
                if index < sample_rate * 7 // 20
                else 0.0
            )
            for index in range(sample_rate * 3 // 5)
        ]
        contour = extract_pitch_contours(
            samples,
            [list(range(5, 15)), list(range(20, 25))],
            frame_count=30,
            sample_rate=sample_rate,
        )
        voiced = [hz for _, hz in contour[0] if hz is not None]
        self.assertGreater(len(voiced), 5)
        self.assertAlmostEqual(sorted(voiced)[len(voiced) // 2], 180, delta=8)
        self.assertTrue(all(hz is None for _, hz in contour[1]))

    def test_rejects_jyutping_without_tone_or_wrong_character_reading(self):
        log_probabilities = [[math.log(0.1), math.log(0.9)]]
        with self.assertRaisesRegex(ValueError, "tone number"):
            score_jyutping_components(
                log_probabilities,
                [[0]],
                ["faa"],
                ["花"],
                {"[PAD]": 0, "花": 1},
                {"花": ["faa1"]},
                blank_id=0,
            )
        with self.assertRaisesRegex(ValueError, "not a listed Jyutping reading"):
            score_jyutping_components(
                log_probabilities,
                [[0]],
                ["faa2"],
                ["花"],
                {"[PAD]": 0, "花": 1},
                {"花": ["faa1"]},
                blank_id=0,
            )

    def test_uses_one_canonical_tone_for_polyphonic_character_candidates(self):
        log_probabilities = [[
            math.log(0.1),
            math.log(0.3),
            math.log(0.4),
            math.log(0.2),
        ]]
        result = score_jyutping_components(
            log_probabilities,
            [[0]],
            ["aa3"],
            ["呀"],
            {"[PAD]": 0, "多": 1, "花": 2, "呀": 3},
            {"多": ["do1", "do3"], "花": ["faa1"], "呀": ["aa3"]},
            blank_id=0,
        )
        self.assertAlmostEqual(result[0]["tone"]["confidence"], 0.2)


if __name__ == "__main__":
    unittest.main()
