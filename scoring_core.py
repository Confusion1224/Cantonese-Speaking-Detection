import math
import re
import unicodedata
from typing import Mapping, Sequence, TypedDict


JYUTPING_INITIALS = (
    "gw",
    "kw",
    "ng",
    "b",
    "p",
    "m",
    "f",
    "d",
    "t",
    "n",
    "l",
    "g",
    "k",
    "h",
    "w",
    "z",
    "c",
    "s",
    "j",
)


class ComponentScore(TypedDict):
    symbol: str
    confidence: float
    heard: str


class SyllableScore(TypedDict):
    symbol: str
    character: str
    confidence: float
    onset: ComponentScore
    rime: ComponentScore | None
    tone: ComponentScore


def parse_jyutping_syllables(jyutping: str) -> list[tuple[str, int | None]]:
    if not isinstance(jyutping, str) or not jyutping.strip():
        raise ValueError("A Jyutping target is required.")

    syllables = []
    for syllable in jyutping.lower().split():
        match = re.fullmatch(r"([a-z]+)([1-6])?", syllable)
        if not match:
            raise ValueError(f"Invalid Jyutping syllable: {syllable}")
        tone = int(match.group(2)) if match.group(2) else None
        syllables.append((match.group(1), tone))
    return syllables


def remove_jyutping_tones(jyutping: str) -> str:
    return " ".join(
        syllable for syllable, _ in parse_jyutping_syllables(jyutping)
    )


def jyutping_components(syllable: str) -> tuple[str, str]:
    syllable_without_tone = remove_jyutping_tones(syllable).split()[0]
    onset = next(
        (
            initial
            for initial in JYUTPING_INITIALS
            if syllable_without_tone.startswith(initial)
        ),
        "",
    )
    rime = syllable_without_tone[len(onset) :]
    if not rime and syllable_without_tone not in {"m", "ng"}:
        raise ValueError(f"Invalid Jyutping syllable: {syllable}")
    return onset, rime


def _estimate_pitch_hz(samples: Sequence[float], sample_rate: int) -> float | None:
    import numpy as np

    signal = np.asarray(samples, dtype=np.float64)
    if signal.size < 40 or not np.isfinite(signal).all():
        return None
    signal = signal - np.mean(signal)
    if float(np.sqrt(np.mean(signal * signal))) < 0.003:
        return None
    signal *= np.hanning(signal.size)

    fft_size = 1 << (2 * signal.size - 1).bit_length()
    spectrum = np.fft.rfft(signal, n=fft_size)
    autocorrelation = np.fft.irfft(spectrum * np.conjugate(spectrum), n=fft_size)
    autocorrelation = autocorrelation[: signal.size]
    if autocorrelation[0] <= 0:
        return None

    minimum_lag = max(2, int(sample_rate / 600))
    maximum_lag = min(int(sample_rate / 70), signal.size - 2)
    if minimum_lag >= maximum_lag:
        return None

    normalized = autocorrelation / autocorrelation[0]
    peaks = [
        lag
        for lag in range(minimum_lag + 1, maximum_lag)
        if normalized[lag] >= normalized[lag - 1]
        and normalized[lag] >= normalized[lag + 1]
    ]
    if not peaks:
        return None
    lag = max(peaks, key=lambda candidate: normalized[candidate])
    if normalized[lag] < 0.3:
        return None

    left, center, right = normalized[lag - 1 : lag + 2]
    denominator = left - 2 * center + right
    offset = 0.5 * (left - right) / denominator if denominator else 0.0
    refined_lag = lag + max(-0.5, min(0.5, float(offset)))
    return sample_rate / refined_lag


def extract_pitch_contours(
    samples: Sequence[float],
    aligned_frames: Sequence[Sequence[int]],
    frame_count: int,
    sample_rate: int,
) -> list[list[tuple[float, float | None]]]:
    import numpy as np

    if frame_count <= 0 or sample_rate <= 0:
        raise ValueError("Pitch extraction requires valid audio frames and sample rate.")
    audio = np.asarray(samples, dtype=np.float64)
    if audio.ndim != 1:
        raise ValueError("Pitch extraction requires mono audio.")
    if audio.size == 0:
        return [[] for _ in aligned_frames]

    frame_step = audio.size / frame_count
    window_size = min(int(sample_rate * 0.04), audio.size)
    hop_size = max(1, int(sample_rate * 0.01))
    padding = int(sample_rate * 0.025)
    contours = []
    for frames in aligned_frames:
        if not frames:
            contours.append([])
            continue
        syllable_start = int(min(frames) * frame_step)
        syllable_end = int((max(frames) + 1) * frame_step)
        segment_start = max(0, syllable_start - padding)
        segment_end = min(audio.size, syllable_end + padding)
        if segment_end - segment_start < window_size:
            center = (syllable_start + syllable_end) // 2
            segment_start = max(0, center - window_size // 2)
            segment_end = min(audio.size, segment_start + window_size)
            segment_start = max(0, segment_end - window_size)

        last_start = max(segment_start, segment_end - window_size)
        starts = list(range(segment_start, last_start + 1, hop_size))
        if not starts or starts[-1] != last_start:
            starts.append(last_start)

        duration = max(1, segment_end - segment_start)
        points = []
        for start in starts:
            window = audio[start : start + window_size]
            hz = _estimate_pitch_hz(window, sample_rate)
            relative_time = (start + window_size / 2 - segment_start) / duration
            points.append((min(1.0, max(0.0, relative_time)), hz))
        contours.append(points)
    return contours


def audio_clip_bounds(
    aligned_frames: Sequence[int],
    frame_count: int,
    sample_count: int,
    sample_rate: int,
    padding_ms: int = 40,
) -> tuple[float, float]:
    if (
        not aligned_frames
        or frame_count <= 0
        or sample_count <= 0
        or sample_rate <= 0
        or padding_ms < 0
        or any(frame < 0 or frame >= frame_count for frame in aligned_frames)
    ):
        raise ValueError("Audio clip bounds require valid aligned frames and audio.")

    frame_step = sample_count / frame_count
    padding_samples = int(sample_rate * padding_ms / 1_000)
    start_sample = max(
        0,
        math.floor(min(aligned_frames) * frame_step) - padding_samples,
    )
    end_sample = min(
        sample_count,
        math.ceil((max(aligned_frames) + 1) * frame_step) + padding_samples,
    )
    return round(start_sample / sample_rate, 3), round(end_sample / sample_rate, 3)


def target_han_characters(text: str) -> list[str]:
    if not isinstance(text, str) or not text.strip():
        raise ValueError("A written Cantonese target is required.")
    return [
        character
        for character in text
        if "CJK" in unicodedata.name(character, "")
        and unicodedata.category(character).startswith("L")
    ]


def ctc_forced_alignment_frames(
    log_probabilities: Sequence[Sequence[float]],
    target_ids: Sequence[int],
    blank_id: int,
) -> list[list[int]]:
    if not target_ids:
        raise ValueError("The target contains no model tokens.")
    if any(token_id == blank_id for token_id in target_ids):
        raise ValueError("The CTC target cannot contain the blank token.")
    if not log_probabilities:
        raise ValueError("The audio produced no model frames.")

    vocabulary_size = len(log_probabilities[0])
    if blank_id < 0 or blank_id >= vocabulary_size or any(
        len(frame) != vocabulary_size
        or any(token_id < 0 or token_id >= vocabulary_size for token_id in target_ids)
        for frame in log_probabilities
    ):
        raise ValueError("The model output does not match the target vocabulary.")

    extended_target = [blank_id]
    for token_id in target_ids:
        extended_target.extend((token_id, blank_id))

    state_count = len(extended_target)
    frame_count = len(log_probabilities)
    previous = [-math.inf] * state_count
    previous[0] = float(log_probabilities[0][blank_id])
    previous[1] = float(log_probabilities[0][extended_target[1]])
    backpointers = [[-1] * state_count for _ in range(frame_count)]

    for frame_index in range(1, frame_count):
        current = [-math.inf] * state_count
        for state_index, token_id in enumerate(extended_target):
            candidates = [(previous[state_index], state_index)]
            if state_index > 0:
                candidates.append((previous[state_index - 1], state_index - 1))
            if (
                state_index > 1
                and token_id != blank_id
                and token_id != extended_target[state_index - 2]
            ):
                candidates.append((previous[state_index - 2], state_index - 2))

            best_score, previous_state = max(candidates, key=lambda item: item[0])
            if best_score != -math.inf:
                current[state_index] = best_score + float(
                    log_probabilities[frame_index][token_id]
                )
                backpointers[frame_index][state_index] = previous_state
        previous = current

    final_state = max(
        (state_count - 1, state_count - 2),
        key=lambda state: previous[state],
    )
    if previous[final_state] == -math.inf:
        raise ValueError("The target could not be aligned to this recording.")

    path = [final_state]
    for frame_index in range(frame_count - 1, 0, -1):
        final_state = backpointers[frame_index][final_state]
        if final_state < 0:
            raise ValueError("The target could not be aligned to this recording.")
        path.append(final_state)
    path.reverse()

    aligned_frames: list[list[int]] = [[] for _ in target_ids]
    for frame_index, state_index in enumerate(path):
        if state_index % 2 == 1:
            aligned_frames[state_index // 2].append(frame_index)
    if any(not frames for frames in aligned_frames):
        raise ValueError("A target token received no aligned audio frames.")
    return aligned_frames


def align_expected_to_recognized(
    expected_characters: Sequence[str],
    expected_syllables: Sequence[str],
    recognized_characters: Sequence[str],
    character_pronunciations: Mapping[str, Sequence[str]],
) -> list[tuple[int | None, int | None]]:
    """Align target syllables with recognized characters, allowing gaps."""
    if len(expected_characters) != len(expected_syllables):
        raise ValueError("The target characters and syllables must have equal lengths.")

    expected_components = [
        jyutping_components(syllable)
        for syllable in expected_syllables
    ]
    recognized_components: dict[str, list[tuple[str, str]]] = {}
    for character in recognized_characters:
        components = []
        for reading in character_pronunciations.get(character, []):
            try:
                parsed = parse_jyutping_syllables(reading)
                if len(parsed) != 1:
                    continue
                components.append(jyutping_components(reading))
            except ValueError:
                continue
        recognized_components[character] = components

    def substitution_cost(expected_index: int, recognized_index: int) -> float:
        if expected_characters[expected_index] == recognized_characters[recognized_index]:
            return 0.0
        expected_onset, expected_rime = expected_components[expected_index]
        candidates = recognized_components.get(
            recognized_characters[recognized_index],
            [],
        )
        if not candidates:
            return 1.0
        return min(
            (
                int(onset != expected_onset)
                + int(rime != expected_rime)
            ) / 2
            for onset, rime in candidates
        )

    gap_cost = 1.25
    expected_count = len(expected_characters)
    recognized_count = len(recognized_characters)
    costs = [
        [math.inf] * (recognized_count + 1)
        for _ in range(expected_count + 1)
    ]
    backpointers: list[list[str | None]] = [
        [None] * (recognized_count + 1)
        for _ in range(expected_count + 1)
    ]
    costs[0][0] = 0.0

    for expected_index in range(expected_count + 1):
        for recognized_index in range(recognized_count + 1):
            if expected_index == 0 and recognized_index == 0:
                continue
            options = []
            if expected_index and recognized_index:
                options.append((
                    costs[expected_index - 1][recognized_index - 1]
                    + substitution_cost(expected_index - 1, recognized_index - 1),
                    "pair",
                ))
            if expected_index:
                options.append((
                    costs[expected_index - 1][recognized_index] + gap_cost,
                    "missing",
                ))
            if recognized_index:
                options.append((
                    costs[expected_index][recognized_index - 1] + gap_cost,
                    "extra",
                ))
            costs[expected_index][recognized_index], backpointers[
                expected_index
            ][recognized_index] = min(options, key=lambda option: option[0])

    alignment = []
    expected_index = expected_count
    recognized_index = recognized_count
    while expected_index or recognized_index:
        operation = backpointers[expected_index][recognized_index]
        if operation == "pair":
            alignment.append((expected_index - 1, recognized_index - 1))
            expected_index -= 1
            recognized_index -= 1
        elif operation == "missing":
            alignment.append((expected_index - 1, None))
            expected_index -= 1
        elif operation == "extra":
            alignment.append((None, recognized_index - 1))
            recognized_index -= 1
        else:
            raise ValueError("The expected and recognized text could not be aligned.")
    alignment.reverse()
    return alignment


def score_jyutping_components(
    log_probabilities: Sequence[Sequence[float]],
    aligned_frames: Sequence[Sequence[int]],
    syllables: Sequence[str],
    characters: Sequence[str],
    vocabulary: Mapping[str, int],
    character_pronunciations: Mapping[str, Sequence[str]],
    blank_id: int,
) -> list[SyllableScore]:
    if not (
        len(aligned_frames)
        == len(syllables)
        == len(characters)
    ):
        raise ValueError(
            "The written target and Jyutping must have the same number of syllables."
        )

    readings_by_character: dict[
        str, list[tuple[str, int | None, str, str]]
    ] = {}
    for character, readings in character_pronunciations.items():
        components = []
        for reading in readings:
            try:
                parsed = parse_jyutping_syllables(reading)
                if len(parsed) != 1:
                    continue
                base, tone = parsed[0]
                onset, rime = jyutping_components(reading)
            except ValueError:
                continue
            components.append((base, tone, onset, rime))
        readings_by_character[character] = components

    component_token_ids: dict[str, dict[str, set[int]]] = {
        "onset": {},
        "rime": {},
        "tone": {},
    }
    for candidate, token_id in vocabulary.items():
        if token_id == blank_id or not 0 <= token_id < len(log_probabilities[0]):
            continue
        for _, tone, onset, rime in readings_by_character.get(candidate, []):
            component_token_ids["onset"].setdefault(onset or "∅", set()).add(token_id)
            if rime:
                component_token_ids["rime"].setdefault(rime, set()).add(token_id)
            if tone is not None:
                component_token_ids["tone"].setdefault(str(tone), set()).add(token_id)

    results: list[SyllableScore] = []
    for reading, character, frames in zip(syllables, characters, aligned_frames):
        parsed = parse_jyutping_syllables(reading)
        if len(parsed) != 1 or parsed[0][1] is None:
            raise ValueError(
                "Each Jyutping syllable must include a tone number from 1 to 6."
            )
        syllable, expected_tone = parsed[0]
        expected_onset, expected_rime = jyutping_components(syllable)
        target_id = vocabulary.get(character)
        if target_id is None or target_id == blank_id:
            raise ValueError(
                f"The model vocabulary does not contain target character: {character}"
            )
        if not any(
            candidate == syllable and tone == expected_tone
            for candidate, tone, _, _ in readings_by_character.get(character, [])
        ):
            raise ValueError(
                f"{reading} is not a listed Jyutping reading for {character}."
            )

        syllable_ids: set[int] = set()
        onset_ids: set[int] = set()
        rime_ids: set[int] = set()
        tone_ids: set[int] = set()
        for candidate, token_id in vocabulary.items():
            if token_id == blank_id or not 0 <= token_id < len(log_probabilities[0]):
                continue
            candidate_readings = readings_by_character.get(candidate, [])
            for candidate_syllable, tone, onset, rime in candidate_readings:
                if candidate_syllable == syllable and tone == expected_tone:
                    syllable_ids.add(token_id)
                if onset == expected_onset:
                    onset_ids.add(token_id)
                if rime == expected_rime:
                    rime_ids.add(token_id)
            if candidate == character or (
                candidate_readings and candidate_readings[0][1] == expected_tone
            ):
                tone_ids.add(token_id)

        syllable_ids.add(target_id)
        onset_ids.add(target_id)
        if expected_rime:
            rime_ids.add(target_id)
        tone_ids.add(target_id)
        component_token_ids["onset"].setdefault(
            expected_onset or "∅", set()
        ).add(target_id)
        if expected_rime:
            component_token_ids["rime"].setdefault(expected_rime, set()).add(target_id)
        component_token_ids["tone"].setdefault(
            str(expected_tone), set()
        ).add(target_id)

        def posterior_mass(token_ids: set[int]) -> float:
            frame_masses = [
                math.fsum(
                    math.exp(float(log_probabilities[frame][token_id]))
                    for token_id in token_ids
                )
                for frame in frames
            ]
            return min(1.0, math.fsum(frame_masses) / len(frame_masses))

        def most_likely_component(category: str) -> str:
            candidates = component_token_ids[category]
            if not candidates:
                return "—"
            return max(
                candidates.items(),
                key=lambda item: posterior_mass(item[1]),
            )[0]

        results.append(
            {
                "symbol": syllable,
                "character": character,
                "confidence": posterior_mass(syllable_ids),
                "onset": {
                    "symbol": expected_onset or "∅",
                    "confidence": posterior_mass(onset_ids),
                    "heard": most_likely_component("onset"),
                },
                "rime": (
                    {
                        "symbol": expected_rime,
                        "confidence": posterior_mass(rime_ids),
                        "heard": most_likely_component("rime"),
                    }
                    if expected_rime
                    else None
                ),
                "tone": {
                    "symbol": str(expected_tone),
                    "confidence": posterior_mass(tone_ids),
                    "heard": most_likely_component("tone"),
                },
            }
        )
    return results
