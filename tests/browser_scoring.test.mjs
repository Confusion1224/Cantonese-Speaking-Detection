import assert from 'node:assert/strict';
import test from 'node:test';

import {
    alignExpectedToRecognized,
    audioClipBounds,
    analyzeLogits,
    ctcForcedAlignmentFrames,
    decodeCtc,
    extractPitchContours,
    logSoftmax,
    parseJyutpingSyllables
} from '../browser_scoring.mjs';

test('aligns a skipped word without shifting the later characters', () => {
    const expected = ['我', '屋', '企', '有', '四', '個', '人'];
    const syllables = ['ngo5', 'uk1', 'kei2', 'jau5', 'sei3', 'go3', 'jan4'];
    const recognized = ['俄', '屋', '企', '四', '個', '人'];
    const pronunciations = {
        我: ['ngo5'],
        俄: ['ngo4'],
        屋: ['uk1'],
        企: ['kei2'],
        有: ['jau5'],
        四: ['sei3'],
        個: ['go3'],
        人: ['jan4']
    };

    assert.deepEqual(
        alignExpectedToRecognized(expected, syllables, recognized, pronunciations),
        [[0, 0], [1, 1], [2, 2], [3, null], [4, 3], [5, 4], [6, 5]]
    );
});

test('normalizes logits and aligns CTC tokens across blank frames', () => {
    const logits = new Float32Array([
        4, 0,
        4, 0,
        0, 4,
        4, 0,
        0, 4
    ]);
    const logProbabilities = logSoftmax(logits, 5, 2);

    assert.ok(logProbabilities[0] < 0);
    assert.deepEqual(
        ctcForcedAlignmentFrames(logProbabilities, 5, 2, [0, 0], 1),
        [[0, 1], [3]]
    );
});

test('decodes only labels present in the model output vocabulary', () => {
    const vocabulary = { 我: 0, '[PAD]': 1, '<s>': 2, '</s>': 3 };
    const logits = new Float32Array([4, 0, 0, 4, 0, 4]);

    assert.equal(
        decodeCtc(logits, 3, vocabulary, 1, 2, {
            specialTokens: ['[PAD]', '<s>', '</s>']
        }),
        '我'
    );
});

test('analyzes a short recording into per-character Cantonese scores', () => {
    const vocabulary = { 我: 0, '|': 1, 好: 2, '[PAD]': 3 };
    const tokenIds = [0, 0, 3, 2, 2, 3];
    const logits = new Float32Array(tokenIds.length * 4);
    for (let frame = 0; frame < tokenIds.length; frame += 1) {
        logits.fill(-8, frame * 4, (frame + 1) * 4);
        logits[frame * 4 + tokenIds[frame]] = 8;
    }
    const audio = Float32Array.from(
        { length: 16_000 },
        (_, index) => 0.2 * Math.sin(2 * Math.PI * 180 * index / 16_000)
    );

    const result = analyzeLogits({
        logits,
        dimensions: [1, tokenIds.length, 4],
        audio,
        expectedText: '我好',
        expectedJyutping: 'ngo5 hou2',
        vocabulary,
        tokenizer: {
            blankTokenId: 3,
            wordDelimiterToken: '|',
            specialTokens: ['[PAD]']
        },
        characterPronunciations: { 我: ['ngo5'], 好: ['hou2'] }
    });

    assert.equal(result.recognizedText, '我好');
    assert.deepEqual(result.coverage, {
        spoken: 2,
        total: 2,
        missingCharacters: []
    });
    assert.deepEqual(result.syllables.map(item => item.character), ['我', '好']);
    assert.ok(result.syllables.every(item => item.confidence > 99));
    assert.ok(result.syllables.every(
        item => Number.isFinite(item.audioStart)
            && Number.isFinite(item.audioEnd)
            && item.audioEnd > item.audioStart
    ));
});

test('extracts a stable pitch contour from a voiced tone', () => {
    const sampleRate = 16_000;
    const samples = Float32Array.from(
        { length: sampleRate / 2 },
        (_, index) => 0.2 * Math.sin(2 * Math.PI * 200 * index / sampleRate)
    );
    const [contour] = extractPitchContours(samples, [[2, 3, 4]], 10, sampleRate);
    const voiced = contour.map(point => point.hz).filter(Number.isFinite);

    assert.ok(voiced.length > 0);
    assert.ok(voiced.every(hz => Math.abs(hz - 200) < 5));
});

test('computes a padded, sample-bounded replay interval', () => {
    assert.deepEqual(audioClipBounds([10, 11], 100, 16_000, 16_000), [0.06, 0.16]);
    assert.deepEqual(audioClipBounds([0, 99], 100, 16_000, 16_000), [0, 1]);
    assert.throws(() => audioClipBounds([], 100, 16_000, 16_000), /aligned frames/);
});

test('allows optional tones in parsing but requires tones to score pronunciation', () => {
    assert.deepEqual(parseJyutpingSyllables('ngo5 hou2'), [
        { syllable: 'ngo', tone: 5 },
        { syllable: 'hou', tone: 2 }
    ]);
    assert.deepEqual(parseJyutpingSyllables('ngo'), [
        { syllable: 'ngo', tone: null }
    ]);
    assert.throws(() => analyzeLogits({
        logits: new Float32Array([0, 1]),
        dimensions: [1, 1, 2],
        audio: new Float32Array(160),
        expectedText: '我',
        expectedJyutping: 'ngo',
        vocabulary: { 我: 0, '[PAD]': 1 },
        tokenizer: { blankTokenId: 1, specialTokens: ['[PAD]'] },
        characterPronunciations: { 我: ['ngo5'] }
    }), /tone/i);
});
