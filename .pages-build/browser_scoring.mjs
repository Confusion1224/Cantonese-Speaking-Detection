const JYUTPING_INITIALS = [
    'gw', 'kw', 'ng', 'b', 'p', 'm', 'f', 'd', 't', 'n', 'l', 'g', 'k',
    'h', 'w', 'z', 'c', 's', 'j'
];
const HAN_CHARACTER = /^(?=\p{L}$)\p{Script=Han}$/u;

export function parseJyutpingSyllables(jyutping) {
    if (typeof jyutping !== 'string' || !jyutping.trim()) {
        throw new Error('A written Cantonese target is required.');
    }
    return jyutping.toLowerCase().trim().split(/\s+/).map(syllable => {
        const match = /^([a-z]+)([1-6])?$/.exec(syllable);
        if (!match) throw new Error(`Invalid Jyutping syllable: ${syllable}`);
        return {
            syllable: match[1],
            tone: match[2] ? Number(match[2]) : null
        };
    });
}

export function jyutpingComponents(syllable) {
    const parsed = parseJyutpingSyllables(syllable);
    if (parsed.length !== 1) {
        throw new Error(`Invalid Jyutping syllable: ${syllable}`);
    }
    const base = parsed[0].syllable;
    const onset = JYUTPING_INITIALS.find(initial => base.startsWith(initial)) || '';
    const rime = base.slice(onset.length);
    if (!rime && !['m', 'ng'].includes(base)) {
        throw new Error(`Invalid Jyutping syllable: ${syllable}`);
    }
    return [onset, rime];
}

export function targetHanCharacters(text) {
    if (typeof text !== 'string' || !text.trim()) {
        throw new Error('A written Cantonese target is required.');
    }
    return Array.from(text).filter(character => HAN_CHARACTER.test(character));
}

export function logSoftmax(logits, frameCount, vocabularySize) {
    if (
        !logits
        || logits.length !== frameCount * vocabularySize
        || frameCount <= 0
        || vocabularySize <= 0
    ) {
        throw new Error('The model output does not match the vocabulary.');
    }
    const result = new Float32Array(logits.length);
    for (let frame = 0; frame < frameCount; frame += 1) {
        const offset = frame * vocabularySize;
        let maximum = Number.NEGATIVE_INFINITY;
        for (let token = 0; token < vocabularySize; token += 1) {
            maximum = Math.max(maximum, logits[offset + token]);
        }
        let exponentialSum = 0;
        for (let token = 0; token < vocabularySize; token += 1) {
            exponentialSum += Math.exp(logits[offset + token] - maximum);
        }
        const logNormalizer = maximum + Math.log(exponentialSum);
        for (let token = 0; token < vocabularySize; token += 1) {
            result[offset + token] = logits[offset + token] - logNormalizer;
        }
    }
    return result;
}

export function decodeCtc(
    logits,
    frameCount,
    vocabulary,
    blankId,
    vocabularySize,
    tokenizer = {}
) {
    if (logits.length !== frameCount * vocabularySize) {
        throw new Error('The model output does not match the vocabulary.');
    }
    const tokens = new Array(vocabularySize);
    for (const [token, id] of Object.entries(vocabulary)) {
        if (id >= 0 && id < vocabularySize) tokens[id] = token;
    }

    const specialTokens = new Set(tokenizer.specialTokens || []);
    let text = '';
    let previousToken = blankId;
    for (let frame = 0; frame < frameCount; frame += 1) {
        const offset = frame * vocabularySize;
        let bestToken = 0;
        for (let token = 1; token < vocabularySize; token += 1) {
            if (logits[offset + token] > logits[offset + bestToken]) {
                bestToken = token;
            }
        }
        if (bestToken !== previousToken && bestToken !== blankId) {
            const character = tokens[bestToken];
            if (character && !specialTokens.has(character)) {
                if (character === tokenizer.wordDelimiterToken) {
                    if (text && !text.endsWith(' ')) text += ' ';
                } else {
                    text += character;
                }
            }
        }
        previousToken = bestToken;
    }
    return text.trim();
}

export function ctcForcedAlignmentFrames(
    logProbabilities,
    frameCount,
    vocabularySize,
    targetIds,
    blankId
) {
    if (!targetIds.length) throw new Error('The target contains no model tokens.');
    if (targetIds.includes(blankId)) {
        throw new Error('The CTC target cannot contain the blank token.');
    }
    if (!frameCount || logProbabilities.length !== frameCount * vocabularySize) {
        throw new Error('The audio produced no model frames.');
    }
    if (
        blankId < 0
        || blankId >= vocabularySize
        || targetIds.some(id => id < 0 || id >= vocabularySize)
    ) {
        throw new Error('The model output does not match the target vocabulary.');
    }

    const extendedTarget = [blankId];
    targetIds.forEach(id => extendedTarget.push(id, blankId));
    const stateCount = extendedTarget.length;
    let previous = new Float64Array(stateCount).fill(Number.NEGATIVE_INFINITY);
    previous[0] = logProbabilities[blankId];
    previous[1] = logProbabilities[extendedTarget[1]];
    const backpointers = new Int32Array(frameCount * stateCount).fill(-1);

    for (let frame = 1; frame < frameCount; frame += 1) {
        const current = new Float64Array(stateCount).fill(Number.NEGATIVE_INFINITY);
        for (let state = 0; state < stateCount; state += 1) {
            let bestScore = previous[state];
            let bestState = state;
            if (state > 0 && previous[state - 1] > bestScore) {
                bestScore = previous[state - 1];
                bestState = state - 1;
            }
            if (
                state > 1
                && extendedTarget[state] !== blankId
                && extendedTarget[state] !== extendedTarget[state - 2]
                && previous[state - 2] > bestScore
            ) {
                bestScore = previous[state - 2];
                bestState = state - 2;
            }
            if (bestScore !== Number.NEGATIVE_INFINITY) {
                current[state] =
                    bestScore
                    + logProbabilities[frame * vocabularySize + extendedTarget[state]];
                backpointers[frame * stateCount + state] = bestState;
            }
        }
        previous = current;
    }

    let finalState = stateCount - 1;
    if (previous[stateCount - 2] > previous[finalState]) {
        finalState = stateCount - 2;
    }
    if (previous[finalState] === Number.NEGATIVE_INFINITY) {
        throw new Error('The target could not be aligned to this recording.');
    }
    const path = [finalState];
    for (let frame = frameCount - 1; frame > 0; frame -= 1) {
        finalState = backpointers[frame * stateCount + finalState];
        if (finalState < 0) {
            throw new Error('The target could not be aligned to this recording.');
        }
        path.push(finalState);
    }
    path.reverse();

    const alignedFrames = targetIds.map(() => []);
    path.forEach((state, frame) => {
        if (state % 2 === 1) alignedFrames[Math.floor(state / 2)].push(frame);
    });
    if (alignedFrames.some(frames => !frames.length)) {
        throw new Error('A target token received no aligned audio frames.');
    }
    return alignedFrames;
}

function pronunciationComponents(pronunciations) {
    const result = new Map();
    for (const [character, readings] of Object.entries(pronunciations)) {
        const components = [];
        for (const reading of readings) {
            try {
                const parsed = parseJyutpingSyllables(reading);
                if (parsed.length !== 1) continue;
                const [onset, rime] = jyutpingComponents(reading);
                components.push({
                    syllable: parsed[0].syllable,
                    tone: parsed[0].tone,
                    onset,
                    rime
                });
            } catch {
                continue;
            }
        }
        result.set(character, components);
    }
    return result;
}

export function alignExpectedToRecognized(
    expectedCharacters,
    expectedSyllables,
    recognizedCharacters,
    characterPronunciations,
    gapCost = 1.25
) {
    if (expectedCharacters.length !== expectedSyllables.length) {
        throw new Error('The target characters and syllables must have equal lengths.');
    }
    const expectedComponents = expectedSyllables.map(jyutpingComponents);
    const recognizedReadings = pronunciationComponents(characterPronunciations);
    const substitutionCost = (expectedIndex, recognizedIndex) => {
        if (expectedCharacters[expectedIndex] === recognizedCharacters[recognizedIndex]) {
            return 0;
        }
        const [expectedOnset, expectedRime] = expectedComponents[expectedIndex];
        const candidates = recognizedReadings.get(recognizedCharacters[recognizedIndex]) || [];
        if (!candidates.length) return 1;
        return Math.min(...candidates.map(({ onset, rime }) => (
            (Number(onset !== expectedOnset) + Number(rime !== expectedRime)) / 2
        )));
    };

    const expectedCount = expectedCharacters.length;
    const recognizedCount = recognizedCharacters.length;
    const costs = Array.from(
        { length: expectedCount + 1 },
        () => new Float64Array(recognizedCount + 1).fill(Number.POSITIVE_INFINITY)
    );
    const backpointers = Array.from(
        { length: expectedCount + 1 },
        () => new Int8Array(recognizedCount + 1)
    );
    costs[0][0] = 0;

    for (let expectedIndex = 0; expectedIndex <= expectedCount; expectedIndex += 1) {
        for (let recognizedIndex = 0; recognizedIndex <= recognizedCount; recognizedIndex += 1) {
            if (expectedIndex === 0 && recognizedIndex === 0) continue;
            let best = Number.POSITIVE_INFINITY;
            let operation = 0;
            if (expectedIndex && recognizedIndex) {
                best = costs[expectedIndex - 1][recognizedIndex - 1]
                    + substitutionCost(expectedIndex - 1, recognizedIndex - 1);
                operation = 1;
            }
            if (
                expectedIndex
                && costs[expectedIndex - 1][recognizedIndex] + gapCost < best
            ) {
                best = costs[expectedIndex - 1][recognizedIndex] + gapCost;
                operation = 2;
            }
            if (
                recognizedIndex
                && costs[expectedIndex][recognizedIndex - 1] + gapCost < best
            ) {
                best = costs[expectedIndex][recognizedIndex - 1] + gapCost;
                operation = 3;
            }
            costs[expectedIndex][recognizedIndex] = best;
            backpointers[expectedIndex][recognizedIndex] = operation;
        }
    }

    const alignment = [];
    let expectedIndex = expectedCount;
    let recognizedIndex = recognizedCount;
    while (expectedIndex || recognizedIndex) {
        const operation = backpointers[expectedIndex][recognizedIndex];
        if (operation === 1) {
            alignment.push([expectedIndex - 1, recognizedIndex - 1]);
            expectedIndex -= 1;
            recognizedIndex -= 1;
        } else if (operation === 2) {
            alignment.push([expectedIndex - 1, null]);
            expectedIndex -= 1;
        } else if (operation === 3) {
            alignment.push([null, recognizedIndex - 1]);
            recognizedIndex -= 1;
        } else {
            throw new Error('The expected and recognized text could not be aligned.');
        }
    }
    return alignment.reverse();
}

function addToGroup(groups, symbol, tokenId) {
    if (!groups.has(symbol)) groups.set(symbol, new Set());
    groups.get(symbol).add(tokenId);
}

export function scoreJyutpingComponents(
    logProbabilities,
    frameCount,
    vocabularySize,
    alignedFrames,
    syllables,
    characters,
    vocabulary,
    characterPronunciations,
    blankId
) {
    if (
        alignedFrames.length !== syllables.length
        || syllables.length !== characters.length
    ) {
        throw new Error('The written target and Jyutping must have the same number of syllables.');
    }
    const pronunciations = pronunciationComponents(characterPronunciations);
    const componentTokenIds = {
        onset: new Map(),
        rime: new Map(),
        tone: new Map()
    };
    for (const [character, tokenId] of Object.entries(vocabulary)) {
        if (tokenId === blankId || tokenId < 0 || tokenId >= vocabularySize) continue;
        for (const reading of pronunciations.get(character) || []) {
            addToGroup(componentTokenIds.onset, reading.onset || '∅', tokenId);
            if (reading.rime) addToGroup(componentTokenIds.rime, reading.rime, tokenId);
            if (reading.tone !== null) {
                addToGroup(componentTokenIds.tone, String(reading.tone), tokenId);
            }
        }
    }

    const posteriorMass = (tokenIds, frames) => {
        if (!tokenIds.size || !frames.length) return 0;
        let total = 0;
        for (const frame of frames) {
            const offset = frame * vocabularySize;
            for (const tokenId of tokenIds) {
                total += Math.exp(logProbabilities[offset + tokenId]);
            }
        }
        return Math.min(1, total / frames.length);
    };
    const mostLikelyComponent = (category, frames) => {
        let bestSymbol = '—';
        let bestMass = Number.NEGATIVE_INFINITY;
        for (const [symbol, tokenIds] of componentTokenIds[category]) {
            const mass = posteriorMass(tokenIds, frames);
            if (mass > bestMass) {
                bestSymbol = symbol;
                bestMass = mass;
            }
        }
        return bestSymbol;
    };

    return syllables.map((reading, index) => {
        const parsed = parseJyutpingSyllables(reading);
        if (parsed.length !== 1 || parsed[0].tone === null) {
            throw new Error('Each Jyutping syllable must include a tone number from 1 to 6.');
        }
        const syllable = parsed[0].syllable;
        const expectedTone = parsed[0].tone;
        const [expectedOnset, expectedRime] = jyutpingComponents(syllable);
        const character = characters[index];
        const targetId = vocabulary[character];
        if (targetId === undefined || targetId === blankId) {
            throw new Error(`The model vocabulary does not contain target character: ${character}`);
        }
        const readingsForCharacter = pronunciations.get(character) || [];
        if (!readingsForCharacter.some(
            candidate => candidate.syllable === syllable && candidate.tone === expectedTone
        )) {
            throw new Error(`${reading} is not a listed Jyutping reading for ${character}.`);
        }

        const syllableIds = new Set();
        const onsetIds = new Set();
        const rimeIds = new Set();
        const toneIds = new Set();
        for (const [candidate, tokenId] of Object.entries(vocabulary)) {
            if (tokenId === blankId || tokenId < 0 || tokenId >= vocabularySize) continue;
            const candidateReadings = pronunciations.get(candidate) || [];
            for (const candidateReading of candidateReadings) {
                if (
                    candidateReading.syllable === syllable
                    && candidateReading.tone === expectedTone
                ) {
                    syllableIds.add(tokenId);
                }
                if (candidateReading.onset === expectedOnset) onsetIds.add(tokenId);
                if (candidateReading.rime === expectedRime) rimeIds.add(tokenId);
            }
            if (
                candidate === character
                || (candidateReadings.length && candidateReadings[0].tone === expectedTone)
            ) {
                toneIds.add(tokenId);
            }
        }
        syllableIds.add(targetId);
        onsetIds.add(targetId);
        if (expectedRime) rimeIds.add(targetId);
        toneIds.add(targetId);
        addToGroup(componentTokenIds.onset, expectedOnset || '∅', targetId);
        if (expectedRime) addToGroup(componentTokenIds.rime, expectedRime, targetId);
        addToGroup(componentTokenIds.tone, String(expectedTone), targetId);

        const frames = alignedFrames[index];
        return {
            symbol: syllable,
            character,
            confidence: posteriorMass(syllableIds, frames),
            onset: {
                symbol: expectedOnset || '∅',
                confidence: posteriorMass(onsetIds, frames),
                heard: mostLikelyComponent('onset', frames)
            },
            rime: expectedRime
                ? {
                    symbol: expectedRime,
                    confidence: posteriorMass(rimeIds, frames),
                    heard: mostLikelyComponent('rime', frames)
                }
                : null,
            tone: {
                symbol: String(expectedTone),
                confidence: posteriorMass(toneIds, frames),
                heard: mostLikelyComponent('tone', frames)
            }
        };
    });
}

function estimatePitch(samples, start, size, sampleRate) {
    if (size < 40) return null;
    let mean = 0;
    for (let index = 0; index < size; index += 1) mean += samples[start + index];
    mean /= size;

    const windowed = new Float64Array(size);
    let squareSum = 0;
    for (let index = 0; index < size; index += 1) {
        const value = samples[start + index] - mean;
        const window = 0.5 * (1 - Math.cos(2 * Math.PI * index / (size - 1)));
        windowed[index] = value * window;
        squareSum += value * value;
    }
    if (Math.sqrt(squareSum / size) < 0.003) return null;

    let autocorrelationZero = 0;
    for (const value of windowed) autocorrelationZero += value * value;
    if (autocorrelationZero <= 0) return null;

    const minimumLag = Math.max(2, Math.floor(sampleRate / 600));
    const maximumLag = Math.min(Math.floor(sampleRate / 70), size - 2);
    const correlation = new Float64Array(maximumLag + 1);
    for (let lag = 0; lag <= maximumLag; lag += 1) {
        let sum = 0;
        for (let index = 0; index < size - lag; index += 1) {
            sum += windowed[index] * windowed[index + lag];
        }
        correlation[lag] = sum / autocorrelationZero;
    }

    let bestLag = -1;
    let bestValue = Number.NEGATIVE_INFINITY;
    for (let lag = minimumLag + 1; lag < maximumLag; lag += 1) {
        if (
            correlation[lag] >= correlation[lag - 1]
            && correlation[lag] >= correlation[lag + 1]
            && correlation[lag] > bestValue
        ) {
            bestLag = lag;
            bestValue = correlation[lag];
        }
    }
    if (bestLag < 0 || bestValue < 0.3) return null;

    const left = correlation[bestLag - 1];
    const center = correlation[bestLag];
    const right = correlation[bestLag + 1];
    const denominator = left - 2 * center + right;
    const offset = denominator ? 0.5 * (left - right) / denominator : 0;
    const refinedLag = bestLag + Math.max(-0.5, Math.min(0.5, offset));
    return sampleRate / refinedLag;
}

export function extractPitchContours(samples, alignedFrames, frameCount, sampleRate) {
    if (frameCount <= 0 || sampleRate <= 0) {
        throw new Error('Pitch extraction requires valid audio frames and sample rate.');
    }
    if (!samples.length) return alignedFrames.map(() => []);

    const frameStep = samples.length / frameCount;
    const windowSize = Math.min(Math.floor(sampleRate * 0.04), samples.length);
    const hopSize = Math.max(1, Math.floor(sampleRate * 0.01));
    const padding = Math.floor(sampleRate * 0.025);
    return alignedFrames.map(frames => {
        if (!frames.length) return [];
        const syllableStart = Math.floor(Math.min(...frames) * frameStep);
        const syllableEnd = Math.floor((Math.max(...frames) + 1) * frameStep);
        let segmentStart = Math.max(0, syllableStart - padding);
        let segmentEnd = Math.min(samples.length, syllableEnd + padding);
        if (segmentEnd - segmentStart < windowSize) {
            const center = Math.floor((syllableStart + syllableEnd) / 2);
            segmentStart = Math.max(0, center - Math.floor(windowSize / 2));
            segmentEnd = Math.min(samples.length, segmentStart + windowSize);
            segmentStart = Math.max(0, segmentEnd - windowSize);
        }

        const lastStart = Math.max(segmentStart, segmentEnd - windowSize);
        const starts = [];
        for (let start = segmentStart; start <= lastStart; start += hopSize) {
            starts.push(start);
        }
        if (!starts.length || starts[starts.length - 1] !== lastStart) {
            starts.push(lastStart);
        }
        const duration = Math.max(1, segmentEnd - segmentStart);
        return starts.map(start => ({
            time: Math.min(
                1,
                Math.max(0, (start + windowSize / 2 - segmentStart) / duration)
            ),
            hz: estimatePitch(samples, start, windowSize, sampleRate)
        }));
    });
}

export function audioClipBounds(
    alignedFrames,
    frameCount,
    sampleCount,
    sampleRate,
    paddingMs = 40
) {
    if (
        !alignedFrames.length
        || frameCount <= 0
        || sampleCount <= 0
        || sampleRate <= 0
        || paddingMs < 0
        || alignedFrames.some(frame => (
            !Number.isInteger(frame) || frame < 0 || frame >= frameCount
        ))
    ) {
        throw new Error('Audio clip bounds require valid aligned frames and audio.');
    }
    const frameStep = sampleCount / frameCount;
    const paddingSamples = Math.floor(sampleRate * paddingMs / 1_000);
    const startSample = Math.max(
        0,
        Math.floor(Math.min(...alignedFrames) * frameStep) - paddingSamples
    );
    const endSample = Math.min(
        sampleCount,
        Math.ceil((Math.max(...alignedFrames) + 1) * frameStep) + paddingSamples
    );
    return [
        Math.round(startSample / sampleRate * 1_000) / 1_000,
        Math.round(endSample / sampleRate * 1_000) / 1_000
    ];
}

export function analyzeLogits({
    logits,
    dimensions,
    audio,
    expectedText,
    expectedJyutping,
    vocabulary,
    tokenizer,
    characterPronunciations,
    sampleRate = 16_000
}) {
    const [batchSize, frameCount, vocabularySize] = dimensions;
    if (batchSize !== 1) throw new Error('Only one recording can be analyzed at a time.');
    if (
        tokenizer.vocabularySize !== undefined
        && tokenizer.vocabularySize !== vocabularySize
    ) {
        throw new Error('The model output does not match the tokenizer vocabulary.');
    }
    const parsed = parseJyutpingSyllables(expectedJyutping);
    if (parsed.some(item => item.tone === null)) {
        throw new Error('Each Jyutping syllable must include a tone number from 1 to 6.');
    }
    const syllables = parsed.map(item => item.syllable);
    const characters = targetHanCharacters(expectedText);
    if (characters.length !== syllables.length) {
        throw new Error('The written target and Jyutping must have the same number of syllables.');
    }
    const syllablesWithTones = parsed.map(item => `${item.syllable}${item.tone}`);
    const blankId = tokenizer.blankTokenId;
    if (characters.some(character => (
        vocabulary[character] === undefined || vocabulary[character] === blankId
    ))) {
        throw new Error('The written target contains a character unknown to this model.');
    }

    const logProbabilities = logSoftmax(logits, frameCount, vocabularySize);
    const recognizedText = decodeCtc(
        logits,
        frameCount,
        vocabulary,
        blankId,
        vocabularySize,
        tokenizer
    );
    const recognizedCharacters = targetHanCharacters(recognizedText)
        .filter(character => (
            vocabulary[character] !== undefined
            && vocabulary[character] !== blankId
        ));
    const recognizedTokenIds = recognizedCharacters.map(character => vocabulary[character]);
    const recognizedFrames = recognizedTokenIds.length
        ? ctcForcedAlignmentFrames(
            logProbabilities,
            frameCount,
            vocabularySize,
            recognizedTokenIds,
            blankId
        )
        : [];
    const alignment = alignExpectedToRecognized(
        characters,
        syllables,
        recognizedCharacters,
        characterPronunciations
    );
    const matchedPairs = alignment.filter(([expectedIndex, recognizedIndex]) => (
        expectedIndex !== null && recognizedIndex !== null
    ));
    const alignedFrames = matchedPairs.map(([, recognizedIndex]) => (
        recognizedFrames[recognizedIndex]
    ));
    const matchedScores = matchedPairs.length
        ? scoreJyutpingComponents(
            logProbabilities,
            frameCount,
            vocabularySize,
            alignedFrames,
            matchedPairs.map(([expectedIndex]) => syllablesWithTones[expectedIndex]),
            matchedPairs.map(([expectedIndex]) => characters[expectedIndex]),
            vocabulary,
            characterPronunciations,
            blankId
        )
        : [];
    const pitchContours = extractPitchContours(
        audio,
        alignedFrames,
        frameCount,
        sampleRate
    );
    const scoresByTarget = new Map();
    matchedPairs.forEach(([expectedIndex, recognizedIndex], index) => {
        const [audioStart, audioEnd] = audioClipBounds(
            recognizedFrames[recognizedIndex],
            frameCount,
            audio.length,
            sampleRate
        );
        scoresByTarget.set(expectedIndex, {
            score: matchedScores[index],
            pitch: pitchContours[index],
            audioStart,
            audioEnd
        });
    });

    const results = characters.map((character, index) => {
        const aligned = scoresByTarget.get(index);
        if (aligned) {
            const item = aligned.score;
            const percentage = value => Math.round(value * 1000) / 10;
            return {
                character: item.character,
                syllable: item.symbol,
                confidence: percentage(item.confidence),
                onset: {
                    symbol: item.onset.symbol,
                    heard: item.onset.heard,
                    confidence: percentage(item.onset.confidence)
                },
                rime: item.rime
                    ? {
                        symbol: item.rime.symbol,
                        heard: item.rime.heard,
                        confidence: percentage(item.rime.confidence)
                    }
                    : null,
                tone: {
                    symbol: item.tone.symbol,
                    heard: item.tone.heard,
                    confidence: percentage(item.tone.confidence)
                },
                pitch: aligned.pitch.map(({ time, hz }) => ({
                    time: Math.round(time * 1_000) / 1_000,
                    hz: hz === null ? null : Math.round(hz * 10) / 10
                })),
                audioStart: aligned.audioStart,
                audioEnd: aligned.audioEnd,
                missing: false
            };
        }

        const [onset, rime] = jyutpingComponents(syllables[index]);
        return {
            character,
            syllable: syllables[index],
            confidence: 0,
            onset: { symbol: onset || '∅', heard: '—', confidence: 0 },
            rime: rime ? { symbol: rime, heard: '—', confidence: 0 } : null,
            tone: {
                symbol: String(parsed[index].tone),
                heard: '—',
                confidence: 0
            },
            pitch: [],
            missing: true
        };
    });
    const missingCharacters = results
        .filter(item => item.missing)
        .map(item => item.character);

    return {
        model: 'ctl/wav2vec2-large-xlsr-cantonese (4-bit browser model)',
        scoreType: 'ctc-jyutping-tone-component-posterior',
        recognizedText,
        toneScored: true,
        coverage: {
            spoken: matchedPairs.length,
            total: characters.length,
            missingCharacters
        },
        syllables: results
    };
}
