import { getJyutpingCandidates } from './node_modules/to-jyutping/dist/index.mjs';
import { analyzeLogits } from './browser_scoring.mjs';

const MODEL_ROOT = new URL('./model/', import.meta.url);
const RUNTIME_ROOT = new URL('./node_modules/onnxruntime-web/dist/', import.meta.url);
let sessionPromise;
let modelMetadataPromise;

function sendProgress(requestId, text) {
    self.postMessage({ type: 'progress', requestId, text });
}

async function fetchJson(url, description) {
    const response = await fetch(url, { cache: 'force-cache' });
    if (!response.ok) {
        throw new Error(`無法載入${description}（HTTP ${response.status}）。`);
    }
    return response.json();
}

async function loadMetadata() {
    if (!modelMetadataPromise) {
        modelMetadataPromise = Promise.all([
            fetchJson(new URL('manifest.json', MODEL_ROOT), '語音模型清單'),
            fetchJson(new URL('tokenizer.json', MODEL_ROOT), '語音模型字典')
        ])
            .then(([manifest, tokenizer]) => ({ manifest, tokenizer }))
            .catch(error => {
                modelMetadataPromise = null;
                throw error;
            });
    }
    return modelMetadataPromise;
}

async function sha256(buffer) {
    if (!globalThis.crypto?.subtle) {
        throw new Error('這個瀏覽器無法驗證模型檔案，請使用最新版 Chrome 或 Safari。');
    }
    const digest = await crypto.subtle.digest('SHA-256', buffer);
    return Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
}

async function downloadModel(requestId, manifest) {
    if (
        !Number.isSafeInteger(manifest.sizeBytes)
        || manifest.sizeBytes <= 0
        || !Array.isArray(manifest.parts)
        || !manifest.parts.length
    ) {
        throw new Error('語音模型清單格式無效。');
    }
    let expectedOffset = 0;
    for (const part of manifest.parts) {
        if (
            !part
            || typeof part.file !== 'string'
            || !/^part-\d{3}\.bin$/.test(part.file)
            || !Number.isSafeInteger(part.offset)
            || part.offset !== expectedOffset
            || !Number.isSafeInteger(part.sizeBytes)
            || part.sizeBytes <= 0
            || !/^[a-f0-9]{64}$/.test(part.sha256)
        ) {
            throw new Error('語音模型清單格式無效。');
        }
        expectedOffset += part.sizeBytes;
    }
    if (expectedOffset !== manifest.sizeBytes) {
        throw new Error('語音模型清單的檔案大小不一致。');
    }
    const modelBytes = new Uint8Array(manifest.sizeBytes);
    let loadedBytes = 0;
    let nextPartIndex = 0;
    const downloadPart = async () => {
        while (nextPartIndex < manifest.parts.length) {
            const part = manifest.parts[nextPartIndex];
            nextPartIndex += 1;
            const response = await fetch(
                new URL(part.file, MODEL_ROOT),
                { cache: 'force-cache' }
            );
            if (!response.ok) {
                throw new Error(`無法下載語音模型分片 ${part.file}（HTTP ${response.status}）。`);
            }
            const buffer = await response.arrayBuffer();
            if (buffer.byteLength !== part.sizeBytes) {
                throw new Error(`語音模型分片 ${part.file} 大小不符，請重新整理後重試。`);
            }
            if (await sha256(buffer) !== part.sha256) {
                throw new Error(`語音模型分片 ${part.file} 完整性驗證失敗。`);
            }
            modelBytes.set(new Uint8Array(buffer), part.offset);
            loadedBytes += buffer.byteLength;
            const percentage = Math.floor(loadedBytes / manifest.sizeBytes * 100);
            sendProgress(requestId, `正在下載語音模型… ${percentage}%`);
        }
    };
    await Promise.all(
        Array.from({ length: Math.min(3, manifest.parts.length) }, downloadPart)
    );
    if (loadedBytes !== manifest.sizeBytes) {
        throw new Error('語音模型下載未完成，請重新整理後重試。');
    }
    return modelBytes.buffer;
}

async function createSession(requestId, manifest) {
    const model = await downloadModel(requestId, manifest);
    let webgpuError = null;
    if (globalThis.navigator?.gpu) {
        try {
            sendProgress(requestId, '正在啟動 WebGPU 語音模型…');
            const ort = await import(
                './node_modules/onnxruntime-web/dist/ort.webgpu.min.mjs'
            );
            ort.env.wasm.wasmPaths = RUNTIME_ROOT.href;
            const inferenceSession = await ort.InferenceSession.create(model.slice(0), {
                executionProviders: ['webgpu']
            });
            return { ort, inferenceSession, backend: 'WebGPU' };
        } catch (error) {
            webgpuError = error;
            sendProgress(requestId, 'WebGPU 不可用，正在切換至相容模式…');
        }
    }

    try {
        sendProgress(requestId, '正在啟動 WASM 語音模型…');
        const ort = await import('./node_modules/onnxruntime-web/dist/ort.wasm.min.mjs');
        ort.env.wasm.wasmPaths = RUNTIME_ROOT.href;
        ort.env.wasm.numThreads = 1;
        const inferenceSession = await ort.InferenceSession.create(model, {
            executionProviders: ['wasm']
        });
        return { ort, inferenceSession, backend: 'WASM' };
    } catch (error) {
        const webgpuMessage = webgpuError
            ? ` WebGPU：${webgpuError.message}`
            : '';
        throw new Error(`無法啟動瀏覽器語音模型。${webgpuMessage} WASM：${error.message}`);
    }
}

async function getSession(requestId, manifest) {
    if (!sessionPromise) {
        sessionPromise = createSession(requestId, manifest).catch(error => {
            sessionPromise = null;
            throw error;
        });
    }
    return sessionPromise;
}

function normalizeAudio(samples) {
    let mean = 0;
    for (const sample of samples) mean += sample;
    mean /= samples.length;
    let variance = 0;
    for (const sample of samples) variance += (sample - mean) ** 2;
    variance /= samples.length;
    const scale = Math.sqrt(variance + 1e-7);
    return Float32Array.from(samples, sample => (sample - mean) / scale);
}

function getCharacterPronunciations(vocabulary) {
    return Object.fromEntries(Object.keys(vocabulary).map(character => {
        const candidates = getJyutpingCandidates(character);
        const readings = candidates.find(([candidate]) => candidate === character)?.[1] || [];
        return [character, readings];
    }));
}

async function score(message) {
    const { requestId, expectedText, expectedJyutping } = message;
    try {
        sendProgress(requestId, '正在讀取模型資訊…');
        const { manifest, tokenizer } = await loadMetadata();
        const { ort, inferenceSession, backend } = await getSession(requestId, manifest);
        const audio = new Float32Array(message.audio);
        sendProgress(requestId, `正在以 ${backend} 分析錄音…`);
        const output = await inferenceSession.run({
            audio: new ort.Tensor(
                'float32',
                normalizeAudio(audio),
                [1, audio.length]
            )
        });
        const logits = output.logits;
        const result = analyzeLogits({
            logits: logits.data,
            dimensions: logits.dims,
            audio,
            expectedText,
            expectedJyutping,
            vocabulary: tokenizer.vocabulary,
            tokenizer,
            characterPronunciations: getCharacterPronunciations(tokenizer.vocabulary)
        });
        result.backend = backend;
        self.postMessage({ type: 'result', requestId, result });
    } catch (error) {
        self.postMessage({
            type: 'error',
            requestId,
            error: error.message || '瀏覽器分析失敗。'
        });
    }
}

self.addEventListener('message', event => {
    if (event.data?.type === 'score') void score(event.data);
});
