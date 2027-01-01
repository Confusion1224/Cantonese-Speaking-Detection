function readAscii(view, offset, length) {
    let result = '';
    for (let index = 0; index < length; index += 1) {
        result += String.fromCharCode(view.getUint8(offset + index));
    }
    return result;
}

async function decodePcmWav(blob) {
    const buffer = await blob.arrayBuffer();
    const view = new DataView(buffer);
    if (
        buffer.byteLength < 44
        || readAscii(view, 0, 4) !== 'RIFF'
        || readAscii(view, 8, 4) !== 'WAVE'
    ) {
        throw new Error('無法讀取錄音 WAV 樣本。');
    }

    let format;
    let channels;
    let sampleRate;
    let bitsPerSample;
    let audioStart = -1;
    let audioLength = 0;
    for (let offset = 12; offset + 8 <= view.byteLength;) {
        const name = readAscii(view, offset, 4);
        const chunkLength = view.getUint32(offset + 4, true);
        const dataOffset = offset + 8;
        if (dataOffset + chunkLength > view.byteLength) {
            throw new Error('錄音 WAV 檔案內容不完整。');
        }
        if (name === 'fmt ' && chunkLength >= 16) {
            format = view.getUint16(dataOffset, true);
            channels = view.getUint16(dataOffset + 2, true);
            sampleRate = view.getUint32(dataOffset + 4, true);
            bitsPerSample = view.getUint16(dataOffset + 14, true);
        } else if (name === 'data') {
            audioStart = dataOffset;
            audioLength = chunkLength;
        }
        offset = dataOffset + chunkLength + (chunkLength % 2);
    }

    if (
        format !== 1
        || channels !== 1
        || sampleRate !== 16_000
        || bitsPerSample !== 16
        || audioStart < 0
        || audioLength % 2
    ) {
        throw new Error('錄音格式不符，請停止後重新錄音。');
    }
    const samples = new Float32Array(audioLength / 2);
    for (let index = 0; index < samples.length; index += 1) {
        samples[index] = view.getInt16(audioStart + index * 2, true) / 32_768;
    }
    return samples;
}

export function createBrowserClient() {
    const worker = new Worker(
        new URL('./browser-worker.mjs', import.meta.url),
        { type: 'module', name: 'cantonese-pronunciation-analysis' }
    );
    const requests = new Map();
    let nextRequestId = 0;

    worker.addEventListener('message', event => {
        const message = event.data;
        const request = requests.get(message.requestId);
        if (!request) return;
        if (message.type === 'progress') {
            request.onProgress?.(message.text);
            return;
        }
        requests.delete(message.requestId);
        if (message.type === 'result') {
            request.resolve(message.result);
        } else {
            request.reject(new Error(message.error || '瀏覽器分析失敗。'));
        }
    });

    worker.addEventListener('error', event => {
        const error = new Error(event.message || '瀏覽器分析工作程序無法啟動。');
        requests.forEach(request => request.reject(error));
        requests.clear();
    });

    return {
        staticMode: true,
        available: true,
        async score(wavBlob, expectedText, expectedJyutping, onProgress) {
            const samples = await decodePcmWav(wavBlob);
            if (samples.length < 6_400) {
                throw new Error('錄音太短，請至少錄製 0.4 秒。');
            }
            if (samples.length > 480_000) {
                throw new Error('錄音超過 30 秒，請縮短後重試。');
            }
            const requestId = ++nextRequestId;
            return new Promise((resolve, reject) => {
                requests.set(requestId, { resolve, reject, onProgress });
                try {
                    worker.postMessage({
                        type: 'score',
                        requestId,
                        audio: samples.buffer,
                        expectedText,
                        expectedJyutping
                    }, [samples.buffer]);
                } catch (error) {
                    requests.delete(requestId);
                    reject(error);
                }
            });
        }
    };
}
