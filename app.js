const SAMPLE_RATE = 16000;
const MAX_RECORDING_MS = 15000;
const RUN_DATABASE = 'cantonese-pronunciation-lab';
const RUN_STORE = 'runs';
const CUSTOM_EXAMPLES_KEY = 'cantonese-pronunciation-lab-custom-examples';

const examples = [
    {
        category: '單字',
        type: '單字',
        entries: [
            { text: '花' },
            { text: '水' },
            { text: '食' },
            { text: '五' }
        ]
    },
    {
        category: '短語',
        type: '短語',
        entries: [
            { text: '你好呀' },
            { text: '香港人' },
            { text: '唔該' },
            { text: '飲茶' }
        ]
    },
    {
        category: '句子',
        type: '句子',
        entries: [
            { text: '今日天氣好好呀。' },
            { text: '好耐冇見。' },
            { text: '我要食雪糕！' },
            { text: '去邊度玩呀？' }
        ]
    }
];

const examplesList = document.getElementById('examplesList');
const toggleCustomExample = document.getElementById('toggleCustomExample');
const customExampleForm = document.getElementById('customExampleForm');
const customExampleText = document.getElementById('customExampleText');
const customExampleJyutping = document.getElementById('customExampleJyutping');
const customExampleStatus = document.getElementById('customExampleStatus');
const saveCustomExampleButton = document.getElementById('saveCustomExample');
const cancelCustomExampleButton = document.getElementById('cancelCustomExample');
const syllablePreview = document.getElementById('syllablePreview');
const recordButton = document.getElementById('recordButton');
const stopButton = document.getElementById('stopButton');
const recordTimer = document.getElementById('recordTimer');
const statusText = document.getElementById('status');
const modelStatus = document.getElementById('modelStatus');
const playback = document.getElementById('playback');
const replayRecordingButton = document.getElementById('replayRecordingButton');
const playbackStatus = document.getElementById('playbackStatus');
const recognizedText = document.getElementById('recognizedText');
const resultScore = document.getElementById('resultScore');
const resultCoverage = document.getElementById('resultCoverage');
const missingCharactersNote = document.getElementById('missingCharacters');
const analysisDetailGrid = document.getElementById('analysisDetailGrid');
const analysisDataNote = document.getElementById('analysisDataNote');
const practicePage = document.getElementById('practicePage');
const resultsPage = document.getElementById('resultsPage');
const resultsHeading = document.getElementById('resultsHeading');
const returnFromResults = document.getElementById('returnFromResults');
const resultSquares = document.getElementById('resultSquares');
const selectedSyllableHeading = document.getElementById('selectedSyllableHeading');
const runsPage = document.getElementById('runsPage');
const historyList = document.getElementById('historyList');
const historyStatus = document.getElementById('historyStatus');
const runCount = document.getElementById('runCount');
const clearAllRunsButton = document.getElementById('clearAllRuns');
const navigationLinks = [...document.querySelectorAll('.nav-link')];

let mediaRecorder = null;
let mediaStream = null;
let recordingChunks = [];
let recordingStartedAt = 0;
let recordingTimer = null;
let stopTimer = null;
let playbackUrl = null;
let playbackStopTimer = null;
let playbackStopHandler = null;
let suggestionRevision = 0;
let databasePromise = null;
let targetText = '好耐冇見。';
let targetJyutping = 'hou2 noi6 mou5 gin3';
let isJyutpingLoading = false;
let customExamples = [];
let customStorageError = '';
let customSuggestionTimer = null;
let customSuggestionRevision = 0;
let isCustomJyutpingLoading = false;
let isRecordingLocked = false;
let resultsReturnPage = '#practice';
let historyScrollPosition = null;
let historyOpenRunId = null;

function setStatus(message, isError = false) {
    statusText.textContent = message;
    statusText.classList.toggle('is-error', isError);
}

function stopAudioPlayback() {
    if (playbackStopTimer !== null) {
        window.clearTimeout(playbackStopTimer);
        playbackStopTimer = null;
    }
    if (playbackStopHandler) {
        playback.removeEventListener('timeupdate', playbackStopHandler);
        playback.removeEventListener('ended', playbackStopHandler);
        playbackStopHandler = null;
    }
    playback.pause();
}

async function waitForPlaybackMetadata() {
    if (playback.readyState >= 1) return;
    await new Promise((resolve, reject) => {
        const cleanup = () => {
            playback.removeEventListener('loadedmetadata', handleLoaded);
            playback.removeEventListener('error', handleError);
        };
        const handleLoaded = () => {
            cleanup();
            resolve();
        };
        const handleError = () => {
            cleanup();
            reject(new Error('錄音檔無法載入。'));
        };
        playback.addEventListener('loadedmetadata', handleLoaded, { once: true });
        playback.addEventListener('error', handleError, { once: true });
        if (playback.readyState >= 1) {
            handleLoaded();
        } else {
            playback.load();
        }
    });
}

async function playAudioRange(startSeconds, endSeconds = null) {
    if (!playbackUrl) throw new Error('這段錄音目前無法重播。');
    if (
        !Number.isFinite(startSeconds)
        || startSeconds < 0
        || (
            endSeconds !== null
            && (!Number.isFinite(endSeconds) || endSeconds <= startSeconds)
        )
    ) {
        throw new Error('錄音片段的位置無效，請重新錄音。');
    }

    stopAudioPlayback();
    playbackStatus.hidden = true;
    playbackStatus.textContent = '';
    await waitForPlaybackMetadata();
    if (!Number.isFinite(playback.duration)) {
        throw new Error('無法讀取錄音長度。');
    }
    const start = Math.min(startSeconds, playback.duration);
    const end = endSeconds === null
        ? null
        : Math.min(endSeconds, playback.duration);
    if (end !== null && end <= start) {
        throw new Error('這個字的錄音片段無法播放。');
    }

    playback.currentTime = start;
    if (end !== null) {
        playbackStopHandler = () => {
            if (playback.currentTime >= end) stopAudioPlayback();
        };
        playback.addEventListener('timeupdate', playbackStopHandler);
        playback.addEventListener('ended', playbackStopHandler);
    }
    try {
        await playback.play();
        if (end !== null && !playback.paused) {
            playbackStopTimer = window.setTimeout(
                stopAudioPlayback,
                Math.max(0, (end - playback.currentTime) / playback.playbackRate * 1_000)
            );
        }
    } catch (error) {
        stopAudioPlayback();
        throw error;
    }
}

function showPlaybackError(error) {
    console.error('Audio playback failed:', error);
    playbackStatus.textContent = error instanceof Error
        ? error.message
        : '無法播放錄音。';
    playbackStatus.hidden = false;
}

function loadCustomExamples() {
    try {
        const saved = localStorage.getItem(CUSTOM_EXAMPLES_KEY);
        if (!saved) return [];
        const parsed = JSON.parse(saved);
        if (!Array.isArray(parsed)) {
            throw new Error('儲存的自選例子格式不正確。');
        }
        return parsed.map(entry => {
            if (
                !entry
                || typeof entry.text !== 'string'
                || typeof entry.jyutping !== 'string'
                || !entry.text.trim()
                || !entry.jyutping.trim()
            ) {
                throw new Error('自選例子資料不完整。');
            }
            return { text: entry.text.trim(), jyutping: entry.jyutping.trim() };
        });
    } catch (error) {
        console.error('Could not load saved custom examples:', error);
        customStorageError = '未能讀取已儲存的自選例子，請檢查瀏覽器本機儲存空間。';
        return [];
    }
}

function persistCustomExamples() {
    try {
        localStorage.setItem(CUSTOM_EXAMPLES_KEY, JSON.stringify(customExamples));
        return true;
    } catch (error) {
        console.error('Could not save custom examples:', error);
        customExampleStatus.textContent = '儲存失敗，請檢查瀏覽器本機儲存空間後重試。';
        customExampleStatus.classList.add('is-error');
        setStatus('儲存自選例子失敗，請檢查瀏覽器本機儲存空間。', true);
        return false;
    }
}

async function readJsonResponse(response, action) {
    const contentType = response.headers.get('content-type') || '';
    if (!contentType.toLowerCase().includes('application/json')) {
        throw new Error(
            `${action}收到非 JSON 回應（HTTP ${response.status}）。` +
            '請在專案資料夾執行 npm start，並使用 http://127.0.0.1:8765 開啟網站。'
        );
    }
    try {
        return await response.json();
    } catch (error) {
        if (error instanceof SyntaxError) {
            throw new Error(`${action}收到格式錯誤的 JSON，請重新啟動本機服務後重試。`, {
                cause: error
            });
        }
        throw error;
    }
}

function stopTracks() {
    if (!mediaStream) return;
    mediaStream.getTracks().forEach(track => track.stop());
    mediaStream = null;
}

function isHan(character) {
    return /^\p{Script=Han}$/u.test(character);
}

function getExampleGroups() {
    return [
        ...examples,
        { category: '我的', type: '我的', entries: customExamples }
    ];
}

function renderExamples() {
    examplesList.replaceChildren();
    getExampleGroups().forEach(group => {
        if (group.type === '我的' && !group.entries.length) return;

        const section = document.createElement('section');
        section.className = 'example-group';

        const heading = document.createElement('h3');
        heading.textContent = group.category;
        section.appendChild(heading);

        const list = document.createElement('div');
        list.className = 'example-list';
        group.entries.forEach(entry => {
            const button = document.createElement('button');
            button.type = 'button';
            button.className = 'example-button';
            button.dataset.exampleText = entry.text;
            button.dataset.exampleJyutping = entry.jyutping || '';

            const text = document.createElement('span');
            text.className = 'example-text';
            text.textContent = entry.text;
            button.appendChild(text);
            button.addEventListener('click', () => {
                selectExample(entry);
            });
            if (group.type === '我的') {
                const item = document.createElement('div');
                item.className = 'custom-example-item';
                const deleteButton = document.createElement('button');
                deleteButton.type = 'button';
                deleteButton.className = 'custom-example-delete';
                deleteButton.setAttribute('aria-label', `刪除「${entry.text}」`);
                deleteButton.title = '刪除例子';
                deleteButton.appendChild(createTrashIcon());
                deleteButton.addEventListener('click', () => {
                    deleteCustomExample(entry);
                });
                item.append(button, deleteButton);
                list.appendChild(item);
            } else {
                list.appendChild(button);
            }
        });
        section.appendChild(list);
        examplesList.appendChild(section);
    });
    updateActiveExample();
}

function updateActiveExample() {
    const currentText = targetText.trim();
    examplesList.querySelectorAll('.example-button').forEach(button => {
        const sameText = button.dataset.exampleText === currentText;
        const sameJyutping = !button.dataset.exampleJyutping
            || button.dataset.exampleJyutping === targetJyutping;
        const isActive = sameText && sameJyutping;
        button.classList.toggle('is-active', isActive);
        button.setAttribute('aria-pressed', String(isActive));
    });
}

function selectExample(entry) {
    targetText = entry.text;
    if (!entry.jyutping) {
        handleTargetChange();
        return;
    }

    suggestionRevision += 1;
    targetJyutping = entry.jyutping;
    isJyutpingLoading = false;
    updateActiveExample();
    renderSyllablePreview();
    updateRecordAvailability();
    setStatus('已選取自選例子，可以開始錄音。');
}

function renderSyllablePreview() {
    const characters = [...targetText].filter(isHan);
    const readings = targetJyutping.trim().split(/\s+/).filter(Boolean);
    syllablePreview.replaceChildren();

    characters.forEach((character, index) => {
        const item = document.createElement('li');
        item.className = 'preview-syllable';
        const reading = document.createElement('span');
        reading.className = 'preview-jyutping';
        reading.textContent = readings[index] || '—';
        const characterLabel = document.createElement('span');
        characterLabel.className = 'preview-character';
        characterLabel.textContent = character;
        const box = document.createElement('span');
        box.className = 'preview-box';
        box.appendChild(characterLabel);
        item.append(reading, box);
        syllablePreview.appendChild(item);
    });

}

async function requestJyutping(revision) {
    const text = targetText.trim();
    if (!text) {
        targetJyutping = '';
        isJyutpingLoading = false;
        renderSyllablePreview();
        updateRecordAvailability();
        return;
    }
    try {
        const suggestion = await getJyutpingSuggestion(text);
        if (revision !== suggestionRevision) return;
        targetJyutping = suggestion.jyutping;
        isJyutpingLoading = false;
        const unresolved = Array.isArray(suggestion.unresolvedCharacters)
            ? [...new Set(suggestion.unresolvedCharacters)]
            : [];
        if (unresolved.length) {
            targetJyutping = '';
            renderSyllablePreview();
            updateRecordAvailability();
            setStatus(`未能產生「${unresolved.join('、')}」的粵拼，請改選其他例子。`, true);
            return;
        }
        renderSyllablePreview();
        updateRecordAvailability();
        const targetError = validateTarget();
        setStatus(targetError || '粵拼已準備好，可以開始錄音。', Boolean(targetError));
    } catch (error) {
        if (revision !== suggestionRevision) return;
        targetJyutping = '';
        isJyutpingLoading = false;
        renderSyllablePreview();
        updateRecordAvailability();
        setStatus(error.message || '無法載入例句粵拼，請重試或改選其他例子。', true);
    }
}

function suggestJyutpingInBrowser(text) {
    const readingsForText = globalThis.ToJyutping?.getJyutpingList;
    if (typeof readingsForText !== 'function') return null;

    const syllables = [];
    const unresolvedCharacters = [];
    for (const [character, reading] of readingsForText(text)) {
        if (reading) {
            syllables.push(reading);
        } else if (isHan(character)) {
            unresolvedCharacters.push(character);
        }
    }
    return {
        jyutping: syllables.join(' '),
        unresolvedCharacters
    };
}

async function getJyutpingSuggestion(text) {
    const localSuggestion = suggestJyutpingInBrowser(text);
    if (localSuggestion) return localSuggestion;
    if (globalThis.CantoneseBrowserClient?.staticMode) {
        return {
            jyutping: '',
            unresolvedCharacters: [...text].filter(isHan)
        };
    }

    const response = await fetch('/api/jyutping', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ text })
    });
    const suggestion = await readJsonResponse(response, '粵拼建議');
    if (!response.ok) {
        throw new Error(suggestion.error || '無法自動填入粵拼。');
    }
    return suggestion;
}

function handleTargetChange() {
    suggestionRevision += 1;
    const revision = suggestionRevision;
    targetJyutping = '';
    isJyutpingLoading = true;
    updateActiveExample();
    renderSyllablePreview();
    recordButton.disabled = true;
    setStatus('正在準備例句粵拼…');
    void requestJyutping(revision);
}

function validateTarget() {
    const expectedText = targetText.trim();
    const expectedJyutping = targetJyutping.trim();
    const characters = [...expectedText].filter(isHan);
    const syllables = expectedJyutping.split(/\s+/).filter(Boolean);
    if (isJyutpingLoading) return '正在準備例句粵拼，請稍候。';
    if (!characters.length) return '請選擇練習例子。';
    if (characters.length !== syllables.length) {
        return '中文字和粵拼音節數量不一致，請先修正。';
    }
    if (syllables.some(syllable => !/^[a-z]+[1-6]$/i.test(syllable))) {
        return '每個粵拼音節都需要附上 1 至 6 的聲調數字。';
    }
    return '';
}

function updateRecordAvailability() {
    recordButton.disabled = isJyutpingLoading || Boolean(validateTarget());
}

function validateCustomExample() {
    const text = customExampleText.value.trim();
    const characters = [...text].filter(isHan);
    const readings = customExampleJyutping.value.trim().split(/\s+/).filter(Boolean);
    if (!text) return '請輸入中文字。';
    if (!characters.length) return '練習內容需要包含中文字。';
    if (isCustomJyutpingLoading) return '正在產生粵拼，請稍候。';
    if (characters.length !== readings.length) {
        return `目前有 ${characters.length} 個中文字、${readings.length} 個粵拼音節，請檢查粵拼。`;
    }
    if (readings.some(reading => !/^[a-z]+[1-6]$/i.test(reading))) {
        return '每個粵拼音節都需要附上 1 至 6 的聲調數字。';
    }
    return '';
}

function updateCustomSaveButton() {
    saveCustomExampleButton.disabled =
        isRecordingLocked || Boolean(validateCustomExample());
}

async function suggestCustomJyutping(revision) {
    const text = customExampleText.value.trim();
    try {
        const suggestion = await getJyutpingSuggestion(text);
        if (revision !== customSuggestionRevision) return;
        customExampleJyutping.value = suggestion.jyutping || '';
        isCustomJyutpingLoading = false;
        const unresolved = Array.isArray(suggestion.unresolvedCharacters)
            ? [...new Set(suggestion.unresolvedCharacters)]
            : [];
        customExampleStatus.textContent = unresolved.length
            ? `未能辨識「${unresolved.join('、')}」的粵拼，請補上或修改後再儲存。`
            : '已自動填入粵拼，你可以再修改。';
        customExampleStatus.classList.toggle('is-error', unresolved.length > 0);
        updateCustomSaveButton();
    } catch (error) {
        if (revision !== customSuggestionRevision) return;
        isCustomJyutpingLoading = false;
        customExampleStatus.textContent =
            error.message || '自動填入粵拼失敗，請手動輸入。';
        customExampleStatus.classList.add('is-error');
        updateCustomSaveButton();
    }
}

function handleCustomTextInput() {
    customSuggestionRevision += 1;
    const revision = customSuggestionRevision;
    clearTimeout(customSuggestionTimer);
    customExampleJyutping.value = '';
    customExampleStatus.classList.remove('is-error');

    const text = customExampleText.value.trim();
    if (!text) {
        isCustomJyutpingLoading = false;
        customExampleStatus.textContent = '';
        updateCustomSaveButton();
        return;
    }

    isCustomJyutpingLoading = true;
    customExampleStatus.textContent = '正在產生粵拼…';
    updateCustomSaveButton();
    customSuggestionTimer = window.setTimeout(() => {
        void suggestCustomJyutping(revision);
    }, 300);
}

function handleCustomJyutpingInput() {
    customSuggestionRevision += 1;
    clearTimeout(customSuggestionTimer);
    isCustomJyutpingLoading = false;
    const validationError = validateCustomExample();
    customExampleStatus.classList.toggle('is-error', Boolean(validationError));
    customExampleStatus.textContent = validationError || '已手動修改粵拼。';
    updateCustomSaveButton();
}

function setCustomExampleFormOpen(isOpen) {
    customExampleForm.hidden = !isOpen;
    toggleCustomExample.setAttribute('aria-expanded', String(isOpen));
    if (isOpen) {
        customExampleStatus.textContent = customStorageError;
        customExampleStatus.classList.toggle('is-error', Boolean(customStorageError));
        customExampleText.focus();
        return;
    }

    customSuggestionRevision += 1;
    clearTimeout(customSuggestionTimer);
    isCustomJyutpingLoading = false;
    customExampleForm.reset();
    customExampleStatus.textContent = '';
    customExampleStatus.classList.remove('is-error');
    updateCustomSaveButton();
    toggleCustomExample.focus();
}

function saveCustomExample(event) {
    event.preventDefault();
    const validationError = validateCustomExample();
    if (validationError) {
        customExampleStatus.textContent = validationError;
        customExampleStatus.classList.add('is-error');
        return;
    }

    const entry = {
        text: customExampleText.value.trim(),
        jyutping: customExampleJyutping.value.trim()
    };
    if (getExampleGroups().some(group =>
        group.entries.some(saved => saved.text === entry.text)
    )) {
        customExampleStatus.textContent = '例子清單已有相同中文字，請直接選取該例子。';
        customExampleStatus.classList.add('is-error');
        return;
    }

    customExamples.push(entry);
    if (!persistCustomExamples()) {
        customExamples.pop();
        return;
    }

    customStorageError = '';
    renderExamples();
    selectExample(entry);
    setCustomExampleFormOpen(false);
    setStatus('已儲存並選取自選例子，可以開始錄音。');
}

function deleteCustomExample(entry) {
    const index = customExamples.indexOf(entry);
    if (index < 0) return;
    const wasSelected = targetText === entry.text && targetJyutping === entry.jyutping;
    const [removed] = customExamples.splice(index, 1);
    if (!persistCustomExamples()) {
        customExamples.splice(index, 0, removed);
        renderExamples();
        return;
    }

    customStorageError = '';
    renderExamples();
    if (wasSelected) {
        selectExample(examples[0].entries[0]);
        setStatus('已刪除自選例子，現正切回預設例句。');
    } else {
        setStatus('已刪除自選例子。');
    }
}

function updateTimer() {
    const elapsed = Math.min(MAX_RECORDING_MS, performance.now() - recordingStartedAt);
    recordTimer.textContent = `${(elapsed / 1000).toFixed(1)} 秒`;
}

function encodePcmWav(samples, sampleRate) {
    const bytesPerSample = 2;
    const buffer = new ArrayBuffer(44 + samples.length * bytesPerSample);
    const view = new DataView(buffer);
    const writeString = (offset, value) => {
        for (let index = 0; index < value.length; index += 1) {
            view.setUint8(offset + index, value.charCodeAt(index));
        }
    };

    writeString(0, 'RIFF');
    view.setUint32(4, 36 + samples.length * bytesPerSample, true);
    writeString(8, 'WAVE');
    writeString(12, 'fmt ');
    view.setUint32(16, 16, true);
    view.setUint16(20, 1, true);
    view.setUint16(22, 1, true);
    view.setUint32(24, sampleRate, true);
    view.setUint32(28, sampleRate * bytesPerSample, true);
    view.setUint16(32, bytesPerSample, true);
    view.setUint16(34, 16, true);
    writeString(36, 'data');
    view.setUint32(40, samples.length * bytesPerSample, true);
    for (let index = 0; index < samples.length; index += 1) {
        const sample = Math.max(-1, Math.min(1, samples[index]));
        view.setInt16(
            44 + index * bytesPerSample,
            sample < 0 ? sample * 0x8000 : sample * 0x7fff,
            true
        );
    }
    return new Blob([buffer], { type: 'audio/wav' });
}

async function convertRecordingToWav(recordingBlob) {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    const OfflineAudioContextClass = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!AudioContextClass || !OfflineAudioContextClass) {
        throw new Error('這個瀏覽器不支援錄音轉換，請改用較新的 Chrome 或 Safari。');
    }

    const audioContext = new AudioContextClass();
    try {
        const decoded = await audioContext.decodeAudioData(await recordingBlob.arrayBuffer());
        const outputLength = Math.ceil(decoded.duration * SAMPLE_RATE);
        const offlineContext = new OfflineAudioContextClass(1, outputLength, SAMPLE_RATE);
        const source = offlineContext.createBufferSource();
        source.buffer = decoded;
        source.connect(offlineContext.destination);
        source.start();
        const resampled = await offlineContext.startRendering();
        return encodePcmWav(resampled.getChannelData(0), SAMPLE_RATE);
    } finally {
        await audioContext.close();
    }
}

function compareHeardComponent(component) {
    if (!component || typeof component.symbol !== 'string') return null;
    const heard = typeof component.heard === 'string'
        ? component.heard.trim().toLowerCase()
        : '';
    if (!heard || heard === '—' || heard === '未記錄') return null;
    return heard === component.symbol.trim().toLowerCase();
}

function evaluateComponentAccuracy(syllables) {
    const spokenSyllables = syllables.filter(syllable => !syllable.missing);
    const componentStates = spokenSyllables.flatMap(syllable => (
        [syllable.onset, syllable.rime]
            .filter(Boolean)
            .map(compareHeardComponent)
    ));
    const knownCount = componentStates.filter(state => state !== null).length;
    const correctCount = componentStates.filter(state => state === true).length;
    const isComplete = componentStates.length > 0 && knownCount === componentStates.length;
    const score = isComplete
        ? `${Number(((correctCount / componentStates.length) * 100).toFixed(1))}%`
        : '—';
    const statuses = syllables.map(syllable => {
        if (syllable.missing) return 'missing';
        const states = [syllable.onset, syllable.rime]
            .filter(Boolean)
            .map(compareHeardComponent);
        if (states.includes(false)) return 'mismatch';
        if (states.length && states.every(state => state === true)) return 'match';
        return 'unknown';
    });
    return {
        score,
        statuses,
        correctCount,
        componentCount: componentStates.length
    };
}

function renderResultSquares(syllables, statuses, onSelect, container = resultSquares) {
    const statusLabels = {
        match: '聲母及韻母相符',
        mismatch: '聲母或韻母不符',
        missing: '疑似漏讀',
        unknown: '發音資料不足'
    };
    const statusSymbols = {
        match: '✓',
        mismatch: '✕',
        missing: '？',
        unknown: '–'
    };
    container.replaceChildren();
    syllables.forEach((syllable, index) => {
        const item = document.createElement('li');
        item.className = 'result-square';
        const button = document.createElement('button');
        button.type = 'button';
        button.className = `result-square-button is-${statuses[index]}`;
        button.setAttribute('aria-pressed', 'false');
        button.setAttribute(
            'aria-label',
            `${syllable.character}, ${syllable.syllable}, ${statusLabels[statuses[index]]}`
        );
        button.addEventListener('click', () => onSelect(index));
        const reading = document.createElement('span');
        reading.className = 'result-jyutping';
        reading.textContent = syllable.syllable;
        const box = document.createElement('span');
        box.className = 'result-character-box';
        const character = document.createElement('span');
        character.className = 'result-character';
        character.textContent = syllable.character;
        box.appendChild(character);
        const status = document.createElement('span');
        status.className = 'result-status';
        status.textContent = statusSymbols[statuses[index]];
        status.title = statusLabels[statuses[index]];
        button.append(reading, box, status);
        item.appendChild(button);
        container.appendChild(item);
    });
}

function renderComponentComparison(syllable, rows) {
    rows.replaceChildren();
    const components = [
        ['聲母', syllable.onset],
        ['韻母', syllable.rime],
        ['聲調', syllable.tone]
    ];
    components.forEach(([label, component]) => {
        if (!component) return;
        const row = document.createElement('tr');
        const labelCell = document.createElement('th');
        labelCell.scope = 'row';
        labelCell.textContent = label;
        const expectedCell = document.createElement('td');
        expectedCell.textContent = label === '聲調'
            ? `第${component.symbol}聲`
            : component.symbol;
        const heardCell = document.createElement('td');
        heardCell.textContent = component.heard || '未記錄';
        row.append(labelCell, expectedCell, heardCell);
        rows.appendChild(row);
    });
}

function createSvgElement(name, attributes = {}) {
    const element = document.createElementNS('http://www.w3.org/2000/svg', name);
    Object.entries(attributes).forEach(([name, value]) => {
        element.setAttribute(name, String(value));
    });
    return element;
}

function createTrashIcon() {
    const icon = createSvgElement('svg', {
        viewBox: '0 0 24 24',
        'aria-hidden': 'true',
        focusable: 'false'
    });
    icon.appendChild(createSvgElement('path', {
        d: 'M4 7h16M10 11v6m4-6v6M5 7l1 14h12l1-14M9 7V4h6v3',
        fill: 'none',
        stroke: 'currentColor',
        'stroke-linecap': 'round',
        'stroke-linejoin': 'round',
        'stroke-width': 1.7
    }));
    return icon;
}

function createAnalysisDetailGrid() {
    const grid = document.createElement('div');
    grid.className = 'analysis-detail-grid';

    const comparison = document.createElement('section');
    comparison.className = 'component-comparison';
    const comparisonHeading = document.createElement('h3');
    comparisonHeading.textContent = '聲母、韻母、聲調';
    const tableWrap = document.createElement('div');
    tableWrap.className = 'component-table-wrap';
    const table = document.createElement('table');
    table.className = 'component-table';
    const tableHead = document.createElement('thead');
    const headerRow = document.createElement('tr');
    [
        ['項目', 'col'],
        ['預期', 'col'],
        ['聽到（模型推測）', 'col']
    ].forEach(([text, scope]) => {
        const cell = document.createElement('th');
        cell.scope = scope;
        cell.textContent = text;
        headerRow.appendChild(cell);
    });
    tableHead.appendChild(headerRow);
    const rows = document.createElement('tbody');
    table.append(tableHead, rows);
    tableWrap.appendChild(table);
    const replayWordButton = document.createElement('button');
    replayWordButton.className = 'audio-replay-button word-replay-button';
    replayWordButton.type = 'button';
    replayWordButton.textContent = '播放這個字';
    replayWordButton.hidden = true;
    replayWordButton.addEventListener('click', () => {
        void playAudioRange(
            Number(replayWordButton.dataset.audioStart),
            Number(replayWordButton.dataset.audioEnd)
        ).catch(showPlaybackError);
    });
    comparison.append(comparisonHeading, tableWrap, replayWordButton);

    const pitchPanel = document.createElement('section');
    pitchPanel.className = 'pitch-panel';
    const pitchHeading = document.createElement('h3');
    pitchHeading.textContent = '音高變化';
    const chart = createSvgElement('svg', {
        class: 'pitch-chart',
        viewBox: '0 0 360 190',
        role: 'img',
        'aria-label': '預期與錄音音高走勢比較'
    });
    const legend = document.createElement('ul');
    legend.className = 'pitch-legend';
    legend.setAttribute('aria-label', '音高圖例');
    [
        ['expected-swatch', '預期聲調輪廓'],
        ['measured-swatch', '錄音估算']
    ].forEach(([className, text]) => {
        const item = document.createElement('li');
        const swatch = document.createElement('span');
        swatch.className = `legend-swatch ${className}`;
        item.append(swatch, document.createTextNode(text));
        legend.appendChild(item);
    });
    const summary = document.createElement('p');
    summary.className = 'pitch-summary';
    pitchPanel.append(pitchHeading, chart, legend, summary);
    grid.append(comparison, pitchPanel);
    return { element: grid, rows, chart, summary, replayWordButton };
}

function renderPitchChart(syllable, pitchChart, pitchSummary) {
    const height = 190;
    const left = 46;
    const right = 348;
    const top = 20;
    const bottom = 146;
    const points = (syllable.pitch || [])
        .filter(point => Number.isFinite(point.hz) && point.hz > 0);
    const frequencies = points.map(point => point.hz);
    const sortedFrequencies = [...frequencies].sort((a, b) => a - b);
    const medianHz = sortedFrequencies.length
        ? sortedFrequencies[Math.floor(sortedFrequencies.length / 2)]
        : null;
    const measuredShifts = medianHz
        ? points.map(point => 12 * Math.log2(point.hz / medianHz))
        : [];
    const toneContours = {
        1: [1.5, 1.5, 1.5],
        2: [-1, 0, 1.5],
        3: [0, 0, 0],
        4: [-1.5, -2, -2],
        5: [-1.5, -0.5, 1],
        6: [-0.5, -0.5, -0.5]
    };
    const expectedContour = toneContours[syllable.tone.symbol] || [0, 0, 0];
    const largestShift = Math.max(
        3,
        ...measuredShifts.map(Math.abs),
        ...expectedContour.map(Math.abs)
    );
    const limit = Math.min(12, Math.ceil(largestShift / 2) * 2);
    const x = time => left + time * (right - left);
    const y = shift => bottom - ((shift + limit) / (2 * limit)) * (bottom - top);
    pitchChart.replaceChildren();

    [-limit, 0, limit].forEach(shift => {
        const line = createSvgElement('line', {
            x1: left,
            x2: right,
            y1: y(shift),
            y2: y(shift),
            class: shift === 0 ? 'pitch-grid pitch-baseline' : 'pitch-grid'
        });
        const label = createSvgElement('text', {
            x: left - 7,
            y: y(shift) + 4,
            class: 'pitch-axis-label',
            'text-anchor': 'end'
        });
        label.textContent = `${shift > 0 ? '+' : ''}${shift}`;
        pitchChart.append(line, label);
    });

    const expectedPoints = expectedContour.map((shift, index) => (
        `${x(index / 2)},${y(shift)}`
    )).join(' ');
    pitchChart.appendChild(createSvgElement('polyline', {
        points: expectedPoints,
        class: 'pitch-line pitch-expected'
    }));
    expectedContour.forEach((shift, index) => {
        pitchChart.appendChild(createSvgElement('circle', {
            cx: x(index / 2),
            cy: y(shift),
            r: 3,
            class: 'pitch-point pitch-expected-point'
        }));
    });

    if (points.length) {
        const measuredPoints = points.map((point, index) => (
            `${x(point.time)},${y(measuredShifts[index])}`
        )).join(' ');
        pitchChart.appendChild(createSvgElement('polyline', {
            points: measuredPoints,
            class: 'pitch-line pitch-measured'
        }));
        points.forEach((point, index) => {
            pitchChart.appendChild(createSvgElement('circle', {
                cx: x(point.time),
                cy: y(measuredShifts[index]),
                r: 2.5,
                class: 'pitch-point pitch-measured-point'
            }));
        });
        const minHz = Math.min(...frequencies);
        const maxHz = Math.max(...frequencies);
        pitchSummary.textContent =
            `錄音音高約 ${Math.round(minHz)}–${Math.round(maxHz)} Hz；縱軸為相對本音節中位音高的半音變化。`;
    } else {
        pitchSummary.textContent = '未能從這個音節估算清晰音高；此紀錄可能沒有音高資料。';
    }

    const startLabel = createSvgElement('text', {
        x: left,
        y: height - 14,
        class: 'pitch-axis-label'
    });
    startLabel.textContent = '開始';
    const endLabel = createSvgElement('text', {
        x: right,
        y: height - 14,
        class: 'pitch-axis-label',
        'text-anchor': 'end'
    });
    endLabel.textContent = '結束';
    pitchChart.append(startLabel, endLabel);
}

function renderResult(result, isHistorical = false) {
    resultsHeading.textContent = isHistorical ? '過往練習詳細分析' : '今次朗讀結果';
    returnFromResults.textContent = isHistorical ? '返回過往練習' : '返回練習';
    resultsReturnPage = isHistorical ? '#runs' : '#practice';
    if (isHistorical) stopAudioPlayback();
    playback.hidden = true;
    replayRecordingButton.hidden = isHistorical || !playbackUrl;
    playbackStatus.hidden = true;
    playbackStatus.textContent = '';

    const evaluation = evaluateComponentAccuracy(result.syllables);
    resultScore.textContent = evaluation.score;
    const coverage = getResultCoverage(result);
    const completionPercent = coverage.total
        ? Math.round((coverage.spoken / coverage.total) * 100)
        : 0;
    resultCoverage.textContent =
        `完成度：${coverage.spoken}/${coverage.total}（${completionPercent}%）`;
    missingCharactersNote.hidden = coverage.missingCharacters.length === 0;
    missingCharactersNote.textContent = coverage.missingCharacters.length
        ? `疑似漏讀：${coverage.missingCharacters.join('、')}`
        : '';
    const hasUnrecordedDetails = result.syllables.some(syllable => !syllable.missing && (
        [syllable.onset, syllable.rime]
            .some(component => component && compareHeardComponent(component) === null)
        || !Array.isArray(syllable.pitch)
    ));
    analysisDataNote.hidden = !hasUnrecordedDetails;
    analysisDataNote.textContent = hasUnrecordedDetails
        ? isHistorical
            ? '這筆舊紀錄沒有保存「聽到」推測或音高資料；錄音沒有保存，無法補算。'
            : '本次分析沒有提供「聽到」推測或音高資料。請重啟本機服務後重新錄音；舊錄音沒有保存，無法補算。'
        : '';
    const detail = createAnalysisDetailGrid();
    analysisDetailGrid.replaceChildren(detail.element);
    const selectSyllable = index => {
        const syllable = result.syllables[index];
        resultSquares.querySelectorAll('.result-square-button').forEach((button, buttonIndex) => {
            button.setAttribute('aria-pressed', String(buttonIndex === index));
        });
        selectedSyllableHeading.textContent = syllable.missing
            ? `${syllable.character} · ${syllable.syllable} 疑似漏讀`
            : `${syllable.character} · ${syllable.syllable} 詳細表現`;
        stopAudioPlayback();
        const hasAudioClip = !isHistorical
            && !syllable.missing
            && Number.isFinite(syllable.audioStart)
            && Number.isFinite(syllable.audioEnd)
            && syllable.audioEnd > syllable.audioStart
            && Boolean(playbackUrl);
        detail.replayWordButton.hidden = !hasAudioClip;
        if (hasAudioClip) {
            detail.replayWordButton.dataset.audioStart = String(syllable.audioStart);
            detail.replayWordButton.dataset.audioEnd = String(syllable.audioEnd);
            detail.replayWordButton.setAttribute(
                'aria-label',
                `播放「${syllable.character}」的錄音`
            );
        } else {
            delete detail.replayWordButton.dataset.audioStart;
            delete detail.replayWordButton.dataset.audioEnd;
            detail.replayWordButton.removeAttribute('aria-label');
        }
        renderComponentComparison(syllable, detail.rows);
        renderPitchChart(syllable, detail.chart, detail.summary);
    };
    renderResultSquares(result.syllables, evaluation.statuses, selectSyllable);
    selectSyllable(0);
    recognizedText.textContent = result.recognizedText
        ? `模型轉寫：${result.recognizedText}`
        : '模型沒有轉寫出清晰文字。';
}

function renderRunSummary(container, run) {
    const { result } = run;
    const evaluation = evaluateComponentAccuracy(result.syllables);
    const labels = {
        match: ['✓', '聲母及韻母相符'],
        mismatch: ['✕', '聲母或韻母不符'],
        missing: ['？', '疑似漏讀'],
        unknown: ['–', '發音資料不足']
    };
    const coverage = getResultCoverage(result);
    const completionPercent = coverage.total
        ? Math.round((coverage.spoken / coverage.total) * 100)
        : 0;
    const syllables = document.createElement('ul');
    syllables.className = 'run-syllable-summary';
    syllables.setAttribute('aria-label', '各字聲母及韻母判定');
    result.syllables.forEach((syllable, index) => {
        const item = document.createElement('li');
        item.className = `run-syllable-status is-${evaluation.statuses[index]}`;
        item.setAttribute(
            'aria-label',
            `${syllable.character}：${labels[evaluation.statuses[index]][1]}`
        );
        const character = document.createElement('span');
        character.textContent = syllable.character;
        const status = document.createElement('span');
        status.setAttribute('aria-hidden', 'true');
        status.textContent = labels[evaluation.statuses[index]][0];
        item.append(character, status);
        syllables.appendChild(item);
    });

    const coverageSummary = document.createElement('p');
    coverageSummary.className = 'run-analysis-coverage';
    coverageSummary.textContent =
        `完成度：${coverage.spoken}/${coverage.total}（${completionPercent}%）`
        + (coverage.missingCharacters.length
            ? ` · 疑似漏讀：${coverage.missingCharacters.join('、')}`
            : '');

    const recognized = document.createElement('p');
    recognized.className = 'run-analysis-recognized';
    recognized.textContent = result.recognizedText
        ? `模型轉寫：${result.recognizedText}`
        : '模型沒有轉寫出清晰文字。';

    const note = document.createElement('p');
    note.className = 'run-analysis-note';
    note.textContent = '剔號／叉號只比較聲母和韻母，不計聲調；問號表示疑似漏讀。';

    const fullAnalysis = document.createElement('button');
    fullAnalysis.type = 'button';
    fullAnalysis.className = 'run-full-analysis-button';
    fullAnalysis.textContent = '全頁查看';
    fullAnalysis.addEventListener('click', () => {
        historyScrollPosition = window.scrollY;
        renderResult(result, true);
        resultsHeading.textContent = `${run.targetText} · 詳細分析`;
        window.location.hash = '#result';
        window.scrollTo(0, 0);
    });

    container.replaceChildren(syllables, coverageSummary, recognized, note, fullAnalysis);
}

function getResultCoverage(result) {
    const syllables = Array.isArray(result.syllables) ? result.syllables : [];
    const missingCharacters = syllables
        .filter(syllable => syllable.missing)
        .map(syllable => syllable.character);
    return {
        total: syllables.length,
        spoken: syllables.length - missingCharacters.length,
        missingCharacters
    };
}

function openRunDatabase() {
    if (!window.indexedDB) {
        return Promise.reject(new Error('這個瀏覽器不支援本機練習紀錄。'));
    }
    if (databasePromise) return databasePromise;
    databasePromise = new Promise((resolve, reject) => {
        const request = window.indexedDB.open(RUN_DATABASE, 1);
        request.onupgradeneeded = () => {
            request.result.createObjectStore(RUN_STORE, { keyPath: 'id' });
        };
        request.onsuccess = () => {
            const database = request.result;
            database.onversionchange = () => {
                database.close();
                databasePromise = null;
            };
            resolve(database);
        };
        request.onerror = () => reject(request.error || new Error('無法開啟練習紀錄。'));
        request.onblocked = () => reject(new Error('練習紀錄資料庫正被另一個分頁使用。'));
    });
    return databasePromise;
}

async function runStoreRequest(mode, createRequest) {
    const database = await openRunDatabase();
    return new Promise((resolve, reject) => {
        const transaction = database.transaction(RUN_STORE, mode);
        const request = createRequest(transaction.objectStore(RUN_STORE));
        let result;
        request.onsuccess = () => {
            result = request.result;
            if (mode === 'readonly') resolve(result);
        };
        request.onerror = () => reject(request.error || transaction.error);
        transaction.oncomplete = () => {
            if (mode !== 'readonly') resolve(result);
        };
        transaction.onerror = () => {
            reject(transaction.error || new Error('無法更新練習紀錄。'));
        };
        transaction.onabort = () => {
            reject(transaction.error || new Error('練習紀錄更新已取消。'));
        };
    });
}

function saveRun(run) {
    return runStoreRequest('readwrite', store => store.put(run));
}

function getRuns() {
    return runStoreRequest('readonly', store => store.getAll());
}

function deleteRun(id) {
    return runStoreRequest('readwrite', store => store.delete(id));
}

function clearRuns() {
    return runStoreRequest('readwrite', store => store.clear());
}

function formatDate(timestamp) {
    return new Intl.DateTimeFormat('zh-HK', {
        dateStyle: 'medium',
        timeStyle: 'short'
    }).format(new Date(timestamp));
}

function renderRun(run) {
    const article = document.createElement('article');
    article.className = 'run-card';
    article.dataset.runId = run.id;

    const summary = document.createElement('div');
    summary.className = 'run-summary';
    const textBlock = document.createElement('div');
    textBlock.className = 'run-text-block';
    const title = document.createElement('h3');
    title.textContent = run.targetText;
    const subtitle = document.createElement('p');
    subtitle.textContent = `${run.targetJyutping} · ${formatDate(run.createdAt)}`;
    textBlock.append(title, subtitle);

    const score = document.createElement('span');
    score.className = 'run-score';
    score.textContent = evaluateComponentAccuracy(run.result.syllables).score;
    score.setAttribute('aria-label', '聲母及韻母分數');

    const removeButton = document.createElement('button');
    removeButton.className = 'delete-run';
    removeButton.type = 'button';
    removeButton.setAttribute('aria-label', `刪除「${run.targetText}」這次練習`);
    removeButton.title = '刪除此紀錄';
    removeButton.appendChild(createTrashIcon());
    removeButton.addEventListener('click', async () => {
        removeButton.disabled = true;
        try {
            await deleteRun(run.id);
            if (historyOpenRunId === run.id) historyOpenRunId = null;
            await renderPastRuns();
        } catch (error) {
            removeButton.disabled = false;
            historyStatus.textContent = error.message || '無法刪除這次練習。';
            historyStatus.classList.add('is-error');
        }
    });
    summary.append(textBlock, score, removeButton);
    article.appendChild(summary);

    const details = document.createElement('details');
    details.className = 'run-details';
    const detailsSummary = document.createElement('summary');
    detailsSummary.textContent = '查看音節摘要';
    const scores = document.createElement('div');
    scores.className = 'run-analysis';
    details.append(detailsSummary, scores);
    details.addEventListener('toggle', () => {
        if (details.open) {
            historyOpenRunId = run.id;
            if (details.dataset.rendered !== 'true') {
                renderRunSummary(scores, run);
                details.dataset.rendered = 'true';
            }
        } else if (historyOpenRunId === run.id) {
            historyOpenRunId = null;
        }
    });
    if (historyOpenRunId === run.id) details.open = true;
    article.appendChild(details);
    return article;
}

async function renderPastRuns() {
    historyStatus.textContent = '';
    historyStatus.classList.remove('is-error');
    try {
        const runs = await getRuns();
        runs.sort((left, right) => right.createdAt - left.createdAt);
        historyList.replaceChildren();
        runCount.textContent = `${runs.length} 次練習`;
        clearAllRunsButton.disabled = runs.length === 0;
        if (!runs.length) {
            const empty = document.createElement('div');
            empty.className = 'empty-history';
            const heading = document.createElement('h2');
            heading.textContent = '還沒有練習紀錄';
            const text = document.createElement('p');
            text.textContent = '完成一次朗讀後，結果會出現在這裡。';
            const link = document.createElement('a');
            link.href = '#practice';
            link.className = 'text-link';
            link.textContent = '開始練習';
            empty.append(heading, text, link);
            historyList.appendChild(empty);
            restoreHistoryScroll();
            return;
        }
        runs.forEach(run => historyList.appendChild(renderRun(run)));
        restoreHistoryScroll();
    } catch (error) {
        historyList.replaceChildren();
        runCount.textContent = '— 次練習';
        clearAllRunsButton.disabled = true;
        historyStatus.textContent = error.message || '無法讀取本機練習紀錄。';
        historyStatus.classList.add('is-error');
        restoreHistoryScroll();
    }
}

async function clearAllPastRuns() {
    const count = historyList.querySelectorAll('.run-card').length;
    if (!count) return;
    if (!window.confirm(`確定刪除全部 ${count} 次練習紀錄？此操作無法復原。`)) return;

    clearAllRunsButton.disabled = true;
    historyStatus.textContent = '';
    historyStatus.classList.remove('is-error');
    try {
        await clearRuns();
        historyOpenRunId = null;
        historyScrollPosition = null;
        await renderPastRuns();
        if (!historyStatus.classList.contains('is-error')) {
            historyStatus.textContent = '已刪除所有練習紀錄。';
        }
    } catch (error) {
        clearAllRunsButton.disabled = false;
        historyStatus.textContent = error.message || '無法刪除所有練習紀錄。';
        historyStatus.classList.add('is-error');
    }
}

function restoreHistoryScroll() {
    if (historyScrollPosition === null) return;
    const scrollPosition = historyScrollPosition;
    historyScrollPosition = null;
    window.requestAnimationFrame(() => window.scrollTo(0, scrollPosition));
}

function setPage(page) {
    const showRuns = page === 'runs';
    const showResults = page === 'results';
    const activePage = showRuns || (showResults && resultsReturnPage === '#runs')
        ? 'runs'
        : 'practice';
    practicePage.hidden = showRuns || showResults;
    resultsPage.hidden = !showResults;
    runsPage.hidden = !showRuns;
    navigationLinks.forEach(link => {
        const active = link.dataset.page === activePage;
        link.classList.toggle('is-active', active);
        if (active) link.setAttribute('aria-current', 'page');
        else link.removeAttribute('aria-current');
    });
    if (showRuns) void renderPastRuns();
}

function syncPageFromHash() {
    const page = window.location.hash === '#runs'
        ? 'runs'
        : window.location.hash === '#result'
            ? 'results'
            : 'practice';
    setPage(page);
}

async function scoreRecording(recordingBlob) {
    const expectedText = targetText.trim();
    const expectedJyutping = targetJyutping.trim();
    setStatus('正在把錄音轉成 16 kHz WAV…');
    const wavBlob = await convertRecordingToWav(recordingBlob);
    stopAudioPlayback();
    if (playbackUrl) URL.revokeObjectURL(playbackUrl);
    playbackUrl = URL.createObjectURL(wavBlob);
    playback.src = playbackUrl;
    playback.load();

    setStatus('正在分析錄音；首次使用會下載公開模型，請稍候…');
    const browserClient = globalThis.CantoneseBrowserClient;
    let result;
    if (browserClient?.staticMode) {
        if (!browserClient.available) {
            throw new Error(browserClient.error || '瀏覽器語音分析無法啟動。');
        }
        result = await browserClient.score(
            wavBlob,
            expectedText,
            expectedJyutping,
            message => setStatus(message)
        );
    } else {
        const response = await fetch('/api/score', {
            method: 'POST',
            headers: {
                'Content-Type': 'audio/wav',
                'X-Expected-Text': encodeURIComponent(expectedText),
                'X-Expected-Jyutping': encodeURIComponent(expectedJyutping)
            },
            body: wavBlob
        });
        result = await readJsonResponse(response, '錄音分析');
        if (!response.ok) {
            throw new Error(result.error || '本機模型無法分析這段錄音。');
        }
    }
    renderResult(result);
    modelStatus.classList.remove('is-error');
    modelStatus.textContent = `模型已載入：${result.model}`
        + (result.backend ? `（${result.backend}）` : '');

    const run = {
        id: globalThis.crypto?.randomUUID
            ? globalThis.crypto.randomUUID()
            : `${Date.now()}-${Math.random().toString(16).slice(2)}`,
        createdAt: Date.now(),
        targetText: expectedText,
        targetJyutping: expectedJyutping,
        result: {
            ...result,
            syllables: result.syllables.map(({ audioStart, audioEnd, ...syllable }) => syllable)
        }
    };
    try {
        await saveRun(run);
        setStatus('分析完成，結果已儲存在「過往練習」。');
    } catch (error) {
        setStatus(`分析完成，但未能儲存過往紀錄：${error.message}`, true);
    }
    window.location.hash = '#result';
}

function setRecordingLocked(locked) {
    isRecordingLocked = locked;
    examplesList.querySelectorAll('button').forEach(button => {
        button.disabled = locked;
    });
    toggleCustomExample.disabled = locked;
    customExampleText.disabled = locked;
    customExampleJyutping.disabled = locked;
    cancelCustomExampleButton.disabled = locked;
    updateCustomSaveButton();
}

function finishRecording() {
    if (!mediaRecorder || mediaRecorder.state === 'inactive') return;
    clearTimeout(stopTimer);
    clearInterval(recordingTimer);
    recordTimer.textContent = '';
    stopButton.disabled = true;
    mediaRecorder.stop();
}

function getMicrophoneErrorMessage(error) {
    if (!window.isSecureContext) {
        return '麥克風需要安全連線，請確認使用 HTTPS 網址後重新載入。';
    }
    switch (error?.name) {
        case 'NotAllowedError':
        case 'PermissionDeniedError':
            if (/Android/i.test(navigator.userAgent)) {
                return '麥克風權限遭拒。請到 Android「設定 → 應用程式 → Chrome → 權限 → 麥克風」允許使用；再到 Chrome「設定 → 網站設定 → 麥克風」允許此網站。也請檢查快捷設定中的「麥克風存取」已開啟，然後重新載入頁面。';
            }
            return '麥克風權限遭拒。請在瀏覽器網站設定及裝置系統設定中允許此網站使用麥克風，再重新載入頁面。';
        case 'SecurityError':
            return '瀏覽器安全設定阻止了麥克風。請直接使用支援的瀏覽器開啟 HTTPS 網站，並檢查瀏覽器及裝置的麥克風權限。';
        case 'NotFoundError':
            return '找不到可用的麥克風，請確認手機有可用的麥克風後重試。';
        case 'NotReadableError':
            return '麥克風目前無法使用。請關閉其他正在使用麥克風的應用程式，並檢查裝置的麥克風存取設定後重試。';
        default:
            return error?.message || '無法使用麥克風，請檢查瀏覽器及手機的麥克風權限。';
    }
}

async function startRecording() {
    const browserClient = globalThis.CantoneseBrowserClient;
    if (browserClient?.staticMode && !browserClient.available) {
        setStatus(browserClient.error || '瀏覽器語音分析無法啟動。', true);
        return;
    }
    const validationError = validateTarget();
    if (validationError) {
        setStatus(validationError, true);
        return;
    }
    if (!window.isSecureContext) {
        setStatus(getMicrophoneErrorMessage(), true);
        return;
    }
    if (!navigator.mediaDevices?.getUserMedia || !window.MediaRecorder) {
        setStatus('這個瀏覽器不支援麥克風錄音，請改用較新的 Chrome 或 Safari。', true);
        return;
    }

    recordButton.disabled = true;
    resultScore.textContent = '—';
    resultCoverage.textContent = '';
    missingCharactersNote.hidden = true;
    missingCharactersNote.textContent = '';
    analysisDetailGrid.replaceChildren();
    analysisDataNote.hidden = true;
    analysisDataNote.textContent = '';
    setStatus('正在連接麥克風…');
    try {
        mediaStream = await navigator.mediaDevices.getUserMedia({ audio: true });
        setRecordingLocked(true);
        recordingChunks = [];
        mediaRecorder = new MediaRecorder(mediaStream);
        mediaRecorder.addEventListener('dataavailable', event => {
            if (event.data.size > 0) recordingChunks.push(event.data);
        });
        mediaRecorder.addEventListener('stop', () => {
            const recordingBlob = new Blob(recordingChunks, { type: mediaRecorder.mimeType });
            stopTracks();
            void scoreRecording(recordingBlob)
                .catch(error => {
                    console.error('Pronunciation analysis failed:', error);
                    setStatus(error.message || '分析失敗，請查看本機服務記錄。', true);
                })
                .finally(() => {
                    setRecordingLocked(false);
                    updateRecordAvailability();
                });
        }, { once: true });
        mediaRecorder.start();
        recordingStartedAt = performance.now();
        updateTimer();
        recordingTimer = window.setInterval(updateTimer, 100);
        stopButton.disabled = false;
        setStatus('正在錄音；最長 15 秒，可提早停止。');
        stopTimer = window.setTimeout(finishRecording, MAX_RECORDING_MS);
    } catch (error) {
        stopTracks();
        setRecordingLocked(false);
        updateRecordAvailability();
        setStatus(getMicrophoneErrorMessage(error), true);
    }
}

async function checkService() {
    const browserClient = globalThis.CantoneseBrowserClient;
    if (browserClient?.staticMode) {
        modelStatus.classList.toggle('is-error', !browserClient.available);
        modelStatus.textContent = browserClient.available
            ? '錄音只會在此瀏覽器分析 · 首次分析需下載約 243 MB 模型。'
            : browserClient.error || '瀏覽器語音分析無法啟動。';
        return;
    }
    try {
        const response = await fetch('/api/status');
        const result = await readJsonResponse(response, '本機服務檢查');
        if (!response.ok) throw new Error(result.error || '本機模型服務無法使用。');
        modelStatus.textContent = result.ready
            ? `模型已載入：${result.model}（${result.license}）`
            : `模型會在首次分析時載入 · ${result.license}`;
    } catch (error) {
        modelStatus.textContent = error.message || '無法連接本機模型服務。';
        modelStatus.classList.add('is-error');
    }
}

customExamples = loadCustomExamples();
renderExamples();
renderSyllablePreview();
toggleCustomExample.addEventListener('click', () => {
    setCustomExampleFormOpen(customExampleForm.hidden);
});
customExampleForm.addEventListener('submit', saveCustomExample);
customExampleText.addEventListener('input', handleCustomTextInput);
customExampleJyutping.addEventListener('input', handleCustomJyutpingInput);
cancelCustomExampleButton.addEventListener('click', () => {
    setCustomExampleFormOpen(false);
});
updateCustomSaveButton();
recordButton.addEventListener('click', startRecording);
stopButton.addEventListener('click', finishRecording);
replayRecordingButton.addEventListener('click', () => {
    void playAudioRange(0).catch(showPlaybackError);
});
clearAllRunsButton.prepend(createTrashIcon());
clearAllRunsButton.addEventListener('click', clearAllPastRuns);
returnFromResults.addEventListener('click', () => {
    window.location.hash = resultsReturnPage;
});
window.addEventListener('hashchange', syncPageFromHash);
syncPageFromHash();
void checkService();
