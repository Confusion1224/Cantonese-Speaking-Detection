# Cantonese Pronunciation Lab

A standalone Cantonese pronunciation practice site for words, phrases, and sentences. It supports the existing local Python service and a static, browser-only GitHub Pages build. Its views are Practice, Results, and Past Runs; successful recordings open the Results view. It borrows the broad example-picker-and-reading layout idea from SpeIn while keeping its own visual design and independently written code. This folder is separate from the Cantonese Speaking Web App.

The app uses the public `ctl/wav2vec2-large-xlsr-cantonese` CTC model (Apache-2.0) as an ASR backbone. It independently implements CTC forced alignment and groups character posteriors by Jyutping syllable, onset, rime, and tone. Tone is included in the model-confidence results; this is not a trained phoneme or tone-classification head.

## Start locally

Requirements: Python 3.11 or newer, Node.js, and enough memory/disk for the model. The first analysis downloads approximately 1.2 GB of model files into the local Hugging Face cache.

```bash
npm install
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
npm start
```

Open <http://127.0.0.1:8765>. The initial selected example is **好耐冇見。** Allow microphone access and choose an example from the single-character, phrase, or sentence groups; examples display two per row. Use **自選** to enter custom Chinese text, review or edit its automatically suggested Jyutping, and save it to the **我的** group in this browser. A saved example is selected for practice immediately; use its trash button to remove it. Its Jyutping is shown above the larger character squares. Record up to 15 seconds. Results show selectable character squares; selecting one displays the expected/heard component table and pitch chart. If the recognizer omits a character, sequence alignment marks it as a suspected omission and keeps subsequent syllables aligned; pronunciation score counts only aligned characters, while completion and suspected omissions are shown separately. Past Runs expands to a compact per-character summary, with **全頁查看** opening that run's complete analysis. Delete individual runs with their trash buttons, or use **清除全部** to remove all run history after confirmation. The score compares the model-estimated onset and rime with the expected onset and rime, giving each available component equal weight; tone is displayed but excluded. A character gets a tick only when both its onset and rime match, a cross when either differs, an omission marker when it was not aligned to the recognized text, or an unknown marker when component data is unavailable. This is a comparison of model estimates, not a calibrated pronunciation-accuracy judgment. The service automatically selects CUDA, Apple MPS, or CPU when available.

No Hugging Face account or access approval is required for this model. The app binds only to `127.0.0.1`; recordings are processed locally and are not uploaded. The current Results view can replay the recording and aligned syllables, but Past Runs stores only target text and scores in this browser's IndexedDB; neither it nor custom examples stored in local storage retains audio. Hugging Face is contacted only to download the public model files.

## Build a GitHub Pages version

The static build performs Jyutping suggestions and speech scoring in the browser. It downloads a 4-bit ONNX model of approximately 243 MB from the published site on first analysis, verifies each model part with SHA-256, and prefers WebGPU with a single-threaded WASM fallback. Recordings are not sent to a server. GitHub Pages can host the model because the build splits it into files smaller than GitHub's per-file limit.

If Android Chrome reports that microphone access was denied, allow microphone access for Chrome in Android **Settings → Apps → Chrome → Permissions**, allow this site in Chrome **Settings → Site settings → Microphone**, and make sure Android's system-wide microphone access is on. Reload the HTTPS page after changing permissions; a website cannot override Android or browser permission settings.

The GitHub Actions workflow publishes the committed `.pages-build/` directory whenever `main` is updated. To publish a new version, rebuild the static site and include the generated directory in the commit (`.pages-build/` is gitignored by default). The repository Pages URL is <https://confusion1224.github.io/Cantonese-Speaking-Detection/>.

Install the optional export dependencies, export the browser model, and build the site:

```bash
source .venv/bin/activate
python -m pip install -r requirements-browser-model.txt
npm install
python -m scripts.export_browser_model --output .browser-model/cantonese-ctc-int4.onnx
python -m scripts.build_pages --output .pages-build
```

Preview the generated site from a local web server (microphone access does not work from `file://`):

```bash
python3 -m http.server 8766 --bind 127.0.0.1 --directory .pages-build
```

Open <http://127.0.0.1:8766>. Publish the contents of `.pages-build` as the Pages site; the model parts in its `model/` directory are required. The app uses relative asset paths, so it also works when GitHub Pages serves it under a repository subpath. The `.pages-build/` directory is generated and ignored by Git.

## How the prototype scores

1. The browser captures up to 15 seconds of speech and converts it to mono 16 kHz WAV.
2. The local Cantonese CTC recognizer produces character probabilities over time and a greedy transcript.
3. A Viterbi CTC alignment maps the recognized characters to audio frames. A sequence-alignment step then matches expected Jyutping and characters to recognized characters, allowing insertions and suspected omissions.
4. For aligned characters, the app groups character posterior mass by matching Jyutping syllable, onset, rime, and tone. It reports the highest-posterior component as a model estimate of what was heard.
5. An autocorrelation pitch tracker estimates the recording's fundamental-frequency contour over each aligned syllable.

The onset/rime score counts exact matches between the expected component symbols and the model's posterior-derived “heard” estimates for aligned characters only. Suspected omissions are excluded from the pronunciation score and shown separately in the completion summary; they are estimates based on recognized text, not certainty that a character was skipped. Each available onset or rime contributes equally; tone does not affect the score. If component data is missing for an aligned character, the overall score is shown as unavailable rather than treating missing data as incorrect. These estimates are not output from a dedicated phoneme recognizer. The pitch contour is an automatic F0 estimate; its expected-tone line is a coarse reference, not a calibrated target pitch. Results can be affected by the ASR model, character ambiguity, Jyutping conversion, accent, noise, voicing, and alignment. The model has not been calibrated on child or learner speech; use these displays as practice aids, not a pass/fail assessment.

## Data shape and limitations

- The written target should contain one Han character per expected Jyutping syllable. Punctuation and spaces are ignored. Jyutping must include a tone digit from 1 to 6.
- Non-Han words, characters missing from the model vocabulary, and target/Jyutping length mismatches are reported instead of silently scored.
- The Jyutping suggestion comes from the standalone `to-jyutping` npm dependency. It is a best-effort suggestion; polyphonic characters may have several readings, so review it before recording.
- The public model is trained for character recognition, not phoneme or tone assessment. Grouping character probabilities by sound is an approximation, not a dedicated phoneme head.

## Tests

```bash
source .venv/bin/activate
python -m unittest discover -s tests -v
node --check app.js
node --check jyutping_lexicon.js
node --check browser-client.mjs
node --check browser-worker.mjs
node --test tests/browser_scoring.test.mjs
```
