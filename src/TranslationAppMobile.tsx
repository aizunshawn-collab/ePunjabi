import React, {useState, useEffect, useMemo, useRef} from 'react';
import {
  StyleSheet,
  Text,
  View,
  TouchableOpacity,
  ScrollView,
  Alert,
  ActivityIndicator,
  PermissionsAndroid,
  Platform,
  TextInput,
  Modal,
  StatusBar,
  Image,
  Clipboard,
} from 'react-native';
import {SafeAreaView} from 'react-native-safe-area-context';
import Icon from 'react-native-vector-icons/MaterialIcons';
import Voice from '@react-native-voice/voice';
import Tts from 'react-native-tts';
import AudioRecorderPlayer from 'react-native-audio-recorder-player';
import RNFS from 'react-native-fs';
import AsyncStorage from '@react-native-async-storage/async-storage';
import {launchCamera, launchImageLibrary, Asset} from 'react-native-image-picker';
import DocumentPicker from 'react-native-document-picker';
import Share from 'react-native-share';
import RNPrint from 'react-native-print';
import {CameraRoll} from '@react-native-camera-roll/camera-roll';
import flagUS from './assets/flags/us.png';
import flagGB from './assets/flags/gb.png';
import flagAU from './assets/flags/au.png';
import flagCA from './assets/flags/ca.png';

// Local self-hosted AI backend (IndicTrans2 + Whisper, see ai_backend_server.py).
// This app relies entirely on this backend for translation/detection - there
// is no Google Translate fallback, so the backend must be running and
// reachable for translation to work.
// Fill this in with the deployed public backend URL (e.g.
// 'https://your-app-name.fly.dev' - see fly.toml) once it's hosted somewhere
// reachable from anywhere, not just a local network. Leave blank while still
// developing against a local/LAN backend - the Settings-screen override
// below always takes priority, so this only matters as the out-of-the-box
// default for a fresh install.
const PRODUCTION_BACKEND_URL = 'https://epunjabi-backend.fly.dev';
// NOTE: On the Android emulator, "localhost" refers to the emulator itself,
// not your computer, so 10.0.2.2 (the documented emulator alias for the host
// machine's localhost) is used as the dev default there. On a REAL physical
// device, 10.0.2.2/localhost will NOT work - the backend server binds to all
// interfaces (0.0.0.0), so a phone on the same Wi-Fi network can reach it via
// the host computer's LAN IP instead, or (once deployed) via
// PRODUCTION_BACKEND_URL above from anywhere. Since a LAN IP varies per
// network and can't be baked into the app at build time, it's also
// user-configurable at runtime from the Settings screen (see
// BACKEND_URL_STORAGE_KEY below).
const DEFAULT_BACKEND_URL =
  PRODUCTION_BACKEND_URL || (Platform.OS === 'android' ? 'http://10.0.2.2:5000' : 'http://localhost:5000');
const BACKEND_URL_STORAGE_KEY = 'ai_backend_url';

let currentBackendUrl = DEFAULT_BACKEND_URL;

const getBackendUrl = (): string => currentBackendUrl;

// Fly.io (and most hosts) force-redirect http -> https, but that redirect
// changes POST requests into GET along the way, turning every POST-only
// endpoint (e.g. /detect-language) into a false "405 Method Not Allowed".
// Upgrade the scheme ourselves instead of relying on the redirect - unless
// the host is a local dev address, which genuinely only serves plain http.
const normalizeBackendUrl = (url: string): string => {
  const trimmed = url.trim().replace(/\/+$/, '');
  if (!trimmed.startsWith('http://')) {
    return trimmed;
  }
  const host = trimmed.match(/^http:\/\/([^/:]+)/)?.[1] ?? '';
  const isLocalDevHost =
    host === 'localhost' || host === '127.0.0.1' || host === '10.0.2.2' || /^(10\.|172\.(1[6-9]|2\d|3[0-1])\.|192\.168\.)/.test(host);
  return isLocalDevHost ? trimmed : `https://${trimmed.slice('http://'.length)}`;
};

const loadPersistedBackendUrl = async (): Promise<string> => {
  try {
    const stored = await AsyncStorage.getItem(BACKEND_URL_STORAGE_KEY);
    if (stored) {
      currentBackendUrl = normalizeBackendUrl(stored);
    }
  } catch {
    // Fall back to the default set above.
  }
  return currentBackendUrl;
};

// Optional shared secret some self-hosted/private deployments of
// ai_backend_server.py may still choose to check themselves - the public
// deployment this app ships against does NOT require it (a per-device-only
// key can never work for a link shared with other people, since nobody else
// has it). Left in as an optional advanced field so a self-hosted server can
// still gate access if its operator wants to; sent as a header when set,
// ignored by the public backend otherwise.
const BACKEND_API_KEY_STORAGE_KEY = 'ai_backend_api_key';

let currentApiKey = '';

const getApiKey = (): string => currentApiKey;

const loadPersistedApiKey = async (): Promise<string> => {
  try {
    const stored = await AsyncStorage.getItem(BACKEND_API_KEY_STORAGE_KEY);
    if (stored) {
      currentApiKey = stored;
    }
  } catch {
    // Fall back to the empty default set above.
  }
  return currentApiKey;
};

const backendHeaders = (extra?: Record<string, string>): Record<string, string> => {
  const headers: Record<string, string> = {...extra};
  if (currentApiKey) {
    headers['X-API-Key'] = currentApiKey;
  }
  return headers;
};

// A 401 means a self-hosted backend is enforcing its own API key and this
// device's Settings > API Key field doesn't match it - not applicable to the
// public deployment, which no longer requires one.
const describeBackendError = (prefix: string, status: number): string =>
  status === 401
    ? `${prefix} failed: missing or incorrect API key - check Settings > API Key (401)`
    : `${prefix} failed: ${status}`;
// Language detection is a cheap Unicode-range heuristic (no model), so it's
// always fast. Translation runs a 1B-parameter model - on a machine without a
// GPU this can legitimately take much longer, especially with "verify"
// (round-trip confidence check) enabled below, which runs a second full
// translation. Keep this generous so slow-but-working CPU inference doesn't
// get mistaken for the backend being unreachable.
const AI_BACKEND_DETECT_TIMEOUT_MS = 5000;
// A single verify=true call already does 2 translation passes (forward +
// back-translation), and low-confidence results trigger up to 2 more
// ensemble-decoding retries on top of that - each pass on CPU-only 1B
// IndicTrans2 models can take 30-45s alone, so the worst case can approach
// 2-3 minutes. Measured a single short-sentence verify=true call taking
// ~44s in practice, so 60s was cutting it too close and caused real
// AbortError timeouts - keep this generous.
const AI_BACKEND_TRANSLATE_TIMEOUT_MS = 150000;
// Whisper large-v3 with beam_size=5/best_of=5 on CPU is considerably slower
// than a single-pass translation, so this gets a longer budget.
const AI_BACKEND_SPEECH_TIMEOUT_MS = 90000;
// Used only to decide, before recording starts, whether the backend is up -
// kept short-ish so the app doesn't make the user wait too long to find out
// it needs to fall back to on-device recognition. A cold Fly.io machine
// (auto_stop_machines='suspend' in fly.toml) takes much longer than this to
// wake, so a timeout here just means "use on-device recognition for this one
// utterance" rather than a hard failure - see AI_BACKEND_WAKEUP_TIMEOUT_MS
// below for the path that actually waits out a cold start.
const AI_BACKEND_HEALTH_TIMEOUT_MS = 8000;
// Loading this backend's several speech/translation models in series after
// a Fly.io suspend has been observed to take 80s+ before it answers any
// request. isBackendReachable and detectLanguageLocalAI retry once with
// this budget after their normal (short) timeout fails, so a sleeping
// backend fails the same way a dead one does. Normal warm-server calls
// never hit this - it only ever matters right after an idle period.
const AI_BACKEND_WAKEUP_TIMEOUT_MS = 100000;
// Photos beyond the monthly free Google Vision limit are read by Surya OCR on the
// server's CPU, which can take a minute or two per photo.
const AI_BACKEND_OCR_TIMEOUT_MS = 180000;
// Document recreation translates every detected text block/line as a
// SEPARATE IndicTrans2 call (one per paragraph for a photo, one per line
// for a PDF), and a multi-page PDF repeats that per page - the per-call
// cost that AI_BACKEND_TRANSLATE_TIMEOUT_MS budgets for compounds fast, so
// this needs a much larger ceiling than any single-call request.
const AI_BACKEND_DOCUMENT_TIMEOUT_MS = 300000;

// Where the recorded voice clip is written before being uploaded. Living in
// the app's private cache dir means no extra storage permission is needed.
const VOICE_RECORDING_PATH = `${RNFS.CachesDirectoryPath}/voice_input.m4a`;

// Single shared recorder instance for the app's lifetime.
const audioRecorderPlayer = new AudioRecorderPlayer();

// Where a backend-synthesized Punjabi TTS clip is written before playback.
const TTS_OUTPUT_PATH = `${RNFS.CachesDirectoryPath}/tts_output.mp3`;

// Browsers only allow audio (<audio> elements and speechSynthesis alike) to
// play with sound as a direct result of a user gesture, and strict mobile
// engines (iOS Safari/Chrome) go further - they permanently unlock only the
// SPECIFIC element .play() was called on, not the page as a whole. Call this
// synchronously, as the very first thing, inside every real tap/click
// handler that can eventually lead to TTS playback (Translate button, mic
// stop, photo scan) - see web/shims/tts.ts's prime()/sharedAudioElement for
// the web-only implementation this delegates to. No-op on native (the real
// 'react-native-tts' module has no such method).
const primeWebAudio = () => {
  (Tts as unknown as {prime?: () => void}).prime?.();
};

// Bumped by stopAllSpeech() so a clip that is still being fetched never starts playing.
let speechGeneration = 0;
let stopActivePlayback: (() => void) | null = null;
let currentVoiceGender: 'f' | 'm' = 'f';
let currentEnglishAccent: EnglishAccent = 'en-US';

type EnglishAccent = 'en-US' | 'en-GB' | 'en-AU' | 'en-CA';
type DeviceVoice = {id: string; name: string; language: string};

// Devices don't report a voice's gender, so it is guessed from well-known voice names.
const FEMALE_VOICE_NAMES = /female|zira|aria|jenny|libby|sonia|maisie|natasha|annette|clara|samantha|karen|moira|tessa|victoria|susan|hazel|serena|kate|catherine|allison|ava|emma|michelle|joanna|nicky|fiona|martha|heera|neerja|linda|heather/i;
const MALE_VOICE_NAMES = /\bmale|david|mark|guy|ryan|william|liam|daniel|alex\b|aaron|evan|reed|eddy|rocko|george|james|thomas|arthur|oliver|gordon|nathan|christopher|eric|brian|andrew|roger|lee\b|richard|ravi|prabhat|duncan|darren|ken\b|tom\b/i;
// Joke/legacy voices on Apple devices (e.g. Fred, Zarvox) - never picked.
const NOVELTY_VOICE_NAMES = /fred|albert|ralph|junior|grandpa|grandma|zarvox|trinoids|whisper|bad news|good news|bahh|bells|boing|bubbles|cellos|jester|organ|superstar|wobble/i;
const HIGH_QUALITY_VOICE = /enhanced|premium|natural|neural|online/i;
// Earlier names are preferred when a device has several voices of the same accent and gender.
const PREFERRED_VOICE_ORDER = ['evan', 'nathan', 'tom', 'reed', 'eddy', 'guy', 'christopher', 'eric', 'andrew', 'brian', 'mark', 'rocko', 'aaron', 'david'];

const guessVoiceGender = (name: string): 'f' | 'm' | null =>
  FEMALE_VOICE_NAMES.test(name) ? 'f' : MALE_VOICE_NAMES.test(name) ? 'm' : null;

const voicesForAccent = (voices: DeviceVoice[], accent: EnglishAccent): DeviceVoice[] =>
  voices.filter(v => v.language.replace('_', '-').toLowerCase() === accent.toLowerCase());

const pickEnglishVoice = (voices: DeviceVoice[], accent: EnglishAccent, gender: 'f' | 'm'): DeviceVoice | undefined => {
  const matches = voicesForAccent(voices, accent).filter(
    v => guessVoiceGender(v.name) === gender && !NOVELTY_VOICE_NAMES.test(v.name),
  );
  const rank = (v: DeviceVoice) => {
    const preferred = PREFERRED_VOICE_ORDER.findIndex(name => v.name.toLowerCase().includes(name));
    return (HIGH_QUALITY_VOICE.test(v.name) ? 0 : 1000) + (preferred === -1 ? 500 : preferred);
  };
  return [...matches].sort((a, b) => rank(a) - rank(b))[0];
};

let cachedDeviceVoices: DeviceVoice[] = [];
const loadDeviceVoices = async (): Promise<DeviceVoice[]> => {
  try {
    const list = (await Tts.voices()) as unknown as Array<DeviceVoice & {notInstalled?: boolean}>;
    cachedDeviceVoices = list.filter(v => !v.notInstalled);
  } catch {
    cachedDeviceVoices = [];
  }
  return cachedDeviceVoices;
};

// Plays a local audio file to completion via the same recorder/player
// instance used for voice input, resolving once playback finishes.
const playAudioFile = (path: string): Promise<void> => {
  return new Promise(resolve => {
    const done = () => {
      stopActivePlayback = null;
      audioRecorderPlayer.removePlayBackListener();
      resolve();
    };
    stopActivePlayback = () => {
      audioRecorderPlayer.stopPlayer().catch(() => {});
      done();
    };
    audioRecorderPlayer.addPlayBackListener(e => {
      if (e.currentPosition >= e.duration) {
        audioRecorderPlayer.stopPlayer().catch(() => {});
        done();
      }
    });
    audioRecorderPlayer.startPlayer(path).catch(done);
  });
};

const stopAllSpeech = () => {
  speechGeneration += 1;
  stopActivePlayback?.();
  Promise.resolve(Tts.stop()).catch(() => {});
};

// Google Cloud TTS via the backend, so both platforms get the same voices and the
// selected male/female voice. Returns undefined (never throws) on any failure.
const fetchTtsAudio = async (
  text: string,
  language: 'en' | 'pa',
  accent?: EnglishAccent,
): Promise<string | undefined> => {
  try {
    const response = await fetchWithTimeout(
      `${getBackendUrl()}/tts`,
      {
        method: 'POST',
        headers: backendHeaders({'Content-Type': 'application/json'}),
        body: JSON.stringify({text, language, voice_gender: currentVoiceGender, accent}),
      },
      30000,
    );
    if (!response.ok) {
      return undefined;
    }
    const data = await response.json();
    return typeof data.audioContent === 'string' ? data.audioContent : undefined;
  } catch {
    return undefined;
  }
};

// Native only: plays backend mp3 audio. Returns false (never throws) so the caller
// can fall back to the device's own TTS engine.
const playBackendAudio = async (audioContent: string): Promise<boolean> => {
  const generation = speechGeneration;
  try {
    await RNFS.writeFile(TTS_OUTPUT_PATH, audioContent, 'base64');
    if (generation !== speechGeneration) {
      return true;
    }
    await playAudioFile(TTS_OUTPUT_PATH);
    return true;
  } catch {
    return false;
  }
};

const fetchWithTimeout = (url: string, options: RequestInit, timeoutMs: number): Promise<Response> => {
  const controller = new AbortController();
  const timeoutId = setTimeout(() => controller.abort(), timeoutMs);
  return fetch(url, {...options, signal: controller.signal}).finally(() => clearTimeout(timeoutId));
};

// Fire-and-forget: pages the translation models back into memory after the server
// wakes from sleep, so the first real translation isn't slow. A body-less POST needs no CORS preflight.
const warmUpBackend = () => {
  fetch(`${getBackendUrl()}/warmup`, {method: 'POST'}).catch(() => {});
};

// Quick pre-flight check used before recording starts, so we can decide
// upfront whether to use the backend (better accuracy, esp. for Punjabi) or
// fall back to on-device recognition, rather than discovering the backend is
// unreachable only after already recording audio.
const isBackendReachable = async (): Promise<boolean> => {
  try {
    const response = await fetchWithTimeout(`${getBackendUrl()}/health`, {method: 'GET'}, AI_BACKEND_HEALTH_TIMEOUT_MS);
    return response.ok;
  } catch {
    try {
      const response = await fetchWithTimeout(`${getBackendUrl()}/health`, {method: 'GET'}, AI_BACKEND_WAKEUP_TIMEOUT_MS);
      return response.ok;
    } catch {
      return false;
    }
  }
};

// Detect language via the local AI backend's heuristic detector. If the
// quick attempt times out, retry once with AI_BACKEND_WAKEUP_TIMEOUT_MS in
// case the backend is just cold-starting rather than genuinely down (see
// that constant above) - onSlowRetry lets the caller tell the user why this
// is taking longer than usual instead of just looking frozen.
const detectLanguageLocalAI = async (text: string, onSlowRetry?: () => void): Promise<string> => {
  const attempt = (timeoutMs: number) =>
    fetchWithTimeout(
      `${getBackendUrl()}/detect-language`,
      {
        method: 'POST',
        headers: backendHeaders({'Content-Type': 'application/json'}),
        body: JSON.stringify({text}),
      },
      timeoutMs,
    );

  let response: Response;
  try {
    response = await attempt(AI_BACKEND_DETECT_TIMEOUT_MS);
  } catch {
    onSlowRetry?.();
    response = await attempt(AI_BACKEND_WAKEUP_TIMEOUT_MS);
  }

  if (!response.ok) {
    throw new Error(describeBackendError('AI backend detect-language', response.status));
  }

  const data = await response.json();
  if (!data.language) {
    throw new Error('AI backend returned no detected language');
  }
  return data.language;
};

type LocalTranslationResult = {
  translation: string;
  confidence: number | null;
  nameUncertain: boolean;
  audioContent?: string;
};

// Translate via the local AI backend (IndicTrans2). Throws if the backend is
// unreachable or returns an error. Passing verify=true also runs the
// backend's opt-in round-trip confidence check (translates the result back
// to the source language and compares word overlap) so the app can flag
// translations that are likely inaccurate - at the cost of roughly doubling
// how long the request takes.
const translateLocalAI = async (
  text: string,
  sourceLang: string,
  targetLang: string,
  verify: boolean = false,
  gender: 'm' | 'f' = 'm',
  withAudio: boolean = false,
): Promise<LocalTranslationResult> => {
  const response = await fetchWithTimeout(
    `${getBackendUrl()}/translate`,
    {
      method: 'POST',
      headers: backendHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({
        text,
        source_lang: sourceLang,
        target_lang: targetLang,
        verify,
        gender,
        with_audio: withAudio,
        voice_gender: currentVoiceGender,
      }),
    },
    AI_BACKEND_TRANSLATE_TIMEOUT_MS,
  );

  if (!response.ok) {
    throw new Error(describeBackendError('AI backend translate', response.status));
  }

  const data = await response.json();
  if (!data.translation) {
    throw new Error('AI backend returned no translation');
  }
  return {
    translation: data.translation,
    confidence: typeof data.confidence === 'number' ? data.confidence : null,
    nameUncertain: data.name_uncertain === true,
    audioContent: typeof data.audioContent === 'string' ? data.audioContent : undefined,
  };
};

// Splits text into pieces that are translated and spoken one after another:
// the first sentence alone (so audio starts as soon as possible), then pairs
// of sentences. Sentences under 4 words (e.g. "Hello.", "Dr.") are merged into
// the next one so abbreviations don't cut a sentence in half.
const splitForSpeech = (text: string): string[] => {
  const boundary = /[.!?।]+["')\]]*\s+/g;
  const sentences: string[] = [];
  let start = 0;
  let match: RegExpExecArray | null;
  while ((match = boundary.exec(text)) !== null) {
    const end = match.index + match[0].length;
    sentences.push(text.slice(start, end).trim());
    start = end;
  }
  if (text.slice(start).trim()) {
    sentences.push(text.slice(start).trim());
  }

  const merged: string[] = [];
  let carry = '';
  for (const sentence of sentences) {
    const combined = carry ? `${carry} ${sentence}` : sentence;
    if (combined.split(/\s+/).length < 4) {
      carry = combined;
    } else {
      merged.push(combined);
      carry = '';
    }
  }
  if (carry) {
    if (merged.length) {
      merged[merged.length - 1] += ` ${carry}`;
    } else {
      merged.push(carry);
    }
  }

  const pieces = merged.slice(0, 1);
  for (let i = 1; i < merged.length; i += 2) {
    pieces.push(merged.slice(i, i + 2).join(' '));
  }
  return pieces.length ? pieces : [text];
};

type LocalTranscriptionResult = {
  transcript: string;
  language: string;
  numeralUncertain: boolean;
};

// Transcribe a recorded audio clip via the local AI backend's Whisper
// endpoint - meaningfully more accurate for Punjabi than Android's on-device
// recognizer, which has inconsistent/weak Punjabi language support.
const transcribeLocalAI = async (
  audioBase64: string,
  language: 'auto' | 'en' | 'pa',
): Promise<LocalTranscriptionResult> => {
  const response = await fetchWithTimeout(
    `${getBackendUrl()}/speech-to-text`,
    {
      method: 'POST',
      headers: backendHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({audio: audioBase64, language}),
    },
    AI_BACKEND_SPEECH_TIMEOUT_MS,
  );

  if (!response.ok) {
    throw new Error(describeBackendError('AI backend speech-to-text', response.status));
  }

  const data = await response.json();
  if (typeof data.transcript !== 'string') {
    throw new Error('AI backend returned no transcript');
  }
  return {
    transcript: data.transcript,
    language: data.language,
    numeralUncertain: data.numeral_uncertain === true,
  };
};

// Only the web recorder shim streams the microphone live (to /stt-stream).
type LiveCapableRecorder = {
  startLiveTranscription?: (url: string) => Promise<void>;
  finishLiveTranscription?: (
    timeoutMs: number,
  ) => Promise<{transcript?: string; language?: string} | null>;
};
const liveRecorder = audioRecorderPlayer as unknown as LiveCapableRecorder;
const LIVE_TRANSCRIPT_TIMEOUT_MS = 6000;

type LocalOcrResult = {
  text: string;
  language: string;
};

// Recognize text from a photo (e.g. a sign/menu/document) via the local AI
// backend's Tesseract OCR endpoint, so it can be fed into translateAndSpeak -
// powers the "scan a photo" translation feature.
const scanPhotoLocalAI = async (
  imageBase64: string,
  language: 'auto' | 'en' | 'pa',
): Promise<LocalOcrResult> => {
  const response = await fetchWithTimeout(
    `${getBackendUrl()}/ocr`,
    {
      method: 'POST',
      headers: backendHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({image: imageBase64, language}),
    },
    AI_BACKEND_OCR_TIMEOUT_MS,
  );

  if (!response.ok) {
    throw new Error(describeBackendError('AI backend OCR', response.status));
  }

  const data = await response.json();
  if (typeof data.text !== 'string') {
    throw new Error('AI backend returned no OCR text');
  }
  return {
    text: data.text,
    language: data.language,
  };
};

type DigitalPage = {png: string; pdf: string}; // base64
type DigitalDocument = {
  sourceLang: 'en' | 'pa';
  targetLang: 'en' | 'pa';
  original: DigitalPage;
  translated: DigitalPage;
};

// Clean digital copy of a photographed paper document (straightened, lines/boxes
// redrawn), in its own language and translated - see document_digitizer.py.
const digitizeDocumentLocalAI = async (imageBase64: string, gender: 'm' | 'f'): Promise<DigitalDocument> => {
  const response = await fetchWithTimeout(
    `${getBackendUrl()}/digitize-document`,
    {
      method: 'POST',
      headers: backendHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({image: imageBase64, gender}),
    },
    AI_BACKEND_DOCUMENT_TIMEOUT_MS,
  );
  if (!response.ok) {
    throw new Error(describeBackendError('AI backend document digitizing', response.status));
  }
  const data = await response.json();
  if (typeof data.translated?.png !== 'string' || typeof data.original?.png !== 'string') {
    throw new Error('AI backend returned no document');
  }
  return {
    sourceLang: data.source_lang,
    targetLang: data.target_lang,
    original: data.original,
    translated: data.translated,
  };
};

type LocalDocumentResult = {
  outputType: 'image' | 'pdf';
  data: string; // base64
  sourceLang: string;
  targetLang: string;
};

// Recreates a photographed/scanned document or PDF with its text replaced
// by the translation - approximate position/size/color for photos and
// scanned PDF pages (OCR + inpainting, see document_translator.py), or the
// exact original font size/color for a PDF's real text layer (vector edit,
// no rasterization). Powers the "Translate Document" feature - distinct
// from scanPhotoLocalAI above, which only extracts plain text for the
// normal translate-and-speak flow rather than recreating a visual document.
const translateDocumentLocalAI = async (
  fileBase64: string,
  fileType: 'image' | 'pdf',
  sourceLang: 'auto' | 'en' | 'pa',
  targetLang: 'en' | 'pa',
  gender: 'm' | 'f',
): Promise<LocalDocumentResult> => {
  const response = await fetchWithTimeout(
    `${getBackendUrl()}/translate-document`,
    {
      method: 'POST',
      headers: backendHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({
        file: fileBase64,
        file_type: fileType,
        source_lang: sourceLang,
        target_lang: targetLang,
        gender,
      }),
    },
    AI_BACKEND_DOCUMENT_TIMEOUT_MS,
  );

  if (!response.ok) {
    throw new Error(describeBackendError('AI backend document translation', response.status));
  }

  const data = await response.json();
  if (typeof data.data !== 'string' || (data.output_type !== 'image' && data.output_type !== 'pdf')) {
    throw new Error('AI backend returned no document data');
  }
  return {
    outputType: data.output_type,
    data: data.data,
    sourceLang: data.source_lang,
    targetLang: data.target_lang,
  };
};

// Lets a user flag a translation they believe is wrong so it can be reviewed
// later and turned into a GLOSSARY fix or a new test case - the only way to
// learn about real-world accuracy problems beyond the curated test set.
// Best-effort: failures are surfaced to the caller but shouldn't be treated
// as fatal by callers, since this is a "nice to have" not core functionality.
const sendFeedback = async (
  sourceText: string,
  translation: string,
  sourceLang: string,
  targetLang: string,
): Promise<void> => {
  const response = await fetchWithTimeout(
    `${getBackendUrl()}/feedback`,
    {
      method: 'POST',
      headers: backendHeaders({'Content-Type': 'application/json'}),
      body: JSON.stringify({
        source_text: sourceText,
        translation,
        source_lang: sourceLang,
        target_lang: targetLang,
      }),
    },
    AI_BACKEND_DETECT_TIMEOUT_MS,
  );

  if (!response.ok) {
    throw new Error(describeBackendError('AI backend feedback', response.status));
  }
};

type UiLang = 'en' | 'pa';

const LANGUAGE_NAME_MAP: Record<UiLang, Record<string, string>> = {
  en: {
    en: 'English',
    pa: 'Punjabi',
  },
  pa: {
    en: 'ਅੰਗਰੇਜ਼ੀ',
    pa: 'ਪੰਜਾਬੀ',
  },
};

interface UiStrings {
  appTitle: string;
  topBarSubtitle: string;
  openMenu: string;
  menuHeader: string;
  menuHome: string;
  menuSettings: string;
  menuHistory: string;
  ready: string;
  listening: string;
  inputting: string;
  speakNow: string;
  tapAndSpeak: string;
  modeSwitchEnglish: string;
  modeSwitchAuto: string;
  modeSwitchPunjabi: string;
  autoSlowerNote: string;
  replayButton: string;
  copyButton: string;
  copiedButton: string;
  muteButton: string;
  unmuteButton: string;
  speakNowEnglishOnly: string;
  speakNowPunjabiOnly: string;
  speakOnlyEnglish: string;
  speakOnlyPunjabi: string;
  wakingUp: string;
  stopRecording: string;
  translatingBtn: string;
  startVoice: string;
  typePlaceholder: string;
  translateBtn: string;
  typeInstead: string;
  speakInstead: string;
  back: string;
  resetButton: string;
  detectedSuffix: string;
  translationLabel: string;
  listeningPunjabi: string;
  listeningEnglish: string;
  voiceStartFailed: string;
  processingSpeech: string;
  detectingLanguage: string;
  translationErrorTitle: string;
  translationErrorMessage: string;
  micPermissionTitle: string;
  micPermissionMessage: string;
  askLater: string;
  cancel: string;
  ok: string;
  permissionDeniedTitle: string;
  permissionDeniedMessage: string;
  speechFailedFallback: string;
  sttSectionTitle: string;
  sttHint: string;
  autoAdaptive: string;
  englishOnly: string;
  punjabiOnly: string;
  voiceSelectionTitle: string;
  englishAccentTitle: string;
  englishAccentHint: string;
  accentNames: Record<EnglishAccent, string>;
  selectAccent: string;
  presetPhrases: string;
  accentLabel: (name: string) => string;
  darkModeTitle: string;
  darkModeOn: string;
  darkModeOff: string;
  appLanguageTitle: string;
  femalePremium: string;
  malePremium: string;
  testVoiceTitle: string;
  testEnglishVoiceTitle: string;
  customVoiceTitle: string;
  customVoicePlaceholder: string;
  speakEnglishVoice: string;
  speakPunjabiVoice: string;
  deleteEntry: string;
  genderSectionTitle: string;
  genderHint: string;
  genderMale: string;
  genderFemale: string;
  historyTitle: string;
  historyEmpty: string;
  clearHistory: string;
  translating: (src: string, tgt: string) => string;
  speaking: (tgt: string) => string;
  translationCompleteMsg: (tgt: string) => string;
  speechError: (msg: string) => string;
  translationFailed: (err: string) => string;
  ttsFailed: (err: string) => string;
  lowConfidenceWarning: (score: string) => string;
  numeralUncertainWarning: string;
  nameUncertainWarning: string;
  flagButton: string;
  flagSent: string;
  flagFailed: string;
  scanPhoto: string;
  scanningPhoto: string;
  choosePhotoSourceTitle: string;
  cameraOption: string;
  galleryOption: string;
  cameraPermissionTitle: string;
  cameraPermissionMessage: string;
  galleryPermissionTitle: string;
  galleryPermissionMessage: string;
  ocrNoTextFound: string;
  ocrFailed: (err: string) => string;
  documentOption: string;
  choosePdfOption: string;
  processingDocument: string;
  documentFailed: (err: string) => string;
  documentResultTitle: string;
  documentFidelityNote: string;
  saveAction: string;
  shareAction: string;
  printAction: string;
  documentSaved: string;
  documentSaveFailed: (err: string) => string;
  documentPrintFailed: (err: string) => string;
  digitalDocTitle: string;
  digitizingDocument: string;
  digitizeFailed: (err: string) => string;
  translatedVersion: string;
  originalVersion: string;
  saveToPhotos: string;
  savePdf: string;
}

const UI_STRINGS: Record<UiLang, UiStrings> = {
  en: {
    appTitle: 'ePunjabi',
    topBarSubtitle: 'AI TRANSLATION ENGINE',
    openMenu: 'Open menu',
    menuHeader: 'Menu',
    menuHome: 'Translate',
    menuSettings: 'Settings',
    menuHistory: 'History',
    ready: 'Ready for voice translation',
    listening: 'Listening...',
    inputting: 'Inputting...',
    speakNow: 'Speak now in English or Punjabi...',
    tapAndSpeak: 'SmartDetection: speak English or Punjabi',
    modeSwitchEnglish: 'English',
    modeSwitchAuto: 'Auto',
    modeSwitchPunjabi: 'Punjabi',
    autoSlowerNote: 'Auto-detect adds a second or two. Pick a language for faster translations.',
    replayButton: 'Replay',
    copyButton: 'Copy',
    copiedButton: 'Copied',
    muteButton: 'Mute',
    unmuteButton: 'Unmute',
    speakNowEnglishOnly: 'Speak now in English...',
    speakNowPunjabiOnly: 'Speak now in Punjabi...',
    speakOnlyEnglish: 'Speak only in English',
    speakOnlyPunjabi: 'Speak only in Punjabi',
    wakingUp: 'Waking up the translation server (can take up to a minute after inactivity)...',
    stopRecording: 'Stop Recording',
    translatingBtn: 'Translating...',
    startVoice: 'Start Voice Translation',
    typePlaceholder: 'Type in English or Punjabi...',
    translateBtn: 'Translate',
    typeInstead: 'Type Instead',
    speakInstead: 'Speak Instead',
    back: 'Back',
    resetButton: 'Reset',
    detectedSuffix: '(detected)',
    translationLabel: 'Translation',
    listeningPunjabi: 'Listening in Punjabi...',
    listeningEnglish: 'Listening in English...',
    voiceStartFailed: 'Failed to start voice recognition',
    processingSpeech: 'Processing your speech...',
    detectingLanguage: 'Detecting language...',
    translationErrorTitle: 'Translation Error',
    translationErrorMessage: 'Failed to translate. Please try again.',
    micPermissionTitle: 'Microphone Permission',
    micPermissionMessage: 'This app needs access to your microphone for voice translation',
    askLater: 'Ask Me Later',
    cancel: 'Cancel',
    ok: 'OK',
    permissionDeniedTitle: 'Permission Denied',
    permissionDeniedMessage: 'Microphone permission is required for voice translation',
    speechFailedFallback: 'Speech recognition failed',
    sttSectionTitle: 'Speech Recognition Language',
    sttHint:
      'Android can only listen for one language at a time. "Auto" guesses based on the last detected language — pick a specific one if it keeps mishearing you.',
    autoAdaptive: 'Auto (adaptive)',
    englishOnly: 'English Only',
    punjabiOnly: 'Punjabi Only',
    voiceSelectionTitle: 'Voice Selection',
    englishAccentTitle: 'English Accent',
    englishAccentHint:
      "English uses your device's own voice when it has one for the chosen accent and male/female voice (instant). Otherwise a high-quality online voice is used.",
    accentNames: {'en-US': 'American', 'en-GB': 'British', 'en-AU': 'Australian', 'en-CA': 'Canadian'},
    selectAccent: 'Select Accent',
    presetPhrases: 'Preset Phrases',
    accentLabel: name => `${name} Accent`,
    darkModeTitle: 'Dark Mode',
    darkModeOn: 'On',
    darkModeOff: 'Off',
    appLanguageTitle: 'App Language',
    femalePremium: 'Female (Premium)',
    malePremium: 'Male (Premium)',
    testVoiceTitle: 'Test Punjabi Voice',
    testEnglishVoiceTitle: 'Test English Voice',
    customVoiceTitle: 'Type Your Own Words',
    customVoicePlaceholder: 'Type what you want the voice to say...',
    speakEnglishVoice: 'English Voice',
    speakPunjabiVoice: 'Punjabi Voice',
    deleteEntry: 'Delete',
    genderSectionTitle: 'Speaker Gender (for English→Punjabi)',
    genderHint:
      'Punjabi verb forms change based on the speaker\'s gender (e.g. "I am tired" / "I forgot"). Pick yours so these phrases translate correctly - this only affects English-to-Punjabi translation.',
    genderMale: 'Male',
    genderFemale: 'Female',
    historyTitle: 'Translation History',
    historyEmpty: 'Your translations will appear here.',
    clearHistory: 'Clear History',
    translating: (src, tgt) => `Translating ${src} → ${tgt}...`,
    speaking: tgt => `Speaking ${tgt}...`,
    translationCompleteMsg: tgt => `${tgt} translation complete!`,
    speechError: msg => `Error: ${msg}`,
    translationFailed: err => `Translation failed: ${err}`,
    ttsFailed: err => `TTS failed: ${err}`,
    lowConfidenceWarning: score => `This translation scored low-confidence (${score}) - please double check it.`,
    numeralUncertainWarning: 'A number in your speech may have been misheard - please double check it.',
    nameUncertainWarning: 'A name in this translation may be missing - please double check it.',
    flagButton: 'Report this translation',
    flagSent: 'Thanks - this translation was flagged for review.',
    flagFailed: 'Could not send feedback, please check your connection.',
    scanPhoto: 'Scan Photo',
    scanningPhoto: 'Reading text from photo...',
    choosePhotoSourceTitle: 'Scan Photo',
    cameraOption: 'Take Photo',
    galleryOption: 'Choose from Gallery',
    cameraPermissionTitle: 'Camera Permission',
    cameraPermissionMessage: 'This app needs access to your camera to scan and translate text from photos',
    galleryPermissionTitle: 'Photo Gallery Permission',
    galleryPermissionMessage: 'This app needs access to your photos to scan and translate text from a picture',
    ocrNoTextFound: 'No text found in the photo. Try again with clearer lighting/focus.',
    ocrFailed: err => `Could not read text from photo: ${err}`,
    documentOption: 'Translate Document',
    choosePdfOption: 'Choose PDF File',
    processingDocument: 'Recreating document with translated text...',
    documentFailed: err => `Could not recreate the document: ${err}`,
    documentResultTitle: 'Translated Document',
    documentFidelityNote: 'Layout is approximately recreated - complex documents may not be pixel-perfect.',
    saveAction: 'Save',
    shareAction: 'Share',
    printAction: 'Print',
    documentSaved: 'Saved.',
    documentSaveFailed: err => `Could not save: ${err}`,
    documentPrintFailed: err => `Could not print: ${err}`,
    digitalDocTitle: 'Digital Document',
    digitizingDocument: 'Creating a digital copy of the document...',
    digitizeFailed: err => `Could not create a digital copy of the document: ${err}`,
    translatedVersion: 'Translated',
    originalVersion: 'Original',
    saveToPhotos: 'Save to Photos',
    savePdf: 'Save PDF / Drive',
  },
  pa: {
    appTitle: 'ePunjabi',
    topBarSubtitle: 'AI ਅਨੁਵਾਦ ਇੰਜਿਨ',
    openMenu: 'ਮੀਨੂ ਖੋਲ੍ਹੋ',
    menuHeader: 'ਮੀਨੂ',
    menuHome: 'ਅਨੁਵਾਦ ਕਰੋ',
    menuSettings: 'ਸੈਟਿੰਗਾਂ',
    menuHistory: 'ਇਤਿਹਾਸ',
    ready: 'ਵੌਇਸ ਅਨੁਵਾਦ ਲਈ ਤਿਆਰ',
    listening: 'ਸੁਣ ਰਿਹਾ ਹੈ...',
    inputting: 'ਦਰਜ ਹੋ ਰਿਹਾ ਹੈ...',
    speakNow: 'ਹੁਣ ਅੰਗਰੇਜ਼ੀ ਜਾਂ ਪੰਜਾਬੀ ਵਿੱਚ ਬੋਲੋ...',
    tapAndSpeak: 'ਸਮਾਰਟ ਪਛਾਣ: ਅੰਗਰੇਜ਼ੀ ਜਾਂ ਪੰਜਾਬੀ ਬੋਲੋ',
    modeSwitchEnglish: 'ਅੰਗਰੇਜ਼ੀ',
    modeSwitchAuto: 'ਆਟੋ',
    modeSwitchPunjabi: 'ਪੰਜਾਬੀ',
    autoSlowerNote: 'ਆਟੋ ਪਛਾਣ ਨਾਲ ਇੱਕ-ਦੋ ਸਕਿੰਟ ਵੱਧ ਲੱਗਦੇ ਹਨ। ਤੇਜ਼ ਅਨੁਵਾਦ ਲਈ ਭਾਸ਼ਾ ਚੁਣੋ।',
    replayButton: 'ਦੁਬਾਰਾ ਸੁਣੋ',
    copyButton: 'ਕਾਪੀ ਕਰੋ',
    copiedButton: 'ਕਾਪੀ ਹੋ ਗਿਆ',
    muteButton: 'ਆਵਾਜ਼ ਬੰਦ',
    unmuteButton: 'ਆਵਾਜ਼ ਚਾਲੂ',
    speakNowEnglishOnly: 'ਹੁਣ ਸਿਰਫ਼ ਅੰਗਰੇਜ਼ੀ ਵਿੱਚ ਬੋਲੋ...',
    speakNowPunjabiOnly: 'ਹੁਣ ਸਿਰਫ਼ ਪੰਜਾਬੀ ਵਿੱਚ ਬੋਲੋ...',
    speakOnlyEnglish: 'ਸਿਰਫ਼ ਅੰਗਰੇਜ਼ੀ ਵਿੱਚ ਬੋਲੋ',
    speakOnlyPunjabi: 'ਸਿਰਫ਼ ਪੰਜਾਬੀ ਵਿੱਚ ਬੋਲੋ',
    wakingUp: 'ਅਨੁਵਾਦ ਸਰਵਰ ਜਾਗ ਰਿਹਾ ਹੈ (ਨਾ-ਸਰਗਰਮੀ ਤੋਂ ਬਾਅਦ ਇੱਕ ਮਿੰਟ ਤੱਕ ਲੱਗ ਸਕਦਾ ਹੈ)...',
    stopRecording: 'ਰਿਕਾਰਡਿੰਗ ਬੰਦ ਕਰੋ',
    translatingBtn: 'ਅਨੁਵਾਦ ਹੋ ਰਿਹਾ ਹੈ...',
    startVoice: 'ਵੌਇਸ ਅਨੁਵਾਦ ਸ਼ੁਰੂ ਕਰੋ',
    typePlaceholder: 'ਅੰਗਰੇਜ਼ੀ ਜਾਂ ਪੰਜਾਬੀ ਵਿੱਚ ਲਿਖੋ...',
    translateBtn: 'ਅਨੁਵਾਦ ਕਰੋ',
    typeInstead: 'ਟਾਈਪ ਕਰੋ',
    speakInstead: 'ਬੋਲੋ',
    back: 'ਪਿੱਛੇ',
    resetButton: 'ਨਵਾਂ ਅਨੁਵਾਦ',
    detectedSuffix: '(ਪਛਾਣਿਆ ਗਿਆ)',
    translationLabel: 'ਅਨੁਵਾਦ',
    listeningPunjabi: 'ਪੰਜਾਬੀ ਵਿੱਚ ਸੁਣ ਰਿਹਾ ਹੈ...',
    listeningEnglish: 'ਅੰਗਰੇਜ਼ੀ ਵਿੱਚ ਸੁਣ ਰਿਹਾ ਹੈ...',
    voiceStartFailed: 'ਵੌਇਸ ਪਛਾਣ ਸ਼ੁਰੂ ਕਰਨ ਵਿੱਚ ਅਸਫਲ',
    processingSpeech: 'ਤੁਹਾਡੀ ਆਵਾਜ਼ ਦੀ ਪ੍ਰਕਿਰਿਆ ਹੋ ਰਹੀ ਹੈ...',
    detectingLanguage: 'ਭਾਸ਼ਾ ਦੀ ਪਛਾਣ ਹੋ ਰਹੀ ਹੈ...',
    translationErrorTitle: 'ਅਨੁਵਾਦ ਗਲਤੀ',
    translationErrorMessage: 'ਅਨੁਵਾਦ ਕਰਨ ਵਿੱਚ ਅਸਫਲ। ਕਿਰਪਾ ਕਰਕੇ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।',
    micPermissionTitle: 'ਮਾਈਕ੍ਰੋਫ਼ੋਨ ਦੀ ਇਜਾਜ਼ਤ',
    micPermissionMessage: 'ਇਸ ਐਪ ਨੂੰ ਵੌਇਸ ਅਨੁਵਾਦ ਲਈ ਤੁਹਾਡੇ ਮਾਈਕ੍ਰੋਫ਼ੋਨ ਦੀ ਲੋੜ ਹੈ',
    askLater: 'ਬਾਅਦ ਵਿੱਚ ਪੁੱਛੋ',
    cancel: 'ਰੱਦ ਕਰੋ',
    ok: 'ਠੀਕ ਹੈ',
    permissionDeniedTitle: 'ਇਜਾਜ਼ਤ ਨਾਮਨਜ਼ੂਰ',
    permissionDeniedMessage: 'ਵੌਇਸ ਅਨੁਵਾਦ ਲਈ ਮਾਈਕ੍ਰੋਫ਼ੋਨ ਦੀ ਇਜਾਜ਼ਤ ਲੋੜੀਂਦੀ ਹੈ',
    speechFailedFallback: 'ਸਪੀਚ ਪਛਾਣ ਅਸਫਲ ਹੋਈ',
    sttSectionTitle: 'ਸਪੀਚ ਪਛਾਣ ਭਾਸ਼ਾ',
    sttHint:
      'ਐਂਡਰਾਇਡ ਇੱਕ ਸਮੇਂ ਵਿੱਚ ਸਿਰਫ਼ ਇੱਕ ਭਾਸ਼ਾ ਹੀ ਸੁਣ ਸਕਦਾ ਹੈ। "ਆਟੋ" ਆਖਰੀ ਪਛਾਣੀ ਗਈ ਭਾਸ਼ਾ ਦੇ ਆਧਾਰ ਤੇ ਅੰਦਾਜ਼ਾ ਲਗਾਉਂਦਾ ਹੈ — ਜੇ ਇਹ ਗਲਤ ਸਮਝਦਾ ਰਹੇ ਤਾਂ ਕੋਈ ਖਾਸ ਭਾਸ਼ਾ ਚੁਣੋ।',
    autoAdaptive: 'ਆਟੋ (ਅਨੁਕੂਲ)',
    englishOnly: 'ਸਿਰਫ਼ ਅੰਗਰੇਜ਼ੀ',
    punjabiOnly: 'ਸਿਰਫ਼ ਪੰਜਾਬੀ',
    voiceSelectionTitle: 'ਆਵਾਜ਼ ਦੀ ਚੋਣ',
    englishAccentTitle: 'ਅੰਗਰੇਜ਼ੀ ਲਹਿਜਾ',
    englishAccentHint:
      'ਜੇ ਤੁਹਾਡੇ ਡਿਵਾਈਸ ਕੋਲ ਚੁਣੇ ਲਹਿਜੇ ਅਤੇ ਮਰਦ/ਔਰਤ ਲਈ ਆਪਣੀ ਆਵਾਜ਼ ਹੈ ਤਾਂ ਅੰਗਰੇਜ਼ੀ ਉਸ ਨਾਲ ਬੋਲੀ ਜਾਂਦੀ ਹੈ (ਤੁਰੰਤ)। ਨਹੀਂ ਤਾਂ ਇੱਕ ਉੱਚ-ਗੁਣਵੱਤਾ ਵਾਲੀ ਔਨਲਾਈਨ ਆਵਾਜ਼ ਵਰਤੀ ਜਾਂਦੀ ਹੈ।',
    accentNames: {'en-US': 'ਅਮਰੀਕੀ', 'en-GB': 'ਬ੍ਰਿਟਿਸ਼', 'en-AU': 'ਆਸਟ੍ਰੇਲੀਅਨ', 'en-CA': 'ਕੈਨੇਡੀਅਨ'},
    selectAccent: 'ਲਹਿਜਾ ਚੁਣੋ',
    presetPhrases: 'ਤਿਆਰ ਵਾਕ',
    accentLabel: name => `${name} ਲਹਿਜਾ`,
    darkModeTitle: 'ਡਾਰਕ ਮੋਡ',
    darkModeOn: 'ਚਾਲੂ',
    darkModeOff: 'ਬੰਦ',
    appLanguageTitle: 'ਐਪ ਦੀ ਭਾਸ਼ਾ',
    femalePremium: 'ਔਰਤ (ਪ੍ਰੀਮੀਅਮ)',
    malePremium: 'ਮਰਦ (ਪ੍ਰੀਮੀਅਮ)',
    testVoiceTitle: 'ਪੰਜਾਬੀ ਆਵਾਜ਼ ਦੀ ਜਾਂਚ ਕਰੋ',
    testEnglishVoiceTitle: 'ਅੰਗਰੇਜ਼ੀ ਆਵਾਜ਼ ਦੀ ਜਾਂਚ ਕਰੋ',
    customVoiceTitle: 'ਆਪਣੇ ਸ਼ਬਦ ਲਿਖੋ',
    customVoicePlaceholder: 'ਲਿਖੋ ਕਿ ਆਵਾਜ਼ ਕੀ ਬੋਲੇ...',
    speakEnglishVoice: 'ਅੰਗਰੇਜ਼ੀ ਆਵਾਜ਼',
    speakPunjabiVoice: 'ਪੰਜਾਬੀ ਆਵਾਜ਼',
    deleteEntry: 'ਮਿਟਾਓ',
    genderSectionTitle: 'ਬੋਲਣ ਵਾਲੇ ਦਾ ਲਿੰਗ (ਅੰਗਰੇਜ਼ੀ→ਪੰਜਾਬੀ ਲਈ)',
    genderHint:
      'ਪੰਜਾਬੀ ਕਿਰਿਆ ਰੂਪ ਬੋਲਣ ਵਾਲੇ ਦੇ ਲਿੰਗ ਤੇ ਨਿਰਭਰ ਕਰਦੇ ਹਨ (ਜਿਵੇਂ "ਮੈਂ ਥੱਕ ਗਿਆ/ਗਈ")। ਆਪਣਾ ਚੁਣੋ ਤਾਂ ਜੋ ਇਹ ਵਾਕ ਸਹੀ ਅਨੁਵਾਦ ਹੋਣ - ਇਹ ਸਿਰਫ਼ ਅੰਗਰੇਜ਼ੀ ਤੋਂ ਪੰਜਾਬੀ ਅਨੁਵਾਦ ਤੇ ਅਸਰ ਪਾਉਂਦਾ ਹੈ।',
    genderMale: 'ਮਰਦ',
    genderFemale: 'ਔਰਤ',
    historyTitle: 'ਅਨੁਵਾਦ ਇਤਿਹਾਸ',
    historyEmpty: 'ਤੁਹਾਡੇ ਅਨੁਵਾਦ ਇੱਥੇ ਦਿਖਾਈ ਦੇਣਗੇ।',
    clearHistory: 'ਇਤਿਹਾਸ ਮਿਟਾਓ',
    translating: (src, tgt) => `${src} ਤੋਂ ${tgt} ਵਿੱਚ ਅਨੁਵਾਦ ਹੋ ਰਿਹਾ ਹੈ...`,
    speaking: tgt => `${tgt} ਬੋਲ ਰਿਹਾ ਹੈ...`,
    translationCompleteMsg: tgt => `${tgt} ਅਨੁਵਾਦ ਪੂਰਾ ਹੋ ਗਿਆ!`,
    speechError: msg => `ਗਲਤੀ: ${msg}`,
    translationFailed: err => `ਅਨੁਵਾਦ ਅਸਫਲ: ${err}`,
    ttsFailed: err => `TTS ਅਸਫਲ: ${err}`,
    lowConfidenceWarning: score => `ਇਸ ਅਨੁਵਾਦ ਦਾ ਭਰੋਸਾ ਘੱਟ ਹੈ (${score}) - ਕਿਰਪਾ ਕਰਕੇ ਦੁਬਾਰਾ ਜਾਂਚ ਕਰੋ।`,
    numeralUncertainWarning: 'ਤੁਹਾਡੀ ਬੋਲੀ ਵਿੱਚ ਕੋਈ ਨੰਬਰ ਗਲਤ ਸੁਣਿਆ ਹੋ ਸਕਦਾ ਹੈ - ਕਿਰਪਾ ਕਰਕੇ ਦੁਬਾਰਾ ਜਾਂਚ ਕਰੋ।',
    nameUncertainWarning: 'ਇਸ ਅਨੁਵਾਦ ਵਿੱਚ ਕੋਈ ਨਾਮ ਗੁੰਮ ਹੋ ਸਕਦਾ ਹੈ - ਕਿਰਪਾ ਕਰਕੇ ਦੁਬਾਰਾ ਜਾਂਚ ਕਰੋ।',
    flagButton: 'ਇਸ ਅਨੁਵਾਦ ਦੀ ਰਿਪੋਰਟ ਕਰੋ',
    flagSent: 'ਧੰਨਵਾਦ - ਇਹ ਅਨੁਵਾਦ ਸਮੀਖਿਆ ਲਈ ਭੇਜ ਦਿੱਤਾ ਗਿਆ ਹੈ।',
    flagFailed: 'ਫੀਡਬੈਕ ਭੇਜੀ ਨਹੀਂ ਜਾ ਸਕੀ, ਕਿਰਪਾ ਕਰਕੇ ਆਪਣਾ ਕਨੈਕਸ਼ਨ ਜਾਂਚੋ।',
    scanPhoto: 'ਫੋਟੋ ਸਕੈਨ ਕਰੋ',
    scanningPhoto: 'ਫੋਟੋ ਤੋਂ ਲਿਖਤ ਪੜ੍ਹੀ ਜਾ ਰਹੀ ਹੈ...',
    choosePhotoSourceTitle: 'ਫੋਟੋ ਸਕੈਨ ਕਰੋ',
    cameraOption: 'ਫੋਟੋ ਖਿੱਚੋ',
    galleryOption: 'ਗੈਲਰੀ ਤੋਂ ਚੁਣੋ',
    cameraPermissionTitle: 'ਕੈਮਰਾ ਇਜਾਜ਼ਤ',
    cameraPermissionMessage: 'ਇਸ ਐਪ ਨੂੰ ਫੋਟੋਆਂ ਤੋਂ ਲਿਖਤ ਸਕੈਨ ਅਤੇ ਅਨੁਵਾਦ ਕਰਨ ਲਈ ਤੁਹਾਡੇ ਕੈਮਰੇ ਦੀ ਲੋੜ ਹੈ',
    galleryPermissionTitle: 'ਫੋਟੋ ਗੈਲਰੀ ਇਜਾਜ਼ਤ',
    galleryPermissionMessage: 'ਇਸ ਐਪ ਨੂੰ ਤਸਵੀਰ ਤੋਂ ਲਿਖਤ ਸਕੈਨ ਅਤੇ ਅਨੁਵਾਦ ਕਰਨ ਲਈ ਤੁਹਾਡੀਆਂ ਫੋਟੋਆਂ ਤੱਕ ਪਹੁੰਚ ਦੀ ਲੋੜ ਹੈ',
    ocrNoTextFound: 'ਫੋਟੋ ਵਿੱਚ ਕੋਈ ਲਿਖਤ ਨਹੀਂ ਮਿਲੀ। ਸਾਫ਼ ਰੌਸ਼ਨੀ/ਫੋਕਸ ਨਾਲ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।',
    ocrFailed: err => `ਫੋਟੋ ਤੋਂ ਲਿਖਤ ਨਹੀਂ ਪੜ੍ਹੀ ਜਾ ਸਕੀ: ${err}`,
    documentOption: 'ਦਸਤਾਵੇਜ਼ ਦਾ ਅਨੁਵਾਦ ਕਰੋ',
    choosePdfOption: 'PDF ਫਾਈਲ ਚੁਣੋ',
    processingDocument: 'ਅਨੁਵਾਦਿਤ ਲਿਖਤ ਨਾਲ ਦਸਤਾਵੇਜ਼ ਦੁਬਾਰਾ ਬਣਾਇਆ ਜਾ ਰਿਹਾ ਹੈ...',
    documentFailed: err => `ਦਸਤਾਵੇਜ਼ ਦੁਬਾਰਾ ਨਹੀਂ ਬਣਾਇਆ ਜਾ ਸਕਿਆ: ${err}`,
    documentResultTitle: 'ਅਨੁਵਾਦਿਤ ਦਸਤਾਵੇਜ਼',
    documentFidelityNote: 'ਲੇਆਉਟ ਲਗਭਗ ਦੁਬਾਰਾ ਬਣਾਇਆ ਗਿਆ ਹੈ - ਗੁੰਝਲਦਾਰ ਦਸਤਾਵੇਜ਼ ਪਿਕਸਲ-ਸਟੀਕ ਨਹੀਂ ਹੋ ਸਕਦੇ।',
    saveAction: 'ਸੰਭਾਲੋ',
    shareAction: 'ਸਾਂਝਾ ਕਰੋ',
    printAction: 'ਪ੍ਰਿੰਟ ਕਰੋ',
    documentSaved: 'ਸੰਭਾਲਿਆ ਗਿਆ।',
    documentSaveFailed: err => `ਸੰਭਾਲਿਆ ਨਹੀਂ ਜਾ ਸਕਿਆ: ${err}`,
    documentPrintFailed: err => `ਪ੍ਰਿੰਟ ਨਹੀਂ ਹੋ ਸਕਿਆ: ${err}`,
    digitalDocTitle: 'ਡਿਜੀਟਲ ਦਸਤਾਵੇਜ਼',
    digitizingDocument: 'ਦਸਤਾਵੇਜ਼ ਦੀ ਡਿਜੀਟਲ ਕਾਪੀ ਬਣਾਈ ਜਾ ਰਹੀ ਹੈ...',
    digitizeFailed: err => `ਦਸਤਾਵੇਜ਼ ਦੀ ਡਿਜੀਟਲ ਕਾਪੀ ਨਹੀਂ ਬਣ ਸਕੀ: ${err}`,
    translatedVersion: 'ਅਨੁਵਾਦਿਤ',
    originalVersion: 'ਅਸਲ',
    saveToPhotos: 'ਫੋਟੋਆਂ ਵਿੱਚ ਸੰਭਾਲੋ',
    savePdf: 'PDF / ਡਰਾਈਵ ਵਿੱਚ ਸੰਭਾਲੋ',
  },
};

interface HistoryEntry {
  source: string;
  translation: string;
  targetLang: 'en' | 'pa';
  time: number;
}

// Kept on the device only (localStorage on web).
const HISTORY_STORAGE_KEY = 'translation_history';
const HISTORY_MAX_ENTRIES = 100;
const VOICE_GENDER_STORAGE_KEY = 'tts_voice_gender';
const ENGLISH_ACCENT_STORAGE_KEY = 'tts_english_accent';
const ENGLISH_ACCENTS: EnglishAccent[] = ['en-US', 'en-GB', 'en-AU', 'en-CA'];
const ACCENT_FLAGS: Record<EnglishAccent, number | string> = {
  'en-US': flagUS,
  'en-GB': flagGB,
  'en-AU': flagAU,
  'en-CA': flagCA,
};
const imageSource = (asset: number | string) => (typeof asset === 'string' ? {uri: asset} : asset);

// ---- Theme (light/dark) -----------------------------------------------
// A small token palette instead of hardcoded hex values throughout the
// stylesheet, so the whole UI can flip between a clean light look and a
// deep, glow-accented dark/"futuristic AI" look via one flag.
interface ThemeColors {
  background: string;
  surface: string;
  surfaceAlt: string;
  border: string;
  textPrimary: string;
  textSecondary: string;
  accent: string;
  accentSoft: string;
  success: string;
  successSoft: string;
  danger: string;
  dangerSoft: string;
  warning: string;
  overlay: string;
}

const lightTheme: ThemeColors = {
  background: '#F1F3FB',
  surface: '#FFFFFF',
  surfaceAlt: '#F5F6FC',
  border: '#E3E6F3',
  textPrimary: '#14172B',
  textSecondary: '#666C85',
  accent: '#4285F4',
  accentSoft: '#E8F0FE',
  success: '#0FA968',
  successSoft: '#E7F9F1',
  danger: '#E5484D',
  dangerSoft: '#FCEAEB',
  warning: '#DC8A00',
  overlay: 'rgba(12,14,26,0.45)',
};

const darkTheme: ThemeColors = {
  background: '#080A14',
  surface: '#131629',
  surfaceAlt: '#191D34',
  border: '#272C48',
  textPrimary: '#EEF0FA',
  textSecondary: '#9298B8',
  accent: '#5B9DFF',
  accentSoft: '#1C3559',
  success: '#2FD98A',
  successSoft: '#123527',
  danger: '#FF6B70',
  dangerSoft: '#3A1E22',
  warning: '#FFC15E',
  overlay: 'rgba(0,0,0,0.65)',
};

const DARK_MODE_STORAGE_KEY = 'ui_dark_mode';

const TranslationAppMobile = (): JSX.Element => {
  const [inputText, setInputText] = useState('');
  const [translatedText, setTranslatedText] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [isListening, setIsListening] = useState(false);
  const [isProcessingSpeech, setIsProcessingSpeech] = useState(false);
  const [status, setStatus] = useState('Ready for voice translation');
  const [selectedVoice, setSelectedVoice] = useState('pa-IN-Wavenet-A');
  const [englishAccent, setEnglishAccent] = useState<EnglishAccent>('en-US');
  const [accentPickerVisible, setAccentPickerVisible] = useState(false);
  const [accentChosen, setAccentChosen] = useState(false);
  const [englishPresetsOpen, setEnglishPresetsOpen] = useState(false);
  const [punjabiPresetsOpen, setPunjabiPresetsOpen] = useState(false);
  const [customVoiceText, setCustomVoiceText] = useState('');
  const [inputMode, setInputMode] = useState<'voice' | 'text'>('voice');
  const [typedText, setTypedText] = useState('');
  // Starts as 'pa', not 'en': this only affects the FIRST on-device-fallback
  // voice attempt in 'auto' STT mode (see startOnDeviceVoiceRecognition
  // below), before any real language has ever been detected - defaulting to
  // English there forced the browser's native speech recognizer to listen
  // for English phonetics on a user's first (possibly Punjabi) utterance,
  // mangling it into English-sounding text that then "detected" as English.
  // Matches the same asymmetric bias already used server-side (see
  // detect_spoken_language's docstring in ai_backend_server.py): a wrong
  // Punjabi guess is far cheaper than a wrong English guess for this app.
  const [inputLanguage, setInputLanguage] = useState('pa');
  const [outputLanguage, setOutputLanguage] = useState('pa');
  const [sttLanguageMode, setSttLanguageMode] = useState<'auto' | 'en-US' | 'pa-IN'>('auto');
  const [speakerGender, setSpeakerGender] = useState<'m' | 'f'>('m');
  const [menuVisible, setMenuVisible] = useState(false);
  const [activeScreen, setActiveScreen] = useState<'home' | 'settings' | 'history'>('home');
  const [uiLanguage, setUiLanguage] = useState<UiLang>('en');
  const [history, setHistory] = useState<HistoryEntry[]>([]);
  const [feedbackState, setFeedbackState] = useState<'idle' | 'sending' | 'sent'>('idle');
  const [isScanningPhoto, setIsScanningPhoto] = useState(false);
  const [digitalDoc, setDigitalDoc] = useState<DigitalDocument | null>(null);
  const [digitalDocView, setDigitalDocView] = useState<'translated' | 'original'>('translated');
  const [isDigitizing, setIsDigitizing] = useState(false);
  const digitizeIdRef = useRef(0);
  const [isProcessingDocument, setIsProcessingDocument] = useState(false);
  const [documentResult, setDocumentResult] = useState<LocalDocumentResult | null>(null);
  const [documentLocalPath, setDocumentLocalPath] = useState<string | null>(null);
  const [isDarkMode, setIsDarkMode] = useState(false);
  const uiLanguageRef = useRef<UiLang>('en');
  // Tracks the current translation's target language so the tts-start/
  // tts-finish listeners below (registered once on mount) can report the
  // correct language instead of always assuming Punjabi - translation is
  // bidirectional (auto-detected English<->Punjabi), not English-to-Punjabi
  // only.
  const outputLanguageRef = useRef<'en' | 'pa'>('pa');
  // Bumped at the start of every translateAndSpeak() call - lets the
  // fire-and-forget background confidence check (which can resolve well
  // after the user has moved on to a new translation) confirm it's still
  // the latest request before overwriting `status` with its warning.
  const translationRequestIdRef = useRef(0);
  const [isMuted, setIsMuted] = useState(false);
  // 'current' for the live translation card, otherwise the history entry's time.
  const [copiedKey, setCopiedKey] = useState<'current' | number | null>(null);
  const copiedTimerRef = useRef<ReturnType<typeof setTimeout> | null>(null);
  // Read inside the async speak loop, which would otherwise see a stale isMuted.
  const mutedRef = useRef(false);

  const theme = isDarkMode ? darkTheme : lightTheme;
  const styles = useMemo(() => createStyles(theme), [theme]);

  const setDarkMode = (enabled: boolean) => {
    setIsDarkMode(enabled);
    AsyncStorage.setItem(DARK_MODE_STORAGE_KEY, enabled ? '1' : '0').catch(() => {
      // Non-fatal: preference just won't persist across app restarts.
    });
  };

  const toggleDarkMode = () => setDarkMode(!isDarkMode);

  useEffect(() => {
    uiLanguageRef.current = uiLanguage;
  }, [uiLanguage]);

  useEffect(() => {
    AsyncStorage.getItem(DARK_MODE_STORAGE_KEY)
      .then(stored => {
        if (stored) {
          setIsDarkMode(stored === '1');
        }
      })
      .catch(() => {
        // Fall back to the light-theme default set above.
      });
    AsyncStorage.getItem(HISTORY_STORAGE_KEY)
      .then(stored => {
        if (stored) {
          setHistory(JSON.parse(stored));
        }
      })
      .catch(() => {});
    AsyncStorage.getItem(VOICE_GENDER_STORAGE_KEY)
      .then(stored => {
        if (stored === 'm' || stored === 'f') {
          currentVoiceGender = stored;
          setSelectedVoice(stored === 'm' ? 'pa-IN-Wavenet-B' : 'pa-IN-Wavenet-A');
        }
      })
      .catch(() => {});
    AsyncStorage.getItem(ENGLISH_ACCENT_STORAGE_KEY)
      .then(stored => {
        if (stored && ENGLISH_ACCENTS.includes(stored as EnglishAccent)) {
          currentEnglishAccent = stored as EnglishAccent;
          setEnglishAccent(stored as EnglishAccent);
          setAccentChosen(true);
        }
      })
      .catch(() => {});
  }, []);

  const chooseEnglishAccent = (accent: EnglishAccent) => {
    currentEnglishAccent = accent;
    setEnglishAccent(accent);
    setAccentChosen(true);
    AsyncStorage.setItem(ENGLISH_ACCENT_STORAGE_KEY, accent).catch(() => {});
  };

  const chooseVoice = (voice: string) => {
    const gender = voice === 'pa-IN-Wavenet-B' ? 'm' : 'f';
    currentVoiceGender = gender;
    setSelectedVoice(voice);
    AsyncStorage.setItem(VOICE_GENDER_STORAGE_KEY, gender).catch(() => {});
  };

  const speakTest = (text: string, language: 'en' | 'pa') => {
    if (!text.trim()) {
      return;
    }
    stopAllSpeech();
    primeWebAudio();
    speakTranslation(text.trim(), language);
  };

  const saveHistory = (entries: HistoryEntry[]) => {
    setHistory(entries);
    AsyncStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(entries)).catch(() => {});
  };

  const addToHistory = (entry: HistoryEntry) => {
    setHistory(prev => {
      const next = [entry, ...prev].slice(0, HISTORY_MAX_ENTRIES);
      AsyncStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(next)).catch(() => {});
      return next;
    });
  };

  const LANGUAGE_NAMES = LANGUAGE_NAME_MAP[uiLanguage];
  const T = UI_STRINGS[uiLanguage];

  const chooseUiLanguage = (next: UiLang) => {
    setUiLanguage(next);
    if (!isLoading && !isListening && !translatedText) {
      setStatus(UI_STRINGS[next].ready);
    }
  };

  const toggleUiLanguage = () => chooseUiLanguage(uiLanguage === 'en' ? 'pa' : 'en');

  const menuItems: {key: typeof activeScreen; label: string; icon: string}[] = [
    {key: 'home', label: T.menuHome, icon: 'translate'},
    {key: 'settings', label: T.menuSettings, icon: 'settings'},
    {key: 'history', label: T.menuHistory, icon: 'history'},
  ];

  const navigateTo = (screen: typeof activeScreen) => {
    setActiveScreen(screen);
    setMenuVisible(false);
  };

  useEffect(() => {
    requestMicrophonePermission();
    initializeVoice();
    initializeTts();

    loadPersistedBackendUrl().then(warmUpBackend);
    loadPersistedApiKey();

    return () => {
      Voice.destroy().then(Voice.removeAllListeners);
      Tts.removeAllListeners('tts-start');
      Tts.removeAllListeners('tts-finish');
      Tts.removeAllListeners('tts-cancel');
    };
  }, []);



  const initializeTts = () => {
    Tts.setDefaultLanguage('pa-IN').catch(() => {
      // Falls back to the device default if pa-IN voice data isn't installed
    });
    Tts.addEventListener('tts-start', () => {
      const strings = UI_STRINGS[uiLanguageRef.current];
      setStatus(strings.speaking(LANGUAGE_NAME_MAP[uiLanguageRef.current][outputLanguageRef.current]));
    });
    Tts.addEventListener('tts-finish', () => {
      const strings = UI_STRINGS[uiLanguageRef.current];
      setStatus(strings.translationCompleteMsg(LANGUAGE_NAME_MAP[uiLanguageRef.current][outputLanguageRef.current]));
    });
    Tts.addEventListener('tts-cancel', () => setStatus(UI_STRINGS[uiLanguageRef.current].ready));
    Tts.getInitStatus()
      .then(loadDeviceVoices)
      .catch(() => {});
  };

  const requestMicrophonePermission = async () => {
    if (Platform.OS === 'android') {
      try {
        const strings = UI_STRINGS[uiLanguageRef.current];
        const granted = await PermissionsAndroid.request(
          PermissionsAndroid.PERMISSIONS.RECORD_AUDIO,
          {
            title: strings.micPermissionTitle,
            message: strings.micPermissionMessage,
            buttonNeutral: strings.askLater,
            buttonNegative: strings.cancel,
            buttonPositive: strings.ok,
          },
        );
        if (granted !== PermissionsAndroid.RESULTS.GRANTED) {
          Alert.alert(strings.permissionDeniedTitle, strings.permissionDeniedMessage);
        }
      } catch (err) {
        console.warn(err);
      }
    }
  };

  // Requested lazily (only when the user taps "Scan Photo"), unlike the
  // microphone permission above which is requested eagerly on launch -
  // camera use is occasional/optional, so there's no need to prompt upfront.
  const requestCameraPermission = async (): Promise<boolean> => {
    if (Platform.OS !== 'android') {
      return true;
    }
    try {
      const strings = UI_STRINGS[uiLanguageRef.current];
      const granted = await PermissionsAndroid.request(
        PermissionsAndroid.PERMISSIONS.CAMERA,
        {
          title: strings.cameraPermissionTitle,
          message: strings.cameraPermissionMessage,
          buttonNeutral: strings.askLater,
          buttonNegative: strings.cancel,
          buttonPositive: strings.ok,
        },
      );
      if (granted !== PermissionsAndroid.RESULTS.GRANTED) {
        Alert.alert(strings.permissionDeniedTitle, strings.permissionDeniedMessage);
        return false;
      }
      return true;
    } catch (err) {
      console.warn(err);
      return false;
    }
  };

  // Requested lazily (only when the user picks "Gallery" from the Scan Photo
  // menu). Android 13+ uses READ_MEDIA_IMAGES; older versions use
  // READ_EXTERNAL_STORAGE (declared with maxSdkVersion=32 in the manifest).
  const requestGalleryPermission = async (): Promise<boolean> => {
    if (Platform.OS !== 'android') {
      return true;
    }
    try {
      const strings = UI_STRINGS[uiLanguageRef.current];
      const permission =
        Platform.Version >= 33
          ? PermissionsAndroid.PERMISSIONS.READ_MEDIA_IMAGES
          : PermissionsAndroid.PERMISSIONS.READ_EXTERNAL_STORAGE;
      const granted = await PermissionsAndroid.request(permission, {
        title: strings.galleryPermissionTitle,
        message: strings.galleryPermissionMessage,
        buttonNeutral: strings.askLater,
        buttonNegative: strings.cancel,
        buttonPositive: strings.ok,
      });
      if (granted !== PermissionsAndroid.RESULTS.GRANTED) {
        Alert.alert(strings.permissionDeniedTitle, strings.permissionDeniedMessage);
        return false;
      }
      return true;
    } catch (err) {
      console.warn(err);
      return false;
    }
  };

  const initializeVoice = () => {
    Voice.onSpeechStart = () => {
      setStatus(UI_STRINGS[uiLanguageRef.current].listening);
    };

    Voice.onSpeechEnd = () => {
      // Auto-detected end of speech: recording has already stopped, so the
      // button should no longer say "Stop Recording" while we transcribe.
      setIsListening(false);
      setIsProcessingSpeech(true);
      setStatus(UI_STRINGS[uiLanguageRef.current].inputting);
    };

    Voice.onSpeechResults = (e) => {
      console.log('SPEECH_RESULTS_DEBUG', JSON.stringify(e));
      setIsProcessingSpeech(false);
      if (e.value && e.value[0]) {
        const spokenText = e.value[0];
        setInputText(spokenText);
        translateAndSpeak(spokenText);
      } else {
        setStatus(UI_STRINGS[uiLanguageRef.current].speechError('no speech recognized'));
      }
    };

    Voice.onSpeechError = (e) => {
      const strings = UI_STRINGS[uiLanguageRef.current];
      setStatus(strings.speechError(e.error?.message || strings.speechFailedFallback));
      setIsListening(false);
      setIsProcessingSpeech(false);
    };
  };

  // Fallback path: Android's on-device speech recognizer. Used only when the
  // local AI backend isn't reachable (see startVoiceRecognition below).
  const startOnDeviceVoiceRecognition = async () => {
    try {
      setIsListening(true);
      setIsProcessingSpeech(false);

      // Adaptive locale: when set to Auto, use whichever language was
      // detected most recently (defaults to English on first use). This
      // improves recognition accuracy since Android's on-device recognizer
      // only supports one locale per session.
      const locale =
        sttLanguageMode === 'auto'
          ? inputLanguage === 'pa'
            ? 'pa-IN'
            : 'en-US'
          : sttLanguageMode;

      setStatus(
        locale === 'pa-IN'
          ? T.listeningPunjabi
          : T.listeningEnglish,
      );
      // NOTE: passing EXTRA_SPEECH_INPUT_COMPLETE_SILENCE_LENGTH_MILLIS /
      // EXTRA_SPEECH_INPUT_POSSIBLY_COMPLETE_SILENCE_LENGTH_MILLIS with a
      // large value (e.g. 5000ms) causes this device's recognizer to create
      // a second, empty "final" segment after the real one, which then
      // overwrites the real transcript before onResults() fires (results
      // come back empty). Use the engine's own defaults instead.
      await Voice.start(locale);
    } catch (error) {
      console.error('Voice start error:', error);
      setStatus(T.voiceStartFailed);
      setIsListening(false);
    }
  };

  const stopOnDeviceVoiceRecognition = async () => {
    try {
      await Voice.stop();
      setIsListening(false);
      setStatus(T.processingSpeech);
    } catch (error) {
      console.error('Voice stop error:', error);
      setIsListening(false);
    }
  };

  // Which engine is handling the recording currently in progress - decided
  // fresh each time recording starts (see startVoiceRecognition).
  const recordingModeRef = useRef<'backend' | 'ondevice'>('ondevice');

  // In Auto mode, send a genuine 'auto' - the backend runs its own
  // decode-free language-ID pass before transcribing, which is far more
  // reliable than reusing whichever language happened to be detected
  // last time (that stale guess could easily be wrong for the CURRENT
  // recording, forcing it through the wrong language-specific model).
  const getLanguageHint = (): 'auto' | 'en' | 'pa' =>
    sttLanguageMode === 'pa-IN' ? 'pa' : sttLanguageMode === 'en-US' ? 'en' : 'auto';

  // Primary path: record raw audio and transcribe it via the local AI
  // backend's Whisper model, which is meaningfully more accurate for Punjabi
  // than Android's built-in recognizer. Falls back to on-device recognition
  // if the backend isn't reachable, decided upfront via a quick health check
  // so we never end up having recorded audio we can't send anywhere.
  const startVoiceRecognition = async () => {
    stopAllSpeech();
    translationRequestIdRef.current += 1;
    primeWebAudio();
    setInputText('');
    setTranslatedText('');
    setIsProcessingSpeech(false);

    warmUpBackend();
    const backendUp = await isBackendReachable();
    if (!backendUp) {
      recordingModeRef.current = 'ondevice';
      await startOnDeviceVoiceRecognition();
      return;
    }

    try {
      recordingModeRef.current = 'backend';
      // LIVE-CONFIRMED BUG (2026-11-26): the "Listening" cue was shown
      // BEFORE awaiting startRecorder(), so a user who starts talking as
      // soon as they see/hear that cue could speak over the native
      // recorder's own startup latency - confirmed via a real production
      // transcript that was missing an entire opening sentence recorded
      // immediately after tapping the mic button. Only cue the user once
      // the recorder has actually started.
      await audioRecorderPlayer.startRecorder(VOICE_RECORDING_PATH);
      liveRecorder
        .startLiveTranscription?.(
          `${getBackendUrl().replace(/^http/, 'ws')}/stt-stream?language=${getLanguageHint()}`,
        )
        .catch(() => {});
      setIsListening(true);
      setStatus(T.listening);
    } catch (error) {
      console.error('Backend audio recording failed to start, falling back to on-device voice:', error);
      recordingModeRef.current = 'ondevice';
      setIsListening(false);
      await startOnDeviceVoiceRecognition();
    }
  };

  const stopVoiceRecognition = async () => {
    primeWebAudio();
    const requestId = translationRequestIdRef.current;
    if (recordingModeRef.current === 'ondevice') {
      await stopOnDeviceVoiceRecognition();
      return;
    }

    try {
      const liveResult = liveRecorder.finishLiveTranscription
        ? liveRecorder.finishLiveTranscription(LIVE_TRANSCRIPT_TIMEOUT_MS)
        : Promise.resolve(null);
      await audioRecorderPlayer.stopRecorder();
      setIsListening(false);
      setIsProcessingSpeech(true);
      setStatus(T.processingSpeech);

      // Sarvam already transcribed the speech while it was recorded; upload only if that failed.
      const live = await liveResult;
      const {transcript, language, numeralUncertain} =
        live && typeof live.transcript === 'string' && live.transcript.trim()
          ? {transcript: live.transcript, language: live.language ?? '', numeralUncertain: false}
          : await transcribeLocalAI(await RNFS.readFile(VOICE_RECORDING_PATH, 'base64'), getLanguageHint());
      if (requestId !== translationRequestIdRef.current) {
        return;
      }
      setIsProcessingSpeech(false);

      if (transcript.trim()) {
        setInputText(transcript);
        translateAndSpeak(transcript, numeralUncertain, language === 'pa' || language === 'en' ? language : undefined);
      } else {
        setStatus(T.speechError('no speech recognized'));
      }
    } catch (error) {
      console.error('Backend transcription failed:', error);
      if (requestId !== translationRequestIdRef.current) {
        return;
      }
      setIsProcessingSpeech(false);
      setStatus(T.speechError(String(error)));
    }
  };

  const toggleInputMode = () => {
    setInputMode(prev => (prev === 'voice' ? 'text' : 'voice'));
    setInputText('');
    setTranslatedText('');
    setTypedText('');
    setStatus(T.ready);
  };

  const submitTypedText = () => {
    primeWebAudio();
    const text = typedText.trim();
    if (!text) {
      return;
    }
    setInputText(text);
    translateAndSpeak(text);
  };

  const resetToButtons = () => {
    // Cancels any pieces still being translated/spoken, then cuts off current speech.
    translationRequestIdRef.current += 1;
    stopAllSpeech();
    setIsLoading(false);
    setIsProcessingSpeech(false);
    setIsScanningPhoto(false);
    setDigitalDoc(null);
    setIsDigitizing(false);
    digitizeIdRef.current += 1;
    setInputText('');
    setTranslatedText('');
    setTypedText('');
    setFeedbackState('idle');
    setStatus(T.ready);
  };

  // Runs OCR on a captured/picked photo, then feeds the recognized text into
  // the same translateAndSpeak flow used by voice/typed input.
  const handlePickedPhoto = async (asset: Asset | undefined) => {
    if (!asset?.base64) {
      return;
    }
    setInputText('');
    setTranslatedText('');
    setDigitalDoc(null);
    setIsScanningPhoto(true);
    setStatus(T.scanningPhoto);
    const requestId = translationRequestIdRef.current;
    try {
      const {text} = await scanPhotoLocalAI(asset.base64, 'auto');
      if (requestId !== translationRequestIdRef.current) {
        return;
      }
      const recognizedText = text.trim();
      if (!recognizedText) {
        setStatus(T.ocrNoTextFound);
        return;
      }
      setIsScanningPhoto(false);
      setInputText(recognizedText);
      createDigitalDocument(asset.base64);
      translateAndSpeak(recognizedText);
    } catch (error) {
      console.error('OCR error:', error);
      if (requestId === translationRequestIdRef.current) {
        setStatus(T.ocrFailed(String(error)));
      }
    } finally {
      setIsScanningPhoto(false);
    }
  };

  // Runs alongside the spoken translation of a scanned photo; shown once ready.
  const createDigitalDocument = async (imageBase64: string) => {
    const id = ++digitizeIdRef.current;
    setDigitalDoc(null);
    setDigitalDocView('translated');
    setIsDigitizing(true);
    try {
      const doc = await digitizeDocumentLocalAI(imageBase64, speakerGender);
      if (id === digitizeIdRef.current) {
        setDigitalDoc(doc);
      }
    } catch (error) {
      console.error('Digitize document error:', error);
      if (id === digitizeIdRef.current) {
        Alert.alert(T.digitizeFailed(String(error)));
      }
    } finally {
      if (id === digitizeIdRef.current) {
        setIsDigitizing(false);
      }
    }
  };

  const writeDigitalPage = async (kind: 'png' | 'pdf') => {
    if (!digitalDoc) {
      return null;
    }
    const name = digitalDocView === 'translated' ? `document_${LANGUAGE_NAMES[digitalDoc.targetLang]}` : 'document';
    const path = `${RNFS.CachesDirectoryPath}/${name.replace(/\s+/g, '_')}_${Date.now()}.${kind}`;
    await RNFS.writeFile(path, digitalDoc[digitalDocView][kind], 'base64');
    return path;
  };

  const saveDigitalToPhotos = async () => {
    try {
      const path = await writeDigitalPage('png');
      if (!path) {
        return;
      }
      if (Platform.OS === 'web') {
        // Browsers have no photo library; the share sheet offers "Save Image" on phones.
        await Share.open({url: `file://${path}`, type: 'image/png', failOnCancel: false});
        return;
      }
      await CameraRoll.save(`file://${path}`, {type: 'photo'});
      Alert.alert(T.documentSaved);
    } catch (error) {
      console.error('Save digital document error:', error);
      Alert.alert(T.documentSaveFailed(String(error)));
    }
  };

  // The share sheet is where Files, Google Drive, email, etc. live on both phones and browsers.
  const saveDigitalPdf = async () => {
    try {
      const path = await writeDigitalPage('pdf');
      if (path) {
        await Share.open({url: `file://${path}`, type: 'application/pdf', failOnCancel: false});
      }
    } catch (error) {
      console.error('Share digital document error:', error);
      Alert.alert(T.documentSaveFailed(String(error)));
    }
  };

  const printDigitalDocument = async () => {
    try {
      if (Platform.OS === 'web') {
        const path = await writeDigitalPage('png');
        if (path) {
          await RNPrint.print({html: `<img src="file://${path}" style="width:100%;" />`});
        }
        return;
      }
      const path = await writeDigitalPage('pdf');
      if (path) {
        await RNPrint.print({filePath: path});
      }
    } catch (error) {
      console.error('Print digital document error:', error);
      Alert.alert(T.documentPrintFailed(String(error)));
    }
  };

  const scanPhotoFromCamera = async () => {
    const granted = await requestCameraPermission();
    if (!granted) {
      return;
    }
    const response = await launchCamera({mediaType: 'photo', includeBase64: true, quality: 0.8});
    if (response.didCancel || response.errorCode) {
      return;
    }
    await handlePickedPhoto(response.assets?.[0]);
  };

  const scanPhotoFromGallery = async () => {
    const granted = await requestGalleryPermission();
    if (!granted) {
      return;
    }
    const response = await launchImageLibrary({mediaType: 'photo', includeBase64: true, quality: 0.8});
    if (response.didCancel || response.errorCode) {
      return;
    }
    await handlePickedPhoto(response.assets?.[0]);
  };

  const startPhotoScan = () => {
    primeWebAudio();
    // On web there's no real OS-level "camera vs gallery" distinction to
    // recreate - a plain file input already makes the browser/OS show its
    // own native chooser (camera, photo library, files, etc. depending on
    // the device), so skip our in-app picker entirely and let the platform
    // handle it the way it already does best.
    if (Platform.OS === 'web') {
      scanPhotoFromGallery();
      return;
    }
    Alert.alert(T.choosePhotoSourceTitle, undefined, [
      {text: T.cameraOption, onPress: () => scanPhotoFromCamera()},
      {text: T.galleryOption, onPress: () => scanPhotoFromGallery()},
      {text: T.cancel, style: 'cancel'},
    ]);
  };

  // --- "Translate Document" feature: recreates a photo/PDF with translated
  // text redrawn in place (see translateDocumentLocalAI above), instead of
  // just extracting plain text like Scan Photo does above. ---

  const handlePickedDocument = async (fileBase64: string, fileType: 'image' | 'pdf') => {
    setDocumentResult(null);
    setDocumentLocalPath(null);
    setIsProcessingDocument(true);
    setStatus(T.processingDocument);
    try {
      const result = await translateDocumentLocalAI(
        fileBase64,
        fileType,
        'auto',
        outputLanguage === 'pa' ? 'pa' : 'en',
        speakerGender,
      );
      const ext = result.outputType === 'pdf' ? 'pdf' : 'png';
      const localPath = `${RNFS.CachesDirectoryPath}/translated_document_${Date.now()}.${ext}`;
      await RNFS.writeFile(localPath, result.data, 'base64');
      setDocumentResult(result);
      setDocumentLocalPath(localPath);
      setStatus(T.ready);
    } catch (error) {
      console.error('Document translation error:', error);
      setStatus(T.documentFailed(String(error)));
    } finally {
      setIsProcessingDocument(false);
    }
  };

  const translateDocumentFromCamera = async () => {
    const granted = await requestCameraPermission();
    if (!granted) {
      return;
    }
    const response = await launchCamera({mediaType: 'photo', includeBase64: true, quality: 0.9});
    if (response.didCancel || response.errorCode || !response.assets?.[0]?.base64) {
      return;
    }
    await handlePickedDocument(response.assets[0].base64, 'image');
  };

  const translateDocumentFromGallery = async () => {
    const granted = await requestGalleryPermission();
    if (!granted) {
      return;
    }
    const response = await launchImageLibrary({mediaType: 'photo', includeBase64: true, quality: 0.9});
    if (response.didCancel || response.errorCode || !response.assets?.[0]?.base64) {
      return;
    }
    await handlePickedDocument(response.assets[0].base64, 'image');
  };

  // Lets the user pick an actual digitally-authored PDF file (not just a
  // photo) via Android's system file picker (Storage Access Framework) -
  // react-native-document-picker returns a content:// URI, which RNFS reads
  // directly (no need to copy it to a regular file path first).
  const translateDocumentFromFile = async () => {
    try {
      const [pickedFile] = await DocumentPicker.pick({type: [DocumentPicker.types.pdf]});
      const base64 = await RNFS.readFile(pickedFile.uri, 'base64');
      await handlePickedDocument(base64, 'pdf');
    } catch (error) {
      if (DocumentPicker.isCancel(error)) {
        return;
      }
      console.error('PDF picker error:', error);
      setStatus(T.documentFailed(String(error)));
    }
  };

  const startDocumentTranslate = () => {
    Alert.alert(T.documentOption, undefined, [
      {text: T.cameraOption, onPress: () => translateDocumentFromCamera()},
      {text: T.galleryOption, onPress: () => translateDocumentFromGallery()},
      {text: T.choosePdfOption, onPress: () => translateDocumentFromFile()},
      {text: T.cancel, style: 'cancel'},
    ]);
  };

  const closeDocumentResult = () => {
    setDocumentResult(null);
    setDocumentLocalPath(null);
    setStatus(T.ready);
  };

  const shareDocumentResult = async () => {
    if (!documentLocalPath || !documentResult) {
      return;
    }
    try {
      await Share.open({
        url: `file://${documentLocalPath}`,
        type: documentResult.outputType === 'pdf' ? 'application/pdf' : 'image/png',
        failOnCancel: false,
      });
    } catch (error) {
      console.error('Share document error:', error);
    }
  };

  // Images save straight to the gallery (scoped-storage safe via
  // camera-roll's own MediaStore-based implementation on every Android
  // version). A recreated PDF instead reuses the system share sheet, which
  // already offers "Save to Drive"/"Save to Files" targets - writing
  // directly to the public Downloads folder is unreliable across Android's
  // scoped-storage rules without a more invasive permission/implementation,
  // so the share sheet is the one path that reliably works everywhere.
  const saveDocumentResult = async () => {
    if (!documentLocalPath || !documentResult) {
      return;
    }
    if (documentResult.outputType === 'pdf') {
      await shareDocumentResult();
      return;
    }
    try {
      await CameraRoll.save(`file://${documentLocalPath}`, {type: 'photo'});
      Alert.alert(T.documentSaved);
    } catch (error) {
      console.error('Save document error:', error);
      Alert.alert(T.documentSaveFailed(String(error)));
    }
  };

  const printDocumentResult = async () => {
    if (!documentLocalPath || !documentResult) {
      return;
    }
    try {
      if (documentResult.outputType === 'pdf') {
        await RNPrint.print({filePath: documentLocalPath});
      } else {
        await RNPrint.print({html: `<img src="file://${documentLocalPath}" style="width:100%;" />`});
      }
    } catch (error) {
      console.error('Print document error:', error);
      Alert.alert(T.documentPrintFailed(String(error)));
    }
  };

  const handleFlagTranslation = async () => {
    setFeedbackState('sending');
    try {
      await sendFeedback(inputText, translatedText, inputLanguage, outputLanguage);
      setFeedbackState('sent');
    } catch (error) {
      console.error('Feedback error:', error);
      setFeedbackState('idle');
      Alert.alert(T.flagFailed);
    }
  };

  const translateAndSpeak = async (
    text: string,
    numeralUncertain: boolean = false,
    knownLanguage?: string,
  ) => {
    translationRequestIdRef.current += 1;
    const requestId = translationRequestIdRef.current;
    stopAllSpeech();
    setIsLoading(true);
    setFeedbackState('idle');
    setStatus(T.detectingLanguage);

    try {
      // Auto-detect whether the input is English or Punjabi, then translate
      // into the other language automatically, entirely via the local AI
      // backend (IndicTrans2). No Google Translate fallback - the backend
      // must be running and reachable for this to work.
      // Speech recognition already identified the language - skip the extra round trip.
      let sourceLang = knownLanguage ?? (await detectLanguageLocalAI(text, () => setStatus(T.wakingUp)));
      // Normalize to just 'en'/'pa' - the detector can return other
      // language codes (e.g. 'hi') which this app only handles as English.
      sourceLang = sourceLang === 'pa' ? 'pa' : 'en';
      const targetLang = sourceLang === 'pa' ? 'en' : 'pa';
      setInputLanguage(sourceLang);
      setOutputLanguage(targetLang);
      outputLanguageRef.current = targetLang;

      setStatus(T.translating(LANGUAGE_NAMES[sourceLang], LANGUAGE_NAMES[targetLang]));

      // Pieces are requested one at a time (they'd compete for the same
      // server CPU otherwise), and each next one is translated while the
      // previous one is being spoken. No accuracy check / Google comparison
      // (removed 2026-11-29 for speed).
      const pieces = splitForSpeech(text);
      const pending: Promise<LocalTranslationResult>[] = [];
      let previous: Promise<unknown> = Promise.resolve();
      for (const piece of pieces) {
        const request = previous.then(() =>
          translationRequestIdRef.current === requestId
            ? translateLocalAI(piece, sourceLang, targetLang, false, speakerGender, targetLang === 'pa' && !mutedRef.current)
            : Promise.reject(new Error('superseded')),
        );
        pending.push(request);
        previous = request.catch(() => undefined);
      }

      const translatedPieces: string[] = [];
      let nameUncertain = false;
      let confidence: number | null = null;
      for (const request of pending) {
        const result = await request;
        if (translationRequestIdRef.current !== requestId) {
          // A newer translation started while this one was in flight.
          return;
        }
        translatedPieces.push(result.translation);
        nameUncertain = nameUncertain || result.nameUncertain;
        if (result.confidence !== null) {
          confidence = confidence === null ? result.confidence : Math.min(confidence, result.confidence);
        }
        setTranslatedText(translatedPieces.join(' '));
        if (mutedRef.current) {
          setStatus(T.translationCompleteMsg(LANGUAGE_NAMES[targetLang]));
        } else {
          setStatus(T.speaking(LANGUAGE_NAMES[targetLang]));
          await speakTranslation(result.translation, targetLang, result.audioContent);
        }
        if (translationRequestIdRef.current !== requestId) {
          return;
        }
      }
      const translated = translatedPieces.join(' ');
      addToHistory({source: text, translation: translated, targetLang, time: Date.now()});

      // A flagged numeral takes priority - it's a more specific, more
      // reliable signal (see punjabi_numerals.py's detect_unreliable_numeral)
      // than the round-trip confidence check. A dropped name is the next
      // most specific signal (see punjabi_name_corrections.py's
      // detect_dropped_names), checked before falling back to the generic
      // round-trip confidence score of the final translation.
      if (numeralUncertain) {
        setStatus(T.numeralUncertainWarning);
      } else if (nameUncertain) {
        setStatus(T.nameUncertainWarning);
      } else if (confidence !== null && confidence < 0.5) {
        console.log(`Low-confidence translation (score: ${confidence}):`, text, '->', translated);
        setStatus(T.lowConfidenceWarning(String(confidence)));
      }

    } catch (error) {
      if (translationRequestIdRef.current !== requestId) {
        return;
      }
      console.error('Translation error:', error);
      setStatus(T.translationFailed(String(error)));
      Alert.alert(T.translationErrorTitle, T.translationErrorMessage);
    } finally {
      setIsLoading(false);
    }
  };

  const toggleMute = () => {
    const muted = !mutedRef.current;
    mutedRef.current = muted;
    setIsMuted(muted);
    if (muted) {
      stopAllSpeech();
    }
  };

  const copyTranslation = async (text: string, key: 'current' | number) => {
    try {
      const webClipboard = Platform.OS === 'web' ? (globalThis as any).navigator?.clipboard : undefined;
      if (webClipboard?.writeText) {
        await webClipboard.writeText(text);
      } else {
        Clipboard.setString(text);
      }
    } catch {
      Clipboard.setString(text);
    }
    setCopiedKey(key);
    if (copiedTimerRef.current) {
      clearTimeout(copiedTimerRef.current);
    }
    copiedTimerRef.current = setTimeout(() => setCopiedKey(null), 2000);
  };

  // Plays the whole translation again (even when muted - the user asked for it).
  const replayTranslation = () => {
    stopAllSpeech();
    primeWebAudio();
    speakTranslation(translatedText, outputLanguageRef.current);
  };

  const speakTranslation = async (text: string, languageCode: string, audioContent?: string) => {
    const generation = speechGeneration;
    // English uses a matching device voice when there is one (instant, free); otherwise the
    // backend voice for that accent and gender. Punjabi always needs the backend voice.
    const deviceVoice =
      languageCode === 'pa' ? undefined : pickEnglishVoice(cachedDeviceVoices, currentEnglishAccent, currentVoiceGender);
    const audio =
      languageCode === 'pa'
        ? audioContent ?? (await fetchTtsAudio(text, 'pa'))
        : deviceVoice
        ? undefined
        : await fetchTtsAudio(text, 'en', currentEnglishAccent);
    if (generation !== speechGeneration) {
      return;
    }
    const webPlayer = Tts as unknown as {playBase64Audio?: (audio: string) => Promise<void>};
    if (audio && Platform.OS === 'web' && webPlayer.playBase64Audio) {
      await webPlayer.playBase64Audio(audio);
      return;
    }
    if (audio && Platform.OS !== 'web' && (await playBackendAudio(audio))) {
      return;
    }
    try {
      const ttsLocale = languageCode === 'pa' ? 'pa-IN' : currentEnglishAccent;
      await Tts.setDefaultLanguage(ttsLocale);
      if (languageCode !== 'pa') {
        const voice = deviceVoice ?? voicesForAccent(cachedDeviceVoices, currentEnglishAccent)[0];
        if (voice) {
          await Tts.setDefaultVoice(voice.id);
        }
      }
      // TEMP DIAGNOSTIC: this embedded/neural Punjabi voice
      // (pa-in-x-pac-lstm-embedded) may not tolerate pitch/rate shifting on
      // this emulator, so use the engine's natural defaults for now.
      await Tts.setDefaultPitch(1.0);
      await Tts.setDefaultRate(1.0, true);
      if (generation !== speechGeneration) {
        return;
      }
      console.log('TTS_SPEAK_DEBUG', ttsLocale, text);
      const result = await Tts.speak(text);
      console.log('TTS_SPEAK_RESULT', JSON.stringify(result));
    } catch (error) {
      console.error('TTS error:', error);
      setStatus(T.ttsFailed(String(error)));
    }
  };

  const testPhrases = [
    {punjabi: 'ਸਤ ਸ੍ਰੀ ਅਕਾਲ', english: 'Hello'},
    {punjabi: 'ਤੁਸੀ ਕਿਵੇਂ ਹੋ?', english: 'How are you?'},
    {punjabi: 'ਧੰਨਵਾਦ ਜੀ', english: 'Thank you'},
    {punjabi: 'ਮੈਂ ਠੀਕ ਹਾਂ', english: 'I am fine'},
    {punjabi: 'ਸ਼ੁਭ ਸਵੇਰ', english: 'Good morning'},
    {punjabi: 'ਸ਼ੁਭ ਰਾਤ', english: 'Good night'},
    {punjabi: 'ਜੀ ਆਇਆਂ ਨੂੰ', english: 'Welcome'},
    {punjabi: 'ਤੁਹਾਡਾ ਨਾਮ ਕੀ ਹੈ?', english: 'What is your name?'},
    {punjabi: 'ਤੁਹਾਨੂੰ ਮਿਲ ਕੇ ਖੁਸ਼ੀ ਹੋਈ', english: 'Nice to meet you'},
    {punjabi: 'ਇਹ ਕਿੰਨੇ ਦਾ ਹੈ?', english: 'How much does this cost?'},
    {punjabi: 'ਬਾਥਰੂਮ ਕਿੱਥੇ ਹੈ?', english: 'Where is the bathroom?'},
    {punjabi: 'ਫਿਰ ਮਿਲਾਂਗੇ', english: 'See you later'},
  ];

  return (
    <SafeAreaView style={styles.container}>
      <StatusBar
        barStyle={isDarkMode ? 'light-content' : 'dark-content'}
        backgroundColor={theme.surface}
      />
      <View style={styles.topBar}>
        <TouchableOpacity
          style={styles.menuButton}
          onPress={() => setMenuVisible(true)}
          accessibilityLabel={T.openMenu}>
          <Icon name="menu" size={26} color={theme.accent} />
        </TouchableOpacity>
        <View style={styles.topBarTitleWrap} pointerEvents="none">
          <Icon name="graphic-eq" size={16} color={theme.accent} style={styles.topBarTitleIcon} />
          <View style={styles.topBarTitleColumn}>
            <Text style={styles.topBarTitle}>{T.appTitle}</Text>
            <Text style={styles.topBarSubtitle}>{T.topBarSubtitle}</Text>
          </View>
        </View>
        <View style={styles.topBarActions}>
          <TouchableOpacity style={styles.themeToggleButton} onPress={toggleDarkMode}>
            <Icon name={isDarkMode ? 'light-mode' : 'dark-mode'} size={18} color={theme.accent} />
          </TouchableOpacity>
          <TouchableOpacity style={styles.langToggleButton} onPress={toggleUiLanguage}>
            <Text style={styles.langToggleText}>{uiLanguage === 'en' ? 'ਪੰ' : 'EN'}</Text>
          </TouchableOpacity>
        </View>
        <View style={styles.topBarAccentLine} />
      </View>

      <Modal
        visible={menuVisible}
        animationType="fade"
        transparent
        onRequestClose={() => setMenuVisible(false)}>
        <TouchableOpacity
          style={styles.menuOverlay}
          activeOpacity={1}
          onPress={() => setMenuVisible(false)}>
          <View style={styles.menuDrawer}>
            <Text style={styles.menuHeader}>{T.menuHeader}</Text>
            {menuItems.map(item => (
              <TouchableOpacity
                key={item.key}
                style={[styles.menuItem, activeScreen === item.key && styles.menuItemActive]}
                onPress={() => navigateTo(item.key)}>
                <Icon
                  name={item.icon}
                  size={20}
                  color={activeScreen === item.key ? theme.accent : theme.textSecondary}
                  style={styles.menuItemIcon}
                />
                <Text
                  style={[
                    styles.menuItemText,
                    activeScreen === item.key && styles.menuItemTextActive,
                  ]}>
                  {item.label}
                </Text>
              </TouchableOpacity>
            ))}
          </View>
        </TouchableOpacity>
      </Modal>

      <ScrollView contentContainerStyle={styles.scrollContent}>
        {activeScreen === 'home' && (
          <>
            {inputMode === 'voice' && (
              <View style={styles.modeSwitchArea}>
                <View style={styles.modeSwitch}>
                  {(
                    [
                      ['en-US', T.modeSwitchEnglish],
                      ['auto', T.modeSwitchAuto],
                      ['pa-IN', T.modeSwitchPunjabi],
                    ] as const
                  ).map(([mode, label]) => (
                    <TouchableOpacity
                      key={mode}
                      style={[styles.modeSwitchOption, sttLanguageMode === mode && styles.modeSwitchOptionSelected]}
                      onPress={() => setSttLanguageMode(mode)}
                      disabled={isListening || isProcessingSpeech}
                      accessibilityRole="button"
                      accessibilityState={{selected: sttLanguageMode === mode}}>
                      <Text
                        style={[styles.modeSwitchText, sttLanguageMode === mode && styles.modeSwitchTextSelected]}>
                        {label}
                      </Text>
                    </TouchableOpacity>
                  ))}
                </View>
                {/* Web transcribes live with built-in detection, so Auto costs nothing there. */}
                {sttLanguageMode === 'auto' && Platform.OS !== 'web' && (
                  <Text style={styles.modeSwitchNote}>{T.autoSlowerNote}</Text>
                )}
              </View>
            )}
            <View style={[styles.voiceSection, inputMode === 'voice' && styles.voiceSectionBelowSwitch]}>
                {inputMode === 'voice' ? (
                  <>
                    <View style={styles.voiceIconRing}>
                      <TouchableOpacity
                        style={[styles.voiceIconButton, isListening && styles.voiceIconButtonActive]}
                        onPress={isListening ? stopVoiceRecognition : startVoiceRecognition}
                        disabled={isLoading || isProcessingSpeech}>
                        {isLoading || isProcessingSpeech ? (
                          <ActivityIndicator color="#ffffff" size="large" />
                        ) : (
                          <Icon name={isListening ? 'mic' : 'mic-none'} size={48} color="#ffffff" />
                        )}
                      </TouchableOpacity>
                    </View>

                    <Text style={styles.voiceHint}>
                      {isListening
                        ? sttLanguageMode === 'en-US'
                          ? T.speakNowEnglishOnly
                          : sttLanguageMode === 'pa-IN'
                            ? T.speakNowPunjabiOnly
                            : T.speakNow
                        : sttLanguageMode === 'en-US'
                          ? T.speakOnlyEnglish
                          : sttLanguageMode === 'pa-IN'
                            ? T.speakOnlyPunjabi
                            : T.tapAndSpeak}
                    </Text>
                  </>
                ) : (
                  <>
                    <TextInput
                      style={styles.typedInput}
                      placeholder={T.typePlaceholder}
                      placeholderTextColor={theme.textSecondary}
                      value={typedText}
                      onChangeText={setTypedText}
                      editable={!isLoading}
                      multiline
                    />
                    <TouchableOpacity
                      style={[styles.voiceButton, isLoading && styles.voiceButtonActive]}
                      onPress={submitTypedText}
                      disabled={isLoading || !typedText.trim()}>
                      <Icon name="translate" size={18} color="#ffffff" style={styles.iconInline} />
                      <Text style={styles.voiceButtonText}>
                        {isLoading ? T.translatingBtn : T.translateBtn}
                      </Text>
                    </TouchableOpacity>
                  </>
                )}

                <TouchableOpacity style={styles.modeToggle} onPress={toggleInputMode}>
                  <Icon
                    name={inputMode === 'voice' ? 'keyboard' : 'mic'}
                    size={16}
                    color={theme.accent}
                    style={styles.iconInline}
                  />
                  <Text style={styles.modeToggleText}>
                    {inputMode === 'voice' ? T.typeInstead : T.speakInstead}
                  </Text>
                </TouchableOpacity>

                <TouchableOpacity
                  style={styles.modeToggle}
                  onPress={startPhotoScan}
                  disabled={isLoading || isListening || isProcessingSpeech || isScanningPhoto}>
                  <Icon name="photo-camera" size={16} color={theme.accent} style={styles.iconInline} />
                  <Text style={styles.modeToggleText}>{T.scanPhoto}</Text>
                </TouchableOpacity>

                {/* "Translate Document" is temporarily disabled on the web
                    build only (has a number of unresolved issues there) -
                    still fully available on Android. See startDocumentTranslate
                    and friends below, left intact/untouched for Android. */}
                {Platform.OS !== 'web' && (
                  <TouchableOpacity
                    style={styles.modeToggle}
                    onPress={startDocumentTranslate}
                    disabled={isLoading || isListening || isProcessingSpeech || isScanningPhoto || isProcessingDocument}>
                    <Icon name="description" size={16} color={theme.accent} style={styles.iconInline} />
                    <Text style={styles.modeToggleText}>{T.documentOption}</Text>
                  </TouchableOpacity>
                )}
              </View>

            <View style={styles.statusCard}>
              <View
                style={[
                  styles.statusDot,
                  {
                    backgroundColor: isListening
                      ? theme.danger
                      : isLoading || isProcessingSpeech || isScanningPhoto || isProcessingDocument
                        ? theme.warning
                        : theme.success,
                  },
                ]}
              />
              <Text style={styles.statusText}>{status}</Text>
              {(isLoading || isScanningPhoto || isProcessingDocument) && (
                <ActivityIndicator size="small" color={theme.accent} style={styles.loader} />
              )}
            </View>

            {(isLoading || isProcessingSpeech || isScanningPhoto) && (
              <TouchableOpacity style={styles.cancelButton} onPress={resetToButtons}>
                <Icon name="close" size={18} color="#ffffff" style={styles.iconInline} />
                <Text style={styles.cancelButtonText}>{T.cancel}</Text>
              </TouchableOpacity>
            )}

            {!!documentResult && !!documentLocalPath && (
              <View style={styles.documentResultCard}>
                <Text style={styles.documentResultTitle}>{T.documentResultTitle}</Text>
                {documentResult.outputType === 'image' ? (
                  <Image
                    source={{uri: `file://${documentLocalPath}`}}
                    style={styles.documentResultImage}
                    resizeMode="contain"
                  />
                ) : (
                  <View style={styles.documentResultPdfPlaceholder}>
                    <Icon name="picture-as-pdf" size={48} color={theme.accent} />
                  </View>
                )}
                <Text style={styles.documentFidelityNote}>{T.documentFidelityNote}</Text>
                <View style={styles.documentActionRow}>
                  <TouchableOpacity style={styles.documentActionButton} onPress={saveDocumentResult}>
                    <Icon name="save-alt" size={18} color="#ffffff" />
                    <Text style={styles.documentActionText}>{T.saveAction}</Text>
                  </TouchableOpacity>
                  <TouchableOpacity style={styles.documentActionButton} onPress={shareDocumentResult}>
                    <Icon name="share" size={18} color="#ffffff" />
                    <Text style={styles.documentActionText}>{T.shareAction}</Text>
                  </TouchableOpacity>
                  <TouchableOpacity style={styles.documentActionButton} onPress={printDocumentResult}>
                    <Icon name="print" size={18} color="#ffffff" />
                    <Text style={styles.documentActionText}>{T.printAction}</Text>
                  </TouchableOpacity>
                </View>
                <TouchableOpacity style={styles.backButton} onPress={closeDocumentResult}>
                  <Icon name="arrow-back" size={16} color={theme.accent} style={styles.iconInline} />
                  <Text style={styles.backButtonText}>{T.back}</Text>
                </TouchableOpacity>
              </View>
            )}

            {!!translatedText && (
              <>
                <TouchableOpacity
                  style={[styles.backButton, styles.resetButton]}
                  onPress={resetToButtons}
                  accessibilityLabel={T.resetButton}>
                  <Icon name="refresh" size={16} color={theme.accent} style={styles.iconInline} />
                  <Text style={styles.backButtonText}>{T.resetButton}</Text>
                </TouchableOpacity>
                <View style={styles.translationSection}>
                  <View style={styles.textBox}>
                    <View style={styles.textBoxTitleRow}>
                      <Icon name="record-voice-over" size={16} color={theme.accent} style={styles.iconInline} />
                      <Text style={styles.textBoxTitle}>
                        {LANGUAGE_NAMES[inputLanguage]} {T.detectedSuffix}
                      </Text>
                    </View>
                    <Text style={styles.textContent}>{inputText}</Text>
                  </View>

                  <View style={styles.textBox}>
                    <View style={styles.textBoxTitleRow}>
                      <Icon name="translate" size={16} color={theme.accent} style={styles.iconInline} />
                      <Text style={styles.textBoxTitle}>
                        {LANGUAGE_NAMES[outputLanguage]} {T.translationLabel}
                      </Text>
                      <View style={styles.flexSpacer} />
                      <TouchableOpacity
                        style={[styles.audioControl, isLoading && styles.audioControlDisabled]}
                        onPress={replayTranslation}
                        disabled={isLoading}
                        accessibilityLabel={T.replayButton}>
                        <Icon name="replay" size={16} color={theme.accent} />
                        <Text style={styles.audioControlText}>{T.replayButton}</Text>
                      </TouchableOpacity>
                      <TouchableOpacity
                        style={[styles.audioControl, (isLoading || !translatedText) && styles.audioControlDisabled]}
                        onPress={() => copyTranslation(translatedText, 'current')}
                        disabled={isLoading || !translatedText}
                        accessibilityLabel={T.copyButton}>
                        <Icon name={copiedKey === 'current' ? 'check' : 'content-copy'} size={16} color={theme.accent} />
                        <Text style={styles.audioControlText}>
                          {copiedKey === 'current' ? T.copiedButton : T.copyButton}
                        </Text>
                      </TouchableOpacity>
                      <TouchableOpacity
                        style={[styles.audioControl, isMuted && styles.audioControlActive]}
                        onPress={toggleMute}
                        accessibilityLabel={isMuted ? T.unmuteButton : T.muteButton}>
                        <Icon name={isMuted ? 'volume-off' : 'volume-up'} size={16} color={isMuted ? theme.danger : theme.accent} />
                        <Text style={[styles.audioControlText, isMuted && styles.audioControlTextActive]}>
                          {isMuted ? T.unmuteButton : T.muteButton}
                        </Text>
                      </TouchableOpacity>
                    </View>
                    <Text style={[styles.textContent, styles.punjabiText]}>{translatedText}</Text>
                  </View>
                </View>

                <TouchableOpacity
                  style={styles.flagButton}
                  onPress={handleFlagTranslation}
                  disabled={feedbackState !== 'idle'}
                  accessibilityLabel={T.flagButton}>
                  <Icon name="flag" size={14} color={theme.danger} style={styles.iconInline} />
                  <Text style={styles.flagButtonText}>
                    {feedbackState === 'sent' ? T.flagSent : feedbackState === 'sending' ? '...' : T.flagButton}
                  </Text>
                </TouchableOpacity>
              </>
            )}

            {isDigitizing && !digitalDoc && (
              <View style={styles.documentResultCard}>
                <View style={styles.textBoxTitleRow}>
                  <ActivityIndicator size="small" color={theme.accent} style={styles.iconInline} />
                  <Text style={styles.settingHint}>{T.digitizingDocument}</Text>
                </View>
              </View>
            )}

            {!!digitalDoc && (
              <View style={styles.documentResultCard}>
                <Text style={styles.documentResultTitle}>{T.digitalDocTitle}</Text>
                <View style={styles.docToggleRow}>
                  {(['translated', 'original'] as const).map(view => (
                    <TouchableOpacity
                      key={view}
                      style={[styles.docToggle, digitalDocView === view && styles.docToggleSelected]}
                      onPress={() => setDigitalDocView(view)}>
                      <Text style={[styles.docToggleText, digitalDocView === view && styles.docToggleTextSelected]}>
                        {view === 'translated'
                          ? `${T.translatedVersion} (${LANGUAGE_NAMES[digitalDoc.targetLang]})`
                          : `${T.originalVersion} (${LANGUAGE_NAMES[digitalDoc.sourceLang]})`}
                      </Text>
                    </TouchableOpacity>
                  ))}
                </View>
                <Image
                  source={{uri: `data:image/png;base64,${digitalDoc[digitalDocView].png}`}}
                  style={styles.digitalDocImage}
                  resizeMode="contain"
                />
                <View style={[styles.documentActionRow, styles.docActionRowWrap]}>
                  <TouchableOpacity style={[styles.documentActionButton, styles.docActionButton]} onPress={saveDigitalToPhotos}>
                    <Icon name="photo-library" size={18} color="#ffffff" />
                    <Text style={styles.documentActionText}>{T.saveToPhotos}</Text>
                  </TouchableOpacity>
                  <TouchableOpacity style={[styles.documentActionButton, styles.docActionButton]} onPress={saveDigitalPdf}>
                    <Icon name="picture-as-pdf" size={18} color="#ffffff" />
                    <Text style={styles.documentActionText}>{T.savePdf}</Text>
                  </TouchableOpacity>
                  <TouchableOpacity style={[styles.documentActionButton, styles.docActionButton]} onPress={printDigitalDocument}>
                    <Icon name="print" size={18} color="#ffffff" />
                    <Text style={styles.documentActionText}>{T.printAction}</Text>
                  </TouchableOpacity>
                </View>
              </View>
            )}
            {inputMode === 'voice' && <View style={styles.flexSpacer} />}
          </>
        )}

        {activeScreen === 'settings' && (
          <>
            <View style={styles.voiceSelector}>
              <View style={styles.sectionTitleRow}>
                <Icon name="record-voice-over" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.sttSectionTitle}</Text>
              </View>
              <Text style={styles.settingHint}>
                {T.sttHint}
              </Text>
              <TouchableOpacity
                style={[styles.voiceOption, sttLanguageMode === 'auto' && styles.voiceOptionSelected]}
                onPress={() => setSttLanguageMode('auto')}>
                <Icon name="shuffle" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.autoAdaptive}</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.voiceOption, sttLanguageMode === 'en-US' && styles.voiceOptionSelected]}
                onPress={() => setSttLanguageMode('en-US')}>
                <Icon name="language" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.englishOnly}</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.voiceOption, sttLanguageMode === 'pa-IN' && styles.voiceOptionSelected]}
                onPress={() => setSttLanguageMode('pa-IN')}>
                <Icon name="language" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.punjabiOnly}</Text>
              </TouchableOpacity>
            </View>

            <View style={styles.voiceSelector}>
              <View style={styles.sectionTitleRow}>
                <Icon name="language" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.appLanguageTitle}</Text>
              </View>
              <TouchableOpacity
                style={[styles.voiceOption, uiLanguage === 'en' && styles.voiceOptionSelected]}
                onPress={() => chooseUiLanguage('en')}>
                <Icon name="translate" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>English</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.voiceOption, uiLanguage === 'pa' && styles.voiceOptionSelected]}
                onPress={() => chooseUiLanguage('pa')}>
                <Icon name="translate" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>ਪੰਜਾਬੀ</Text>
              </TouchableOpacity>
            </View>

            <View style={styles.voiceSelector}>
              <View style={styles.sectionTitleRow}>
                <Icon name="dark-mode" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.darkModeTitle}</Text>
              </View>
              <TouchableOpacity
                style={[styles.voiceOption, !isDarkMode && styles.voiceOptionSelected]}
                onPress={() => setDarkMode(false)}>
                <Icon name="light-mode" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.darkModeOff}</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.voiceOption, isDarkMode && styles.voiceOptionSelected]}
                onPress={() => setDarkMode(true)}>
                <Icon name="dark-mode" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.darkModeOn}</Text>
              </TouchableOpacity>
            </View>

            <View style={styles.voiceSelector}>
              <View style={styles.sectionTitleRow}>
                <Icon name="wc" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.genderSectionTitle}</Text>
              </View>
              <Text style={styles.settingHint}>
                {T.genderHint}
              </Text>
              <TouchableOpacity
                style={[styles.voiceOption, speakerGender === 'm' && styles.voiceOptionSelected]}
                onPress={() => setSpeakerGender('m')}>
                <Icon name="person" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.genderMale}</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.voiceOption, speakerGender === 'f' && styles.voiceOptionSelected]}
                onPress={() => setSpeakerGender('f')}>
                <Icon name="person" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.genderFemale}</Text>
              </TouchableOpacity>
            </View>

            <View style={styles.voiceSelector}>
              <View style={styles.sectionTitleRow}>
                <Icon name="graphic-eq" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.voiceSelectionTitle}</Text>
              </View>
              <TouchableOpacity
                style={[styles.voiceOption, selectedVoice === 'pa-IN-Wavenet-A' && styles.voiceOptionSelected]}
                onPress={() => chooseVoice('pa-IN-Wavenet-A')}>
                <Icon name="person" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.femalePremium}</Text>
              </TouchableOpacity>
              <TouchableOpacity
                style={[styles.voiceOption, selectedVoice === 'pa-IN-Wavenet-B' && styles.voiceOptionSelected]}
                onPress={() => chooseVoice('pa-IN-Wavenet-B')}>
                <Icon name="person" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={styles.voiceOptionText}>{T.malePremium}</Text>
              </TouchableOpacity>
            </View>

            <Modal
              visible={accentPickerVisible}
              animationType="fade"
              transparent
              onRequestClose={() => setAccentPickerVisible(false)}>
              <TouchableOpacity
                style={styles.accentModalOverlay}
                activeOpacity={1}
                onPress={() => setAccentPickerVisible(false)}>
                <View
                  style={[styles.voiceSelector, styles.accentModalCard]}
                  onStartShouldSetResponder={() => true}>
                  <View style={styles.sectionTitleRow}>
                    <Icon name="public" size={16} color={theme.textSecondary} style={styles.iconInline} />
                    <Text style={styles.sectionTitle}>{T.englishAccentTitle}</Text>
                  </View>
                  <Text style={styles.settingHint}>{T.englishAccentHint}</Text>
                  {ENGLISH_ACCENTS.map(accent => (
                    <TouchableOpacity
                      key={accent}
                      style={[styles.voiceOption, englishAccent === accent && styles.voiceOptionSelected]}
                      onPress={() => {
                        chooseEnglishAccent(accent);
                        setAccentPickerVisible(false);
                      }}>
                      <Image source={imageSource(ACCENT_FLAGS[accent])} style={styles.accentFlag} />
                      <Text style={styles.voiceOptionText}>{T.accentNames[accent]}</Text>
                    </TouchableOpacity>
                  ))}
                </View>
              </TouchableOpacity>
            </Modal>

            <View style={styles.testSection}>
              <View style={styles.sectionTitleRow}>
                <Icon name="science" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.testEnglishVoiceTitle}</Text>
              </View>
              <TouchableOpacity style={styles.voiceOption} onPress={() => setAccentPickerVisible(true)}>
                {accentChosen ? (
                  <Image source={imageSource(ACCENT_FLAGS[englishAccent])} style={styles.accentFlag} />
                ) : (
                  <Icon name="public" size={16} color={theme.accent} style={styles.iconInline} />
                )}
                <Text style={styles.voiceOptionText}>
                  {accentChosen ? T.accentLabel(T.accentNames[englishAccent]) : T.selectAccent}
                </Text>
              </TouchableOpacity>
              <TouchableOpacity style={styles.voiceOption} onPress={() => setEnglishPresetsOpen(open => !open)}>
                <Icon name="list" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={[styles.voiceOptionText, styles.presetToggleText]}>{T.presetPhrases}</Text>
                <Icon name={englishPresetsOpen ? 'expand-less' : 'expand-more'} size={20} color={theme.textSecondary} />
              </TouchableOpacity>
              {englishPresetsOpen && (
                <View style={styles.phrasesGrid}>
                  {testPhrases.map((phrase, index) => (
                    <TouchableOpacity
                      key={index}
                      style={styles.phraseButton}
                      onPress={() => speakTest(phrase.english, 'en')}>
                      <Text style={styles.phraseText}>{phrase.english}</Text>
                    </TouchableOpacity>
                  ))}
                </View>
              )}
            </View>

            <View style={styles.testSection}>
              <View style={styles.sectionTitleRow}>
                <Icon name="science" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.testVoiceTitle}</Text>
              </View>
              <TouchableOpacity style={styles.voiceOption} onPress={() => setPunjabiPresetsOpen(open => !open)}>
                <Icon name="list" size={16} color={theme.accent} style={styles.iconInline} />
                <Text style={[styles.voiceOptionText, styles.presetToggleText]}>{T.presetPhrases}</Text>
                <Icon name={punjabiPresetsOpen ? 'expand-less' : 'expand-more'} size={20} color={theme.textSecondary} />
              </TouchableOpacity>
              {punjabiPresetsOpen && (
                <View style={styles.phrasesGrid}>
                  {testPhrases.map((phrase, index) => (
                    <TouchableOpacity
                      key={index}
                      style={styles.phraseButton}
                      onPress={() => speakTest(phrase.punjabi, 'pa')}>
                      <Text style={styles.phraseText}>{phrase.punjabi}</Text>
                    </TouchableOpacity>
                  ))}
                </View>
              )}
            </View>

            <View style={styles.testSection}>
              <View style={styles.sectionTitleRow}>
                <Icon name="edit" size={16} color={theme.textSecondary} style={styles.iconInline} />
                <Text style={styles.sectionTitle}>{T.customVoiceTitle}</Text>
              </View>
              <TextInput
                style={styles.customVoiceInput}
                placeholder={T.customVoicePlaceholder}
                placeholderTextColor={theme.textSecondary}
                value={customVoiceText}
                onChangeText={setCustomVoiceText}
                multiline
              />
              <View style={styles.phrasesGrid}>
                <TouchableOpacity style={styles.phraseButton} onPress={() => speakTest(customVoiceText, 'en')}>
                  <Text style={styles.phraseText}>{T.speakEnglishVoice}</Text>
                </TouchableOpacity>
                <TouchableOpacity style={styles.phraseButton} onPress={() => speakTest(customVoiceText, 'pa')}>
                  <Text style={styles.phraseText}>{T.speakPunjabiVoice}</Text>
                </TouchableOpacity>
              </View>
            </View>
          </>
        )}

        {activeScreen === 'history' && (
          <View style={styles.features}>
            <View style={styles.sectionTitleRow}>
              <Icon name="history" size={16} color={theme.textSecondary} style={styles.iconInline} />
              <Text style={styles.sectionTitle}>{T.historyTitle}</Text>
            </View>
            {history.length === 0 && <Text style={styles.settingHint}>{T.historyEmpty}</Text>}
            {history.map(entry => (
              <View key={entry.time} style={styles.featureRow}>
                <View style={styles.historyText}>
                  <Text style={styles.historySource}>{entry.source}</Text>
                  <Text style={styles.featureItem}>{entry.translation}</Text>
                  <Text style={styles.historyTime}>{new Date(entry.time).toLocaleString()}</Text>
                </View>
                <TouchableOpacity
                  style={styles.historyPlay}
                  accessibilityLabel={T.replayButton}
                  onPress={() => {
                    stopAllSpeech();
                    primeWebAudio();
                    speakTranslation(entry.translation, entry.targetLang);
                  }}>
                  <Icon name="volume-up" size={22} color={theme.accent} />
                </TouchableOpacity>
                <TouchableOpacity
                  style={styles.historyPlay}
                  accessibilityLabel={copiedKey === entry.time ? T.copiedButton : T.copyButton}
                  onPress={() => copyTranslation(entry.translation, entry.time)}>
                  <Icon name={copiedKey === entry.time ? 'check' : 'content-copy'} size={22} color={theme.accent} />
                </TouchableOpacity>
                <TouchableOpacity
                  style={styles.historyPlay}
                  accessibilityLabel={T.deleteEntry}
                  onPress={() => saveHistory(history.filter(e => e.time !== entry.time))}>
                  <Icon name="delete-outline" size={22} color={theme.danger} />
                </TouchableOpacity>
              </View>
            ))}
            {history.length > 0 && (
              <TouchableOpacity style={styles.historyClear} onPress={() => saveHistory([])}>
                <Icon name="delete-outline" size={16} color={theme.danger} style={styles.iconInline} />
                <Text style={styles.historyClearText}>{T.clearHistory}</Text>
              </TouchableOpacity>
            )}
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
};

const createStyles = (theme: ThemeColors) => StyleSheet.create({
  container: {
    flex: 1,
    backgroundColor: theme.background,
  },
  scrollContent: {
    padding: 16,
    flexGrow: 1,
    justifyContent: 'center',
  },
  topBar: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
    backgroundColor: theme.surface,
    paddingHorizontal: 12,
    paddingVertical: 14,
    borderBottomWidth: 1,
    borderBottomColor: theme.border,
    elevation: 3,
    position: 'relative',
  },
  topBarAccentLine: {
    position: 'absolute',
    left: 0,
    right: 0,
    bottom: -1,
    height: 2,
    backgroundColor: theme.accent,
    opacity: 0.6,
  },
  menuButton: {
    padding: 6,
    borderRadius: 10,
  },
  menuButtonSpacer: {
    width: 36,
  },
  topBarActions: {
    flexDirection: 'row',
    alignItems: 'center',
    gap: 8,
  },
  themeToggleButton: {
    width: 36,
    height: 36,
    borderRadius: 18,
    alignItems: 'center',
    justifyContent: 'center',
    backgroundColor: theme.accentSoft,
    borderWidth: 1,
    borderColor: theme.border,
  },
  langToggleButton: {
    minWidth: 36,
    paddingVertical: 6,
    paddingHorizontal: 10,
    borderRadius: 14,
    backgroundColor: theme.accentSoft,
    alignItems: 'center',
  },
  langToggleText: {
    fontSize: 14,
    fontWeight: 'bold',
    color: theme.accent,
    letterSpacing: 0.5,
  },
  topBarTitleWrap: {
    position: 'absolute',
    left: 0,
    right: 0,
    top: 0,
    bottom: 0,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    transform: [{translateX: -15}],
  },
  topBarTitleColumn: {
    alignItems: 'center',
  },
  topBarTitleIcon: {
    marginRight: 6,
  },
  topBarTitle: {
    fontSize: 17,
    fontWeight: 'bold',
    color: theme.textPrimary,
    letterSpacing: 0.3,
  },
  topBarSubtitle: {
    fontSize: 9,
    fontWeight: '700',
    color: theme.accent,
    letterSpacing: 1.5,
    marginTop: 2,
    opacity: 0.85,
  },
  menuOverlay: {
    flex: 1,
    backgroundColor: theme.overlay,
  },
  accentModalOverlay: {
    flex: 1,
    backgroundColor: theme.overlay,
    justifyContent: 'center',
    padding: 20,
  },
  accentModalCard: {
    width: '100%',
    maxWidth: 420,
    alignSelf: 'center',
  },
  menuDrawer: {
    width: 250,
    height: '100%',
    backgroundColor: theme.surface,
    paddingTop: 60,
    paddingHorizontal: 18,
    borderRightWidth: 1,
    borderRightColor: theme.border,
    elevation: 8,
  },
  menuHeader: {
    fontSize: 20,
    fontWeight: 'bold',
    color: theme.textPrimary,
    marginBottom: 16,
    letterSpacing: 0.3,
  },
  menuItem: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 14,
    borderBottomWidth: 1,
    borderBottomColor: theme.border,
  },
  menuItemIcon: {
    marginRight: 12,
  },
  menuItemActive: {
    borderBottomColor: theme.accent,
  },
  menuItemText: {
    fontSize: 16,
    color: theme.textPrimary,
  },
  menuItemTextActive: {
    color: theme.accent,
    fontWeight: 'bold',
  },
  voiceSection: {
    alignItems: 'center',
    marginVertical: 20,
  },
  voiceSectionBelowSwitch: {
    marginTop: 0,
  },
  // Fills the space between the header line and the mic (offsetting the scroll padding), centering the switch in it.
  modeSwitchArea: {
    flex: 1,
    minHeight: 64,
    marginTop: -16,
    alignItems: 'center',
    justifyContent: 'center',
  },
  flexSpacer: {
    flex: 0.35,
  },
  audioControl: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 4,
    paddingHorizontal: 9,
    borderRadius: 14,
    backgroundColor: theme.accentSoft,
    marginLeft: 6,
  },
  audioControlDisabled: {
    opacity: 0.5,
  },
  audioControlActive: {
    backgroundColor: theme.dangerSoft,
  },
  audioControlText: {
    fontSize: 12,
    fontWeight: '600',
    color: theme.accent,
    marginLeft: 4,
  },
  audioControlTextActive: {
    color: theme.danger,
  },
  iconInline: {
    marginRight: 8,
  },
  voiceButton: {
    flexDirection: 'row',
    backgroundColor: theme.success,
    paddingVertical: 18,
    paddingHorizontal: 30,
    borderRadius: 28,
    elevation: 5,
    minWidth: 250,
    alignItems: 'center',
    justifyContent: 'center',
  },
  voiceButtonActive: {
    backgroundColor: theme.danger,
  },
  voiceButtonText: {
    color: '#ffffff',
    fontSize: 17,
    fontWeight: 'bold',
    letterSpacing: 0.3,
  },
  voiceIconRing: {
    width: 140,
    height: 140,
    borderRadius: 70,
    borderWidth: 1.5,
    borderColor: theme.accent,
    opacity: 0.9,
    alignItems: 'center',
    justifyContent: 'center',
  },
  voiceIconButton: {
    backgroundColor: theme.accent,
    width: 116,
    height: 116,
    borderRadius: 58,
    elevation: 10,
    alignItems: 'center',
    justifyContent: 'center',
    borderWidth: 4,
    borderColor: theme.accentSoft,
    shadowColor: theme.accent,
    shadowOffset: {width: 0, height: 6},
    shadowOpacity: 0.45,
    shadowRadius: 14,
  },
  voiceIconButtonActive: {
    backgroundColor: theme.danger,
  },
  voiceHint: {
    marginTop: 22,
    fontSize: 12,
    color: theme.textSecondary,
    textAlign: 'center',
  },
  modeSwitch: {
    flexDirection: 'row',
    backgroundColor: theme.surfaceAlt,
    borderRadius: 22,
    borderWidth: 1.5,
    borderColor: theme.border,
    padding: 3,
  },
  modeSwitchOption: {
    paddingVertical: 7,
    paddingHorizontal: 16,
    borderRadius: 18,
  },
  modeSwitchOptionSelected: {
    backgroundColor: theme.accent,
  },
  modeSwitchText: {
    fontSize: 13,
    fontWeight: '600',
    color: theme.textSecondary,
  },
  modeSwitchTextSelected: {
    color: '#ffffff',
  },
  modeSwitchNote: {
    marginTop: 8,
    fontSize: 11,
    color: theme.warning,
    textAlign: 'center',
    maxWidth: 280,
  },
  typedInput: {
    width: '100%',
    minHeight: 80,
    backgroundColor: theme.surface,
    borderRadius: 14,
    borderWidth: 1.5,
    borderColor: theme.border,
    padding: 12,
    fontSize: 16,
    color: theme.textPrimary,
    marginBottom: 16,
    textAlignVertical: 'top',
  },
  modeToggle: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 34,
    paddingVertical: 10,
    paddingHorizontal: 20,
    borderRadius: 20,
    backgroundColor: theme.surfaceAlt,
    borderWidth: 1,
    borderColor: theme.border,
  },
  modeToggleText: {
    fontSize: 13,
    color: theme.accent,
    fontWeight: '600',
  },
  backButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'center',
    paddingVertical: 12,
    paddingHorizontal: 22,
    borderRadius: 20,
    backgroundColor: theme.accentSoft,
  },
  backButtonText: {
    fontSize: 16,
    color: theme.accent,
    fontWeight: '600',
  },
  resetButton: {
    marginTop: 6,
  },
  flagButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'center',
    paddingVertical: 8,
    paddingHorizontal: 16,
    borderRadius: 16,
    backgroundColor: theme.dangerSoft,
    marginTop: 4,
    marginBottom: 10,
  },
  flagButtonText: {
    fontSize: 13,
    color: theme.danger,
    fontWeight: '600',
  },
  statusCard: {
    backgroundColor: theme.surface,
    padding: 15,
    borderRadius: 14,
    marginTop: 36,
    marginBottom: 10,
    elevation: 2,
    borderWidth: 1,
    borderColor: theme.border,
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'space-between',
  },
  statusDot: {
    width: 9,
    height: 9,
    borderRadius: 5,
    marginRight: 10,
  },
  statusText: {
    fontSize: 14,
    color: theme.textPrimary,
    flex: 1,
  },
  loader: {
    marginLeft: 10,
  },
  translationSection: {
    marginVertical: 15,
  },
  textBox: {
    backgroundColor: theme.surface,
    padding: 15,
    borderRadius: 16,
    marginVertical: 8,
    elevation: 2,
    borderWidth: 1.5,
    borderColor: theme.border,
    borderLeftWidth: 3,
    borderLeftColor: theme.accent,
  },
  textBoxTitleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 8,
  },
  textBoxTitle: {
    fontSize: 15,
    fontWeight: 'bold',
    color: theme.accent,
  },
  textContent: {
    fontSize: 16,
    lineHeight: 24,
    color: theme.textPrimary,
  },
  punjabiText: {
    fontSize: 18,
  },
  documentResultCard: {
    backgroundColor: theme.surface,
    padding: 15,
    borderRadius: 16,
    marginVertical: 10,
    elevation: 2,
    borderWidth: 1.5,
    borderColor: theme.border,
    borderLeftWidth: 3,
    borderLeftColor: theme.accent,
    alignItems: 'center',
  },
  documentResultTitle: {
    fontSize: 15,
    fontWeight: 'bold',
    color: theme.accent,
    marginBottom: 10,
    alignSelf: 'flex-start',
  },
  documentResultImage: {
    width: '100%',
    height: 260,
    borderRadius: 10,
    backgroundColor: theme.surfaceAlt,
  },
  documentResultPdfPlaceholder: {
    width: '100%',
    height: 140,
    borderRadius: 10,
    backgroundColor: theme.surfaceAlt,
    alignItems: 'center',
    justifyContent: 'center',
  },
  digitalDocImage: {
    width: '100%',
    aspectRatio: 0.72,
    backgroundColor: '#ffffff',
    borderWidth: 1,
    borderColor: theme.border,
  },
  docToggleRow: {
    flexDirection: 'row',
    alignSelf: 'stretch',
    marginBottom: 10,
  },
  docToggle: {
    flex: 1,
    paddingVertical: 8,
    marginHorizontal: 3,
    borderRadius: 10,
    borderWidth: 1.5,
    borderColor: theme.border,
    backgroundColor: theme.surfaceAlt,
    alignItems: 'center',
  },
  docToggleSelected: {
    borderColor: theme.accent,
    backgroundColor: theme.accentSoft,
  },
  docToggleText: {
    fontSize: 13,
    color: theme.textPrimary,
  },
  docToggleTextSelected: {
    color: theme.accent,
    fontWeight: '600',
  },
  docActionRowWrap: {
    flexWrap: 'wrap',
  },
  docActionButton: {
    marginVertical: 4,
  },
  documentFidelityNote: {
    fontSize: 12,
    color: theme.textSecondary,
    marginTop: 10,
    textAlign: 'center',
  },
  documentActionRow: {
    flexDirection: 'row',
    justifyContent: 'center',
    marginTop: 14,
    marginBottom: 8,
  },
  documentActionButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 10,
    paddingHorizontal: 16,
    borderRadius: 18,
    backgroundColor: theme.accent,
    marginHorizontal: 6,
  },
  documentActionText: {
    fontSize: 13,
    color: '#ffffff',
    fontWeight: '600',
    marginLeft: 6,
  },
  voiceSelector: {
    backgroundColor: theme.surface,
    padding: 15,
    borderRadius: 16,
    marginVertical: 10,
    elevation: 2,
    borderWidth: 1,
    borderColor: theme.border,
    borderLeftWidth: 3,
    borderLeftColor: theme.accent,
  },
  sectionTitleRow: {
    flexDirection: 'row',
    alignItems: 'center',
    marginBottom: 12,
  },
  sectionTitle: {
    fontSize: 13,
    fontWeight: 'bold',
    color: theme.textSecondary,
    letterSpacing: 1.2,
    textTransform: 'uppercase',
  },
  settingHint: {
    fontSize: 12,
    color: theme.textSecondary,
    marginBottom: 12,
    lineHeight: 18,
  },
  voiceOption: {
    flexDirection: 'row',
    alignItems: 'center',
    backgroundColor: theme.surfaceAlt,
    padding: 12,
    borderRadius: 10,
    marginVertical: 5,
    borderWidth: 1.5,
    borderColor: theme.border,
  },
  voiceOptionSelected: {
    borderColor: theme.accent,
    backgroundColor: theme.accentSoft,
  },
  voiceOptionText: {
    fontSize: 14,
    color: theme.textPrimary,
  },
  presetToggleText: {
    flex: 1,
  },
  accentFlag: {
    width: 24,
    height: 16,
    borderRadius: 2,
    marginRight: 10,
    borderWidth: StyleSheet.hairlineWidth,
    borderColor: theme.border,
  },
  testSection: {
    backgroundColor: theme.surface,
    padding: 15,
    borderRadius: 16,
    marginVertical: 10,
    elevation: 2,
    borderWidth: 1,
    borderColor: theme.border,
    borderLeftWidth: 3,
    borderLeftColor: theme.accent,
  },
  phrasesGrid: {
    flexDirection: 'row',
    flexWrap: 'wrap',
    gap: 8,
  },
  phraseButton: {
    backgroundColor: theme.accentSoft,
    paddingVertical: 10,
    paddingHorizontal: 15,
    borderRadius: 20,
    marginVertical: 4,
    borderWidth: 1,
    borderColor: theme.border,
  },
  phraseText: {
    fontSize: 16,
    color: theme.accent,
  },
  features: {
    backgroundColor: theme.surface,
    padding: 15,
    borderRadius: 16,
    marginVertical: 10,
    elevation: 2,
    borderWidth: 1,
    borderColor: theme.border,
    borderLeftWidth: 3,
    borderLeftColor: theme.accent,
  },
  featureRow: {
    flexDirection: 'row',
    alignItems: 'center',
    paddingVertical: 8,
    borderBottomWidth: 1,
    borderBottomColor: theme.border,
  },
  featureItem: {
    fontSize: 14,
    color: theme.textPrimary,
    flexShrink: 1,
  },
  historyText: {
    flex: 1,
  },
  historySource: {
    fontSize: 13,
    color: theme.textSecondary,
    marginBottom: 2,
  },
  historyTime: {
    fontSize: 11,
    color: theme.textSecondary,
    marginTop: 2,
  },
  historyPlay: {
    padding: 8,
    marginLeft: 8,
  },
  historyClear: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    marginTop: 12,
    paddingVertical: 8,
  },
  historyClearText: {
    color: theme.danger,
    fontSize: 14,
    fontWeight: '600',
  },
  cancelButton: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    alignSelf: 'center',
    backgroundColor: theme.danger,
    paddingVertical: 10,
    paddingHorizontal: 28,
    borderRadius: 22,
    marginTop: 4,
    marginBottom: 8,
  },
  cancelButtonText: {
    color: '#ffffff',
    fontSize: 15,
    fontWeight: '700',
  },
  customVoiceInput: {
    backgroundColor: theme.surfaceAlt,
    borderRadius: 10,
    borderWidth: 1.5,
    borderColor: theme.border,
    padding: 10,
    fontSize: 15,
    color: theme.textPrimary,
    minHeight: 60,
    marginBottom: 10,
    textAlignVertical: 'top',
  },
});

export default TranslationAppMobile;
