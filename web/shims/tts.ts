// Web replacement for 'react-native-tts', backed by the browser's
// SpeechSynthesis API. Mirrors the subset of the real library's API surface
// TranslationAppMobile.tsx uses: setDefaultLanguage/Pitch/Rate, speak,
// getInitStatus, voices, addEventListener/removeAllListeners for
// 'tts-start'/'tts-finish'/'tts-cancel', plus a web-only prime().
type TtsEvent = 'tts-start' | 'tts-finish' | 'tts-cancel';

// Strict mobile engines (iOS Safari AND iOS Chrome - both WebKit under the
// hood) only ever unlock a SPECIFIC <audio> element, permanently, the first
// time ITS OWN .play() is called from directly inside a user gesture -
// creating a fresh `new Audio(...)` later (even moments later, even from
// another real gesture) does NOT inherit that unlock and silently produces
// no sound. Reusing one persistent element for every playback (priming it
// early via prime(), then just changing .src later) avoids this entirely.
//
// Hand-built 46-byte silent WAV (1 mono 16-bit sample) given to the element
// up front - calling .play() on a brand new <audio> with NO src at all
// resolves/rejects inconsistently across browsers (some reject immediately,
// others leave the promise pending indefinitely), so priming always needs
// real, if silent, decodable media rather than an empty element.
const SILENT_WAV_BYTES = new Uint8Array([
  0x52, 0x49, 0x46, 0x46, 0x26, 0x00, 0x00, 0x00, 0x57, 0x41, 0x56, 0x45,
  0x66, 0x6d, 0x74, 0x20, 0x10, 0x00, 0x00, 0x00, 0x01, 0x00, 0x01, 0x00,
  0x44, 0xac, 0x00, 0x00, 0x88, 0x58, 0x01, 0x00, 0x02, 0x00, 0x10, 0x00,
  0x64, 0x61, 0x74, 0x61, 0x02, 0x00, 0x00, 0x00, 0x00, 0x00,
]);

let sharedAudioElement: HTMLAudioElement | null = null;
let silentAudioUrl: string | null = null;
const getSharedAudioElement = (): HTMLAudioElement => {
  if (!sharedAudioElement) {
    silentAudioUrl = URL.createObjectURL(new Blob([SILENT_WAV_BYTES], {type: 'audio/wav'}));
    sharedAudioElement = new Audio(silentAudioUrl);
  }
  return sharedAudioElement;
};

class TtsWeb {
  private language = 'en-US';
  private pitch = 1;
  private rate = 1;
  private listeners: Record<string, Array<() => void>> = {};
  // Bumped by stop() so a clip still being fetched/loaded never starts playing afterwards.
  private generation = 0;
  private cancelPlayback: (() => void) | null = null;

  // Call synchronously from inside a real tap/click handler (before any
  // `await`), as early as possible - e.g. the Translate/mic buttons - so the
  // shared <audio> element and speechSynthesis are both already "unlocked"
  // by the time actual playback is needed later in that same action, no
  // matter how many network round-trips happen in between.
  prime(): void {
    try {
      const el = getSharedAudioElement();
      // el.src may still point at the LAST real TTS clip (speakViaBackend
      // overwrites it for playback and never resets it back). Per spec,
      // calling .play() on a clip that already reached 'ended' seeks back
      // to position 0 and replays it - without this reset, pressing the mic
      // button again after a translation audibly restates it instead of
      // just silently unlocking the element.
      if (silentAudioUrl && el.src !== silentAudioUrl) {
        el.src = silentAudioUrl;
      }
      el.play().catch(() => {
        // Best-effort - worst case, real playback later falls back to
        // whatever the browser's autoplay policy allows anyway.
      });
    } catch {
      // Best-effort - ignore.
    }
    try {
      window.speechSynthesis?.speak(new SpeechSynthesisUtterance(''));
    } catch {
      // Best-effort - ignore.
    }
  }

  async setDefaultLanguage(lang: string): Promise<void> {
    this.language = lang;
  }

  async setDefaultPitch(pitch: number): Promise<void> {
    this.pitch = pitch;
  }

  async setDefaultRate(rate: number, _isAndroidCompat?: boolean): Promise<void> {
    this.rate = rate;
  }

  async getInitStatus(): Promise<void> {
    // Nothing to initialize on web - speechSynthesis is ready synchronously.
  }

  async voices(): Promise<Array<{id: string; name: string; language: string}>> {
    const list = await this.loadedVoices();
    return list.map(v => ({id: v.voiceURI, name: v.name, language: v.lang.replace('_', '-')}));
  }

  async setDefaultVoice(id: string): Promise<void> {
    this.voiceId = id;
  }

  private voiceId: string | null = null;

  // getVoices() returns [] until the browser has asynchronously loaded its
  // voice list (fired via the 'voiceschanged' event) - calling speak()
  // before that happens can silently produce no audio at all (no error
  // event either) on Chrome/Edge, which is why TTS seemed to randomly not
  // "talk back" on the web build. Wait for the list at least once per page
  // load, with a timeout in case a browser never fires the event.
  private voicesReady: Promise<SpeechSynthesisVoice[]> | null = null;
  private loadedVoices(): Promise<SpeechSynthesisVoice[]> {
    if (!window.speechSynthesis) {
      return Promise.resolve([]);
    }
    const existing = window.speechSynthesis.getVoices();
    if (existing.length > 0) {
      return Promise.resolve(existing);
    }
    if (!this.voicesReady) {
      this.voicesReady = new Promise(resolve => {
        const finish = () => resolve(window.speechSynthesis.getVoices());
        window.speechSynthesis.addEventListener('voiceschanged', finish, {once: true});
        setTimeout(finish, 2000);
      });
    }
    return this.voicesReady;
  }

  addEventListener(event: TtsEvent, callback: () => void): void {
    (this.listeners[event] ??= []).push(callback);
  }

  removeAllListeners(event: TtsEvent): void {
    delete this.listeners[event];
  }

  private emit(event: TtsEvent): void {
    this.listeners[event]?.forEach(cb => cb());
  }

  // Essentially every desktop/mobile browser ships zero Punjabi system
  // voices (confirmed by testing - speechSynthesis.getVoices() returns only
  // English voices even on recent Windows/iOS), so speechSynthesis can
  // never "talk back" in Punjabi no matter how voice-loading is handled.
  // Fall back to the backend's /tts route (Google Cloud TTS, see
  // ai_backend_server.py and google_tts_fallback.py) for an actual Punjabi
  // voice, reading the same Settings-configured backend URL/API key the
  // rest of the app uses (see TranslationAppMobile.tsx's BACKEND_URL/API_KEY
  // storage keys) directly from localStorage to avoid a circular import.
  private async speakViaBackend(text: string, language: 'en' | 'pa'): Promise<boolean> {
    const generation = this.generation;
    try {
      const backendUrl =
        (typeof localStorage !== 'undefined' && localStorage.getItem('ai_backend_url')) ||
        'https://epunjabi-backend.fly.dev';
      const apiKey = (typeof localStorage !== 'undefined' && localStorage.getItem('ai_backend_api_key')) || '';
      const headers: Record<string, string> = {'Content-Type': 'application/json'};
      if (apiKey) {
        headers['X-API-Key'] = apiKey;
      }
      const response = await fetch(`${backendUrl.replace(/\/+$/, '')}/tts`, {
        method: 'POST',
        headers,
        body: JSON.stringify({text, language}),
      });
      if (!response.ok) {
        return false;
      }
      const data = await response.json();
      if (typeof data.audioContent !== 'string') {
        return false;
      }
      if (generation !== this.generation) {
        return true;
      }
      await this.playBase64Audio(data.audioContent);
      return true;
    } catch {
      return false;
    }
  }

  // Web-only: plays mp3 audio the backend already returned (e.g. with /translate).
  async playBase64Audio(audioContent: string): Promise<void> {
    // Reuse the one shared/primed element rather than `new Audio(...)` -
    // see the comment on sharedAudioElement above for why.
    const audio = getSharedAudioElement();
    audio.src = `data:audio/mp3;base64,${audioContent}`;
    this.emit('tts-start');
    await new Promise<void>(resolve => {
      const done = () => {
        this.cancelPlayback = null;
        resolve();
      };
      this.cancelPlayback = () => {
        audio.pause();
        this.emit('tts-cancel');
        done();
      };
      audio.onended = () => {
        this.emit('tts-finish');
        done();
      };
      audio.onerror = () => {
        this.emit('tts-cancel');
        done();
      };
      audio.play().catch(() => {
        this.emit('tts-cancel');
        done();
      });
    });
  }

  async stop(): Promise<void> {
    this.generation += 1;
    this.cancelPlayback?.();
    window.speechSynthesis?.cancel();
  }

  async speak(text: string): Promise<void> {
    if (!window.speechSynthesis) {
      return;
    }
    const generation = this.generation;
    const voices = await this.loadedVoices();
    if (generation !== this.generation) {
      return;
    }
    const langPrefix = this.language.slice(0, 2).toLowerCase();
    const chosen = voices.find(v => v.voiceURI === this.voiceId && v.lang.toLowerCase().startsWith(langPrefix));
    const match =
      chosen ??
      voices.find(v => v.lang.toLowerCase() === this.language.toLowerCase()) ??
      voices.find(v => v.lang.toLowerCase().startsWith(langPrefix));
    if (!match && this.language.toLowerCase().startsWith('pa')) {
      const played = await this.speakViaBackend(text, 'pa');
      if (played || generation !== this.generation) {
        return;
      }
      // Fall through to speechSynthesis anyway (no voice will match, but at
      // least something attempts to play rather than silently doing nothing)
      // in case the backend fallback itself is unreachable/not configured.
    }
    return new Promise(resolve => {
      const utterance = new SpeechSynthesisUtterance(text);
      utterance.lang = this.language;
      // Explicitly assigning a matching voice is more reliable across
      // browsers than relying on .lang alone to pick one - some browsers
      // (and their default voice) will otherwise silently drop the request.
      if (match) {
        utterance.voice = match;
      }
      utterance.pitch = this.pitch;
      utterance.rate = this.rate;
      utterance.onstart = () => this.emit('tts-start');
      utterance.onend = () => {
        this.emit('tts-finish');
        resolve();
      };
      utterance.onerror = () => {
        this.emit('tts-cancel');
        resolve();
      };
      window.speechSynthesis.speak(utterance);
    });
  }
}

export default new TtsWeb();
