// Web replacement for 'react-native-audio-recorder-player', backed by
// MediaRecorder. Recorded audio is kept in the virtual-fs registry (see
// virtual-fs.ts) under the same fake path the app already uses, so the
// RNFS.readFile() shim can hand it to the backend afterwards exactly like
// the real app does with an actual file on disk.
import {putBlob} from './virtual-fs';

export type LiveTranscriptionResult = {
  transcript?: string;
  language?: string;
  fallback?: boolean;
};

// Forwards each 128-sample render quantum to the main thread.
const CAPTURE_WORKLET = `
class PcmCapture extends AudioWorkletProcessor {
  process(inputs) {
    const channel = inputs[0] && inputs[0][0];
    if (channel) this.port.postMessage(channel.slice(0));
    return true;
  }
}
registerProcessor('pcm-capture', PcmCapture);
`;
const TARGET_RATE = 16000;
const SEND_SAMPLES = 1600; // 100 ms per WebSocket message

type LiveSession = {
  ws: WebSocket;
  ctx: AudioContext;
  pending: ArrayBuffer[];
  buffer: Int16Array;
  filled: number;
  result: Promise<LiveTranscriptionResult | null>;
};

export default class AudioRecorderPlayerWeb {
  private mediaRecorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private chunks: Blob[] = [];
  private currentPath = '';
  private live: LiveSession | null = null;

  async startRecorder(path: string): Promise<string> {
    this.currentPath = path;
    this.chunks = [];
    // Android's native recorder (the other platform this app ships on) just
    // captures the raw mic signal - no adaptive DSP. A bare `{audio: true}`
    // here instead lets the browser apply its own default echo
    // cancellation/noise suppression/auto gain control, which are
    // session- and ambient-noise-dependent (NOT deterministic run to run)
    // and measurably change loudness/timbre - this is a strong candidate for
    // why the SAME backend language-ID model is "perfect" on Android but
    // inconsistent on web (reported 2026-11-08): it isn't seeing a
    // consistent signal to begin with. Explicitly disabling all three asks
    // the browser for the closest thing to Android's raw-mic behavior.
    this.stream = await navigator.mediaDevices.getUserMedia({
      audio: {
        channelCount: 1,
        echoCancellation: false,
        noiseSuppression: false,
        autoGainControl: false,
      },
    });
    // Safari/WebKit (desktop and iOS) doesn't support 'audio/webm' at all -
    // MediaRecorder's constructor throws synchronously for an unsupported
    // mimeType, which previously made startRecorder() throw on every
    // Safari-based browser, silently falling back to the on-device
    // SpeechRecognition path (which can't auto-detect Punjabi vs English,
    // unlike the backend's real auto-detect - see startVoiceRecognition in
    // TranslationAppMobile.tsx). Try Safari's own supported type(s) too, and
    // as a last resort let the browser pick its own default rather than
    // throwing.
    const preferredTypes = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/aac'];
    const mimeType = preferredTypes.find(type => MediaRecorder.isTypeSupported(type));
    // Browser defaults (~230 kbps) made a 30s clip ~860 KB, ~2s of upload; 48 kbps is ample for speech.
    const options: MediaRecorderOptions = {audioBitsPerSecond: 48000, ...(mimeType ? {mimeType} : {})};
    this.mediaRecorder = new MediaRecorder(this.stream, options);
    this.mediaRecorder.ondataavailable = event => {
      if (event.data.size > 0) {
        this.chunks.push(event.data);
      }
    };
    // Safari/WebKit's MediaRecorder only writes correct duration/header
    // metadata (and reliably captures from the very start of the
    // recording) when given a timeslice - calling start() with no
    // argument is a known WebKit bug that can truncate/garble the
    // beginning of the clip (reported 2026-11-08: "hi how's it going?" on
    // Safari came back as garbled, misdetected-as-Punjabi text). Chrome/
    // Firefox handle both forms fine, so this is safe everywhere.
    this.mediaRecorder.start(250);
    return path;
  }

  // Web-only: streams the microphone (16 kHz mono PCM16) to the backend's
  // /stt-stream while recording, so speech is transcribed as the user talks.
  // Best effort - any failure just means finishLiveTranscription() returns null.
  async startLiveTranscription(url: string): Promise<void> {
    this.live = null;
    if (!this.stream || typeof AudioWorkletNode === 'undefined') {
      return;
    }
    try {
      const ws = new WebSocket(url);
      ws.binaryType = 'arraybuffer';
      const ctx = new AudioContext();
      const moduleUrl = URL.createObjectURL(new Blob([CAPTURE_WORKLET], {type: 'application/javascript'}));
      await ctx.audioWorklet.addModule(moduleUrl);
      URL.revokeObjectURL(moduleUrl);
      await ctx.resume();

      const session: LiveSession = {
        ws,
        ctx,
        pending: [],
        buffer: new Int16Array(SEND_SAMPLES),
        filled: 0,
        result: new Promise(resolve => {
          ws.onmessage = event => {
            try {
              resolve(JSON.parse(String(event.data)));
            } catch {
              resolve(null);
            }
          };
          ws.onerror = () => resolve(null);
          ws.onclose = () => resolve(null);
        }),
      };
      ws.onopen = () => {
        session.pending.forEach(chunk => ws.send(chunk));
        session.pending = [];
      };

      // Box-filter downsampling from the device rate (usually 48 kHz) to 16 kHz.
      const ratio = ctx.sampleRate / TARGET_RATE;
      let sum = 0;
      let count = 0;
      let progress = 0;
      const node = new AudioWorkletNode(ctx, 'pcm-capture');
      node.port.onmessage = (event: MessageEvent<Float32Array>) => {
        for (const sample of event.data) {
          sum += sample;
          count += 1;
          progress += 1;
          if (progress >= ratio) {
            const value = Math.max(-1, Math.min(1, sum / count));
            session.buffer[session.filled++] = value < 0 ? value * 0x8000 : value * 0x7fff;
            sum = 0;
            count = 0;
            progress -= ratio;
            if (session.filled === SEND_SAMPLES) {
              this.sendLiveChunk(session);
            }
          }
        }
      };
      const silent = ctx.createGain();
      silent.gain.value = 0;
      ctx.createMediaStreamSource(this.stream).connect(node);
      node.connect(silent).connect(ctx.destination);
      this.live = session;
    } catch (error) {
      console.warn('Live transcription unavailable:', error);
      this.live = null;
    }
  }

  private sendLiveChunk(session: LiveSession): void {
    if (!session.filled) {
      return;
    }
    const chunk = session.buffer.slice(0, session.filled).buffer;
    session.filled = 0;
    if (session.ws.readyState === WebSocket.OPEN) {
      session.ws.send(chunk);
    } else if (session.ws.readyState === WebSocket.CONNECTING) {
      session.pending.push(chunk);
    }
  }

  // Ends the live stream and waits (up to timeoutMs) for the backend's transcript.
  async finishLiveTranscription(timeoutMs: number): Promise<LiveTranscriptionResult | null> {
    const session = this.live;
    this.live = null;
    if (!session) {
      return null;
    }
    this.sendLiveChunk(session);
    const sendStop = () => session.ws.send('stop');
    if (session.ws.readyState === WebSocket.OPEN) {
      sendStop();
    } else if (session.ws.readyState === WebSocket.CONNECTING) {
      session.ws.addEventListener('open', sendStop);
    }
    const timeout = new Promise<null>(resolve => setTimeout(() => resolve(null), timeoutMs));
    const result = await Promise.race([session.result, timeout]);
    session.ctx.close().catch(() => {});
    try {
      session.ws.close();
    } catch {
      // already closed
    }
    return result;
  }

  async stopRecorder(): Promise<string> {
    return new Promise(resolve => {
      if (!this.mediaRecorder) {
        resolve(this.currentPath);
        return;
      }
      this.mediaRecorder.onstop = () => {
        const blob = new Blob(this.chunks, {type: this.mediaRecorder?.mimeType || 'audio/webm'});
        putBlob(this.currentPath, blob);
        this.stream?.getTracks().forEach(track => track.stop());
        resolve(this.currentPath);
      };
      this.mediaRecorder.stop();
    });
  }
}
