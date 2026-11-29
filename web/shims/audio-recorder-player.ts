// Web replacement for 'react-native-audio-recorder-player', backed by
// MediaRecorder. Recorded audio is kept in the virtual-fs registry (see
// virtual-fs.ts) under the same fake path the app already uses, so the
// RNFS.readFile() shim can hand it to the backend afterwards exactly like
// the real app does with an actual file on disk.
import {fileToBase64, putBlob} from './virtual-fs';

export default class AudioRecorderPlayerWeb {
  private mediaRecorder: MediaRecorder | null = null;
  private stream: MediaStream | null = null;
  private chunks: Blob[] = [];
  private currentPath = '';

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

  // Web-only: everything recorded so far as one playable file (the first chunk carries the header).
  async getRecordingSoFarBase64(): Promise<string | null> {
    if (!this.mediaRecorder || this.mediaRecorder.state !== 'recording' || !this.chunks.length) {
      return null;
    }
    return fileToBase64(new Blob(this.chunks, {type: this.mediaRecorder.mimeType || 'audio/webm'}));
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
