/**
 * audio-input.js — マイク音声キャプチャ・PCM変換モジュール
 *
 * PTT用ストリーミング方式: 録音中はチャンク単位でコールバックを呼び出す。
 * 話し始めと話し終わりは audio_start / audio_end で明示するので、無音は送らない。
 */
class AudioInputCapture {
  constructor({ onAudioChunk } = {}) {
    this._onAudioChunk = onAudioChunk;
    this._stream = null;
    this._audioContext = null;
    this._processor = null;
    this._isCapturing = false;
    this._needsResample = false;
    this._stopRequested = false;
  }

  /** @returns {Promise<boolean>} 録音を始められたか */
  async start() {
    if (this._isCapturing) return true;

    try {
      this._stream = await navigator.mediaDevices.getUserMedia({
        audio: { channelCount: 1, echoCancellation: true, noiseSuppression: true }
      });
    } catch (e) {
      console.error('Microphone access denied:', e);
      return false;
    }
    if (this._stopRequested) {
      this._stream.getTracks().forEach(t => t.stop());
      this._stream = null;
      return false;
    }

    this._audioContext = new AudioContext({ sampleRate: 16000 });
    const source = this._audioContext.createMediaStreamSource(this._stream);
    const actualRate = this._audioContext.sampleRate;
    this._needsResample = actualRate !== 16000;

    this._processor = this._audioContext.createScriptProcessor(4096, 1, 1);
    this._processor.onaudioprocess = (e) => {
      if (!this._isCapturing) return;
      const inputData = e.inputBuffer.getChannelData(0);
      const pcmFloat = this._needsResample
        ? this._resample(inputData, actualRate, 16000)
        : inputData;

      const pcm16 = new Int16Array(pcmFloat.length);
      for (let i = 0; i < pcmFloat.length; i++) {
        const s = Math.max(-1, Math.min(1, pcmFloat[i]));
        pcm16[i] = s < 0 ? s * 0x8000 : s * 0x7FFF;
      }

      if (this._onAudioChunk) {
        this._onAudioChunk(this._toBase64(new Uint8Array(pcm16.buffer)));
      }
    };

    source.connect(this._processor);
    this._processor.connect(this._audioContext.destination);
    this._isCapturing = true;
    return true;
  }

  /** PTTリリース時に呼ぶ。発話の終わりは、呼び出し側が audio_end で知らせる。 */
  async stop() {
    this._isCapturing = false;
    // start() がマイクの許可を待っている間に離されることがある
    this._stopRequested = true;
    if (this._stream) {
      this._stream.getTracks().forEach(t => t.stop());
      this._stream = null;
    }
    if (this._processor) { this._processor.disconnect(); this._processor = null; }
    if (this._audioContext) { await this._audioContext.close(); this._audioContext = null; }
  }

  get isCapturing() { return this._isCapturing; }

  _resample(input, fromRate, toRate) {
    const ratio = fromRate / toRate;
    const newLen = Math.round(input.length / ratio);
    const out = new Float32Array(newLen);
    for (let i = 0; i < newLen; i++) {
      const src = i * ratio;
      const lo = Math.floor(src);
      const hi = Math.min(lo + 1, input.length - 1);
      out[i] = input[lo] * (1 - (src - lo)) + input[hi] * (src - lo);
    }
    return out;
  }

  _toBase64(bytes) {
    let binary = '';
    const CHUNK = 8192;
    for (let i = 0; i < bytes.length; i += CHUNK) {
      binary += String.fromCharCode(...bytes.subarray(i, i + CHUNK));
    }
    return btoa(binary);
  }
}
