/**
 * audio-output.js — Gemini output PCM playback in the browser.
 */

// 割り込みで音を止めるときのフェード時間。ゼロで切るとプツッと鳴って耳障りになる。
const FADE_OUT_SEC = 0.04;

class AudioOutputPlayer {
  constructor() {
    this._ctx = null;
    this._gain = null;
    this._enabled = false;
    this._nextStartTime = 0;
    this._sources = new Set();
    this._onDiscarded = null;
  }

  get isEnabled() {
    return this._enabled;
  }

  /** 破棄した音声の長さ(ms)を通知するコールバックを登録する。 */
  setDiscardedCallback(callback) {
    this._onDiscarded = callback;
  }

  /** まだ鳴っていない、予約済み音声の残り秒数。 */
  get pendingSeconds() {
    if (!this._ctx) return 0;
    return Math.max(0, this._nextStartTime - this._ctx.currentTime);
  }

  async enable() {
    this._enabled = true;
    const ctx = this._ensureContext();
    if (ctx.state === 'suspended') {
      await ctx.resume();
    }
    this._nextStartTime = Math.max(this._nextStartTime, ctx.currentTime + 0.06);
  }

  disable() {
    this._enabled = false;
    this.clear();
  }

  /** @param {string} [turnId] 捨てる音声の発話。破棄した長さと一緒に通知する。 */
  clear(turnId) {
    const discardedMs = this.pendingSeconds * 1000;

    if (this._ctx && this._gain) {
      const now = this._ctx.currentTime;
      const gain = this._gain.gain;
      const fadeEnd = now + FADE_OUT_SEC;
      // 音量の復帰まで AudioParam のタイムライン上で予約する。setTimeout に頼ると、
      // タブが裏に回ったり OBS のブラウザソースが詰まったときに復帰が遅れ、
      // 次の実況が無音のまま流れてしまう（途切れるより悪い）。
      try {
        gain.cancelScheduledValues(now);
        gain.setValueAtTime(gain.value, now);
        gain.linearRampToValueAtTime(0, fadeEnd);
        gain.setValueAtTime(1, fadeEnd + 0.001);
      } catch (e) {
        gain.value = 1;
      }
      for (const source of this._sources) {
        try {
          source.stop(fadeEnd);
        } catch (e) {
          // Source may already have ended.
        }
      }
      this._sources.clear();
      // 復帰が完了した後から次の音声を並べる。
      this._nextStartTime = fadeEnd + 0.02;
    } else {
      for (const source of this._sources) {
        try {
          source.stop();
        } catch (e) {
          // Source may already have ended.
        }
      }
      this._sources.clear();
    }

    if (discardedMs > 1 && this._onDiscarded) {
      try {
        this._onDiscarded(discardedMs, turnId);
      } catch (e) {
        // 通知に失敗しても再生には影響させない。
      }
    }
  }

  enqueue({ data, sample_rate: sampleRate = 24000, channels = 1 } = {}) {
    if (!this._enabled || !data) return;

    const ctx = this._ensureContext();
    if (ctx.state === 'suspended') {
      ctx.resume();
    }

    const bytes = this._fromBase64(data);
    const frames = Math.floor(bytes.byteLength / (2 * channels));
    if (frames <= 0) return;

    const buffer = ctx.createBuffer(channels, frames, sampleRate);
    const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);

    for (let ch = 0; ch < channels; ch++) {
      const out = buffer.getChannelData(ch);
      for (let frame = 0; frame < frames; frame++) {
        const offset = (frame * channels + ch) * 2;
        out[frame] = view.getInt16(offset, true) / 32768;
      }
    }

    const source = ctx.createBufferSource();
    source.buffer = buffer;
    source.connect(this._gain);
    source.onended = () => this._sources.delete(source);

    const startAt = Math.max(ctx.currentTime + 0.02, this._nextStartTime);
    source.start(startAt);
    this._nextStartTime = startAt + buffer.duration;
    this._sources.add(source);
  }

  _ensureContext() {
    if (!this._ctx) {
      this._ctx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (!this._gain) {
      this._gain = this._ctx.createGain();
      this._gain.gain.value = 1;
      this._gain.connect(this._ctx.destination);
    }
    return this._ctx;
  }

  _fromBase64(b64) {
    const binary = atob(b64);
    const bytes = new Uint8Array(binary.length);
    for (let i = 0; i < binary.length; i++) {
      bytes[i] = binary.charCodeAt(i);
    }
    return bytes;
  }
}
