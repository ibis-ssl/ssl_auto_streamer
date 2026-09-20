/**
 * sounds.js — Web Audio API によるブラウザ効果音マネージャ
 * 外部音声ファイル不要。合成音のみ使用。
 *
 * 効果音は「何か起きた」と気づかせるためのもので、実況の邪魔をしてはいけない。
 * そのため2つの方針を置く:
 *
 * 1. 耳につく波形（sawtooth / square の高次倍音）を使わず、ピークを低く揃える。
 * 2. 同じ系統の音を続けて鳴らさない。サーバは検知したイベントをクールダウンなしで
 *    push してくるので（app.py の _on_detected_event は push_event を種別クールダウンの
 *    手前で呼ぶ）、COLLISION の連続やセットプレー連鎖で効果音だけが連打される。
 */

/**
 * 系統ごとのピーク音量。実況（TTS）の下に敷く小さな合図であって、
 * 単体で気持ちよく鳴る大きさにはしない。上げるとすぐ耳につくので、
 * 触るときは 0.01 刻みで。音量調整はここだけ見ればよい。
 */
const SFX_PEAK = {
  goal: 0.07,
  shot: 0.025,
  foul: 0.02,
  whistle: 0.05,
  beep: 0.02,
};

/** 同じ系統をこの間隔より詰めて鳴らさない（ミリ秒）。 */
const SFX_MIN_INTERVAL_MS = 5000;

/**
 * イベント種別 → 鳴らす音。
 * family がクールダウンの単位なので、セットプレー連鎖のビープは1つにまとまる。
 */
const SFX_FOR_EVENT = {
  GOAL:                     { family: 'goal' },
  SHOT:                     { family: 'shot' },
  FAST_SHOT:                { family: 'shot' },
  FOUL:                     { family: 'foul' },
  COLLISION:                { family: 'foul' },
  INVALID_GOAL:             { family: 'foul' },
  BALL_PLACEMENT_FAILED:    { family: 'foul' },
  PENALTY_KICK_FAILED:      { family: 'foul' },
  EMERGENCY_STOP:           { family: 'foul' },
  HALF_TIME:                { family: 'whistle', count: 1 },
  GAME_END:                 { family: 'whistle', count: 3 },
  INPLAY_START:             { family: 'beep', freq: 660, duration: 0.09 },
  KICKOFF:                  { family: 'beep', freq: 560, duration: 0.07 },
  PENALTY:                  { family: 'beep', freq: 560, duration: 0.07 },
  FREE_KICK:                { family: 'beep', freq: 560, duration: 0.07 },
  BALL_PLACEMENT:           { family: 'beep', freq: 560, duration: 0.07 },
  BALL_PLACEMENT_SUCCEEDED: { family: 'beep', freq: 560, duration: 0.07 },
  PREPARED:                 { family: 'beep', freq: 560, duration: 0.07 },
  SAVE:                     { family: 'beep', freq: 520, duration: 0.07 },
};

class SoundManager {
  constructor() {
    this._ctx = null;
    this._enabled = true;
    this._lastPlayedAt = {};
  }

  enable()   { this._enabled = true; }
  disable()  { this._enabled = false; }
  toggle()   { this._enabled = !this._enabled; return this._enabled; }
  isEnabled() { return this._enabled; }

  /** ユーザー操作後に呼び出してAudioContextを初期化する（自動再生ポリシー対策） */
  warmup() { this._ctx_ensure(); }

  /** イベント種別に応じた音を再生 */
  playForEvent(eventType) {
    if (!this._enabled) return;

    const spec = SFX_FOR_EVENT[eventType];
    if (!spec) return;
    if (!this._allow(spec.family)) return;

    switch (spec.family) {
      case 'goal':    this._playGoal(); break;
      case 'shot':    this._playShot(); break;
      case 'foul':    this._playFoul(); break;
      case 'whistle': this._playWhistle(spec.count); break;
      case 'beep':    this._playBeep(spec.freq, spec.duration); break;
    }
  }

  /** 直前に同じ系統を鳴らしていないか。鳴らしてよいなら時刻を更新して true。 */
  _allow(family) {
    const now = Date.now();
    if (now - (this._lastPlayedAt[family] || 0) < SFX_MIN_INTERVAL_MS) return false;
    this._lastPlayedAt[family] = now;
    return true;
  }

  _ctx_ensure() {
    if (!this._ctx) {
      this._ctx = new (window.AudioContext || window.webkitAudioContext)();
    }
    if (this._ctx.state === 'suspended') {
      this._ctx.resume();
    }
    return this._ctx;
  }

  /** OscillatorNode + GainNode を生成し destination へ接続して返す */
  _tone(type = 'sine') {
    const ctx = this._ctx_ensure();
    const osc = ctx.createOscillator();
    const gain = ctx.createGain();
    osc.connect(gain);
    gain.connect(ctx.destination);
    osc.type = type;
    return { ctx, osc, gain };
  }

  /** ゴール: 上昇する3音 */
  _playGoal() {
    const freqs = [523, 659, 784]; // C5, E5, G5
    freqs.forEach((freq, i) => {
      const { ctx, osc, gain } = this._tone('sine');
      osc.frequency.value = freq;
      const t = ctx.currentTime + i * 0.12;
      gain.gain.setValueAtTime(0, t);
      gain.gain.linearRampToValueAtTime(SFX_PEAK.goal, t + 0.02);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.5);
      osc.start(t);
      osc.stop(t + 0.5);
    });
  }

  /** シュート: 短い打撃音。square だと痛いので triangle で角を落とす。 */
  _playShot() {
    const { ctx, osc, gain } = this._tone('triangle');
    osc.frequency.setValueAtTime(260, ctx.currentTime);
    osc.frequency.exponentialRampToValueAtTime(80, ctx.currentTime + 0.1);
    gain.gain.setValueAtTime(SFX_PEAK.shot, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.15);
    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + 0.15);
  }

  /** ファール: 低めの短い合図。sawtooth の2連打はブザーそのもので耳に障る。 */
  _playFoul() {
    const { ctx, osc, gain } = this._tone('triangle');
    osc.frequency.value = 330;
    gain.gain.setValueAtTime(SFX_PEAK.foul, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + 0.16);
    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + 0.16);
  }

  /**
   * ホイッスル: 滑らかに減衰する正弦波
   * @param {number} count 回数
   */
  _playWhistle(count) {
    for (let i = 0; i < count; i++) {
      const { ctx, osc, gain } = this._tone('sine');
      osc.frequency.value = 880;
      const t = ctx.currentTime + i * 0.55;
      gain.gain.setValueAtTime(SFX_PEAK.whistle, t);
      gain.gain.exponentialRampToValueAtTime(0.001, t + 0.5);
      osc.start(t);
      osc.stop(t + 0.5);
    }
  }

  /** 単発ビープ */
  _playBeep(freq, duration) {
    const { ctx, osc, gain } = this._tone('sine');
    osc.frequency.value = freq;
    gain.gain.setValueAtTime(SFX_PEAK.beep, ctx.currentTime);
    gain.gain.exponentialRampToValueAtTime(0.001, ctx.currentTime + duration);
    osc.start(ctx.currentTime);
    osc.stop(ctx.currentTime + duration);
  }
}
