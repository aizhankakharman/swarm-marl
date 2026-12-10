// SwarmNavEnv ported 1:1 from swarm_env.py, plus the MAPPO actor, RVO and APF.
const SIM = (() => {
  const S2 = Math.SQRT1_2;
  const DIRS = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [S2, S2], [S2, -S2], [-S2, S2], [-S2, -S2]];
  const L = 10, R = 0.25, GR = 0.4, SENSE = 3, KN = 3, SPEED = 0.25, NR = 16;
  const RAYS = Array.from({ length: NR }, (_, k) => [Math.cos(k * 2 * Math.PI / NR), Math.sin(k * 2 * Math.PI / NR)]);

  function mulberry32(a) {
    return () => { a |= 0; a = a + 0x6D2B79F5 | 0; let t = Math.imul(a ^ a >>> 15, 1 | a); t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t; return ((t ^ t >>> 14) >>> 0) / 4294967296; };
  }

  class World {
    constructor(seed = 1) { this.rng = mulberry32(seed); this.human = -1; this.reset('random', 4); }
    U(a, b) { return a + (b - a) * this.rng(); }

    freeOf(p, others, gap) {
      for (const o of this.obs) if (Math.hypot(o.x - p[0], o.y - p[1]) - o.r < R + 0.3) return false;
      for (const q of others) if (Math.hypot(p[0] - q[0], p[1] - q[1]) < gap) return false;
      return true;
    }

    reset(kind, N) {
      this.kind = kind; this.N = N; this.obs = [];
      const starts = [], goals = [];
      if (kind === 'corridor') {
        const gy = this.U(3.5, L - 3.5);
        for (const x of [4.4, 5.0, 5.6]) for (let y = 0.25; y < L; y += 0.5) if (Math.abs(y - gy) >= 0.85) this.obs.push({ x, y, r: 0.3 });
        for (let i = 0; i < N; i++) {
          let s, g;
          for (let k = 0; k < 500; k++) {
            let sx = this.U(0.6, 3.4), gx = this.U(6.6, 9.4);
            if (i % 2) { sx = L - sx; gx = L - gx; }
            s = [sx, this.U(0.6, L - 0.6)]; g = [gx, this.U(0.6, L - 0.6)];
            if (starts.every(q => Math.hypot(s[0] - q[0], s[1] - q[1]) >= 1.0) && goals.every(q => Math.hypot(g[0] - q[0], g[1] - q[1]) >= 1.2)) break;
          }
          starts.push(s); goals.push(g);
        }
      } else {
        if (kind === 'random') for (let m = 0; m < 4; m++) { const r = this.U(0.6, 1.1); this.obs.push({ r, x: this.U(2.5, L - 2.5), y: this.U(2.5, L - 2.5) }); }
        for (let i = 0; i < N; i++) {
          let s, g;
          for (let k = 0; k < 500; k++) {
            s = [this.U(R + 0.2, L - R - 0.2), this.U(R + 0.2, L - R - 0.2)];
            g = [this.U(R + 0.2, L - R - 0.2), this.U(R + 0.2, L - R - 0.2)];
            if (Math.hypot(s[0] - g[0], s[1] - g[1]) >= 5 && this.freeOf(s, starts, 1.0) && this.freeOf(g, goals, 1.2)) break;
          }
          starts.push(s); goals.push(g);
        }
      }
      this.pos = starts; this.goal = goals; this.start = null;
      this.restart();
    }

    restart() {   // same map and goals, robots back to their start
      if (this.start) this.pos = this.start.map(p => p.slice());
      this.start = this.pos.map(p => p.slice());
      this.lm = this.pos.map(() => [0, 0]);
      this.done = this.pos.map(() => false);
      this.t = 0; this.collAgent = 0; this.collObst = 0; this.delivered = 0;
      this.hits = this.pos.map(() => false);
    }

    newGoal(i) {   // endless delivery: a fresh goal for robot i
      const others = this.goal.filter((_, j) => j !== i);
      for (let k = 0; k < 500; k++) {
        let g;
        if (this.kind === 'corridor') {
          const toRight = this.pos[i][0] < L / 2;
          g = [toRight ? this.U(6.6, 9.4) : this.U(0.6, 3.4), this.U(0.6, L - 0.6)];
        } else g = [this.U(R + 0.2, L - R - 0.2), this.U(R + 0.2, L - R - 0.2)];
        if (Math.hypot(g[0] - this.pos[i][0], g[1] - this.pos[i][1]) >= 4 && this.freeOf(g, others, 1.2)) { this.goal[i] = g; break; }
      }
      this.done[i] = false;
    }

    rayDistances(i) {
      const p = this.pos[i], out = new Array(NR);
      for (let k = 0; k < NR; k++) {
        const [ux, uy] = RAYS[k]; let t = Infinity;
        const test = (cx, cy, Rad) => {
          const rx = cx - p[0], ry = cy - p[1], tc = rx * ux + ry * uy, d2 = rx * rx + ry * ry - tc * tc;
          if (d2 <= Rad * Rad && tc > 0) t = Math.min(t, Math.max(tc - Math.sqrt(Math.max(Rad * Rad - d2, 0)), 0));
        };
        for (const o of this.obs) test(o.x, o.y, o.r + R);
        for (let j = 0; j < this.N; j++) if (j !== i) test(this.pos[j][0], this.pos[j][1], 2 * R);
        const lo = R, hi = L - R;
        const tx = ux > 1e-9 ? (hi - p[0]) / ux : ux < -1e-9 ? (lo - p[0]) / ux : Infinity;
        const ty = uy > 1e-9 ? (hi - p[1]) / uy : uy < -1e-9 ? (lo - p[1]) / uy : Infinity;
        out[k] = Math.min(t, tx, ty);
      }
      return out;
    }

    observe(i) {
      const f = new Float32Array(41), p = this.pos[i];
      const gx = this.goal[i][0] - p[0], gy = this.goal[i][1] - p[1];
      f[0] = gx / L; f[1] = gy / L; f[2] = Math.hypot(gx, gy) / L; f[3] = p[0] / L; f[4] = p[1] / L;
      const nb = [];
      for (let j = 0; j < this.N; j++) if (j !== i) nb.push([Math.hypot(this.pos[j][0] - p[0], this.pos[j][1] - p[1]), j]);
      nb.sort((a, b) => a[0] - b[0] || a[1] - b[1]);
      for (let k = 0; k < Math.min(KN, nb.length); k++) {
        const [d, j] = nb[k], b = 5 + 6 * k;
        if (d < SENSE) {
          f[b] = (this.pos[j][0] - p[0]) / SENSE; f[b + 1] = (this.pos[j][1] - p[1]) / SENSE;
          f[b + 2] = (this.lm[j][0] - this.lm[i][0]) / SPEED; f[b + 3] = (this.lm[j][1] - this.lm[i][1]) / SPEED;
          f[b + 4] = this.done[j] ? 1 : 0; f[b + 5] = 1;
        }
      }
      const rd = this.rayDistances(i);
      for (let k = 0; k < NR; k++) f[23 + k] = 1 - Math.min(Math.max(rd[k], 0), SENSE) / SENSE;
      f[39] = this.lm[i][0] / SPEED; f[40] = this.lm[i][1] / SPEED;
      return f;
    }

    step(actions) {
      const N = this.N, old = this.pos.map(p => p.slice()), alive = this.done.map(d => !d);
      let nw = old.map((p, i) => {
        const d = DIRS[actions[i]], m = alive[i] ? SPEED : 0;
        return [Math.min(Math.max(p[0] + d[0] * m, R), L - R), Math.min(Math.max(p[1] + d[1] * m, R), L - R)];
      });
      const hitO = nw.map((p, i) => alive[i] && this.obs.some(o => Math.hypot(p[0] - o.x, p[1] - o.y) - o.r - R < 0));
      nw = nw.map((p, i) => hitO[i] ? old[i].slice() : p);
      this.collObst += hitO.filter(Boolean).length;
      let hitA = new Array(N).fill(false);
      for (let pass = 0; pass < 2; pass++) {
        const h = new Array(N).fill(false); let any = false, pairs = 0;
        for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++)
          if (Math.hypot(nw[i][0] - nw[j][0], nw[i][1] - nw[j][1]) < 2 * R) { h[i] = h[j] = true; any = true; pairs++; }
        if (!any) break;
        if (pass === 0) { hitA = h; this.collAgent += pairs; }
        nw = nw.map((p, i) => h[i] ? old[i].slice() : p);
      }
      this.lm = nw.map((p, i) => [p[0] - old[i][0], p[1] - old[i][1]]);
      this.pos = nw; this.t++;
      this.hits = hitA.map((h, i) => (h || hitO[i]) && alive[i]);
      const arrived = [];
      for (let i = 0; i < N; i++) {
        if (i === this.human) continue;
        if (alive[i] && Math.hypot(nw[i][0] - this.goal[i][0], nw[i][1] - this.goal[i][1]) < GR) { this.done[i] = true; arrived.push(i); }
      }
      return arrived;
    }
  }

  // ---------------- MAPPO actor (41 -> 128 -> 128 -> 9, tanh), weights from runs/mappo_curr_s0.pt
  function makeActor(b64) {
    const bin = atob(b64), buf = new ArrayBuffer(bin.length), u8 = new Uint8Array(buf);
    for (let i = 0; i < bin.length; i++) u8[i] = bin.charCodeAt(i);
    const w = new Float32Array(buf); let o = 0;
    const take = n => { const a = w.subarray(o, o + n); o += n; return a; };
    const W1 = take(128 * 41), b1 = take(128), W2 = take(128 * 128), b2 = take(128), W3 = take(9 * 128), b3 = take(9);
    const lin = (W, b, x, nin, nout, act) => {
      const y = new Float32Array(nout);
      for (let r = 0; r < nout; r++) { let s = b[r]; const off = r * nin; for (let c = 0; c < nin; c++) s += W[off + c] * x[c]; y[r] = act ? Math.tanh(s) : s; }
      return y;
    };
    return x => lin(W3, b3, lin(W2, b2, lin(W1, b1, x, 41, 128, true), 128, 128, true), 128, 9, false);
  }

  function sample(logits, rng) {
    const m = Math.max(...logits); let z = 0; const p = Array.from(logits, l => (z += Math.exp(l - m), Math.exp(l - m)));
    let u = rng() * z;
    for (let k = 0; k < p.length; k++) { u -= p[k]; if (u <= 0) return k; }
    return p.length - 1;
  }

  // ---------------- baselines (same as baselines.py)
  function ttc(px, py, wx, wy, Rad) {
    const pp = px * px + py * py, pw = px * wx + py * wy, ww = wx * wx + wy * wy + 1e-12;
    if (pp < Rad * Rad) return pw > 0 ? 0 : Infinity;
    const disc = pw * pw - ww * (pp - Rad * Rad);
    if (disc < 0 || pw <= 0) return Infinity;
    return Math.max((pw - Math.sqrt(disc)) / ww, 0);
  }

  function rvoAction(wd, i, weight = 2, margin = 0.05, horizon = 6) {
    const p = wd.pos[i], gx = wd.goal[i][0] - p[0], gy = wd.goal[i][1] - p[1], dg = Math.hypot(gx, gy) + 1e-8;
    const sp = Math.min(SPEED, dg), vp = [gx / dg * sp, gy / dg * sp];
    let best = 0, bestC = Infinity;
    for (let k = 0; k < 9; k++) {
      const vx = DIRS[k][0] * SPEED, vy = DIRS[k][1] * SPEED; let t = Infinity;
      for (let j = 0; j < wd.N; j++) if (j !== i)
        t = Math.min(t, ttc(wd.pos[j][0] - p[0], wd.pos[j][1] - p[1], 2 * vx - wd.lm[i][0] - wd.lm[j][0], 2 * vy - wd.lm[i][1] - wd.lm[j][1], 2 * R + margin));
      for (const o of wd.obs) t = Math.min(t, ttc(o.x - p[0], o.y - p[1], vx, vy, o.r + R + margin));
      if (t > horizon) t = Infinity;
      const c = weight / Math.max(t, 1e-3) + Math.hypot(vp[0] - vx, vp[1] - vy) / SPEED;
      if (c < bestC) { bestC = c; best = k; }
    }
    return best;
  }

  function apfAction(wd, i) {
    const p = wd.pos[i], gx = wd.goal[i][0] - p[0], gy = wd.goal[i][1] - p[1], dg = Math.hypot(gx, gy) + 1e-8;
    let fx = gx / dg, fy = gy / dg;
    for (let j = 0; j < wd.N; j++) if (j !== i) {
      const rx = p[0] - wd.pos[j][0], ry = p[1] - wd.pos[j][1], d = Math.hypot(rx, ry), gap = Math.max(d - 2 * R, 1e-3);
      if (gap < 1.2) { const m = 0.6 * (1 / gap - 1 / 1.2) / (gap * gap); fx += m * rx / d; fy += m * ry / d; }
    }
    for (const o of wd.obs) {
      const rx = p[0] - o.x, ry = p[1] - o.y, cd = Math.hypot(rx, ry) + 1e-8, gap = Math.max(cd - o.r - R, 1e-3);
      if (gap < 1.0) { const m = 0.1 * (1 / gap - 1) / (gap * gap); fx += m * rx / cd; fy += m * ry / cd; }
    }
    let best = 1, bs = -Infinity;
    for (let k = 1; k < 9; k++) { const s = fx * DIRS[k][0] + fy * DIRS[k][1]; if (s > bs) { bs = s; best = k; } }
    return best;
  }

  return { World, makeActor, sample, rvoAction, apfAction, DIRS, L, R, GR, SENSE, SPEED, RAYS, mulberry32 };
})();
if (typeof module !== 'undefined') module.exports = SIM;
