// KBTU building world: robots drive in the corridors of the 1st floor.
// MAPPO does the local driving, a route guide gives it nearby waypoints.
const KBTU = (() => {
  const S2 = Math.SQRT1_2;
  const DIRS = [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1], [S2, S2], [S2, -S2], [-S2, S2], [-S2, -S2]];
  const R = 0.25, GR = 0.4, SENSE = 3, KN = 3, SPEED = 0.25, NR = 16, L = 10;
  const RAYS = Array.from({ length: NR }, (_, k) => [Math.cos(k * 2 * Math.PI / NR), Math.sin(k * 2 * Math.PI / NR)]);
  
  // ---------- map: free cells and safe cells (robot centre at least R from a wall)
  function buildMap(data) {
    // data.rle: run lengths of free space (0-run, 1-run, ...) read from the floor plan
    const PX = data.px, W = data.size, H = data.size, free = new Uint8Array(W * H), safe = new Uint8Array(W * H);
    const bin = typeof atob === 'function' ? Uint8Array.from(atob(data.rle), c => c.charCodeAt(0)) : new Uint8Array(Buffer.from(data.rle, 'base64'));
    const runs = new Uint32Array(bin.buffer, bin.byteOffset, bin.byteLength / 4);
    let p = 0; for (let k = 0; k < runs.length; k++) { if (k & 1) free.fill(1, p, p + runs[k]); p += runs[k]; }
    const rp = 2, disk = [];                      // robot centre stays 2 px (0.24 m) away from walls
    for (let dy = -rp; dy <= rp; dy++) for (let dx = -rp; dx <= rp; dx++) if (dx * dx + dy * dy <= rp * rp + 1) disk.push(dy * W + dx);
    for (let y = rp; y < H - rp; y++) for (let x = rp; x < W - rp; x++) {
      const i = y * W + x; if (!free[i]) continue;
      let ok = true; for (const d of disk) if (!free[i + d]) { ok = false; break; }
      if (ok) safe[i] = 1;
    }
    // routes use only places with a bit more room, so a robot never plans through a gap it cannot really pass
    const cells = [];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x; if (safe[i] && safe[i + 1] && safe[i - 1] && safe[i + W] && safe[i - W]) cells.push(i); }
    const idx = new Int32Array(W * H).fill(-1); cells.forEach((c, k) => idx[c] = k);
    // a little looser mask for moving, so robots do not get caught on one pixel in a narrow door
    const move = new Uint8Array(W * H), d1 = [0, 1, -1, W, -W];
    for (let y = 1; y < H - 1; y++) for (let x = 1; x < W - 1; x++) { const i = y * W + x; if (free[i] && d1.every(d => free[i + d])) move[i] = 1; }
    return { PX, W, free, safe, move, idx, cells, fields: new Map() };
  }
  const cellOf = (M, x, y) => Math.round(y / M.PX) * M.W + Math.round(x / M.PX);   // x, y in metres
  const canMove = (M, x, y) => { const px = Math.round(x / M.PX), py = Math.round(y / M.PX); return px >= 0 && py >= 0 && px < M.W && py < M.W && M.move[py * M.W + px] === 1; };
  const isSafe = (M, x, y) => { const px = Math.round(x / M.PX), py = Math.round(y / M.PX); return px >= 0 && py >= 0 && px < M.W && py < M.W && M.safe[py * M.W + px] === 1; };

  // walking distance (m) from every safe cell to a goal: Dijkstra on the grid
  function field(M, key, gx, gy) {
    const W = M.W;
    if (M.fields.has(key)) return M.fields.get(key);
    const n = M.cells.length, d = new Float64Array(n).fill(Infinity);
    let s = M.idx[cellOf(M, gx, gy)];
    if (s < 0) { let best = Infinity; M.cells.forEach((c, k) => { const dx = (c % W) * M.PX - gx, dy = Math.floor(c / W) * M.PX - gy, q = dx * dx + dy * dy; if (q < best) { best = q; s = k; } }); }
    // binary heap on typed arrays (fast)
    let cap = 1 << 16, hk = new Float64Array(cap), hv = new Int32Array(cap), hn = 0;
    const push = (key, v) => {
      if (hn === cap) { cap *= 2; const k2 = new Float64Array(cap), v2 = new Int32Array(cap); k2.set(hk); v2.set(hv); hk = k2; hv = v2; }
      let i = hn++; while (i > 0) { const p = (i - 1) >> 1; if (hk[p] <= key) break; hk[i] = hk[p]; hv[i] = hv[p]; i = p; } hk[i] = key; hv[i] = v;
    };
    const pop = () => {
      const v = hv[0], k = hk[0], lk = hk[--hn], lv = hv[hn]; let i = 0;
      for (;;) { let c = 2 * i + 1; if (c >= hn) break; if (c + 1 < hn && hk[c + 1] < hk[c]) c++; if (hk[c] >= lk) break; hk[i] = hk[c]; hv[i] = hv[c]; i = c; }
      hk[i] = lk; hv[i] = lv; popK = k; return v;
    };
    let popK = 0;
    const OFF = [1, -1, W, -W, W + 1, W - 1, -W + 1, -W - 1], WT = [1, 1, 1, 1, Math.SQRT2, Math.SQRT2, Math.SQRT2, Math.SQRT2].map(w => w * M.PX);
    d[s] = 0; push(0, s);
    while (hn > 0) {
      const k = pop(), dk = popK; if (dk > d[k] + 1e-4) continue;
      const c = M.cells[k];
      for (let q = 0; q < 8; q++) {
        const j = M.idx[c + OFF[q]]; if (j < 0) continue;
        const nd = dk + WT[q]; if (nd < d[j]) { d[j] = nd; push(nd, j); }
      }
    }
    const out = Float32Array.from(d); M.fields.set(key, out); return out;
  }
  const fval = (M, F, x, y) => {   // walking distance at a point (looks at close cells if the point itself is next to a wall)
    const c = cellOf(M, x, y); let k = M.idx[c]; if (k >= 0) return F[k];
    let best = Infinity;
    for (let r = 1; r <= 4 && best === Infinity; r++) for (let dy = -r; dy <= r; dy++) for (let dx = -r; dx <= r; dx++) {
      const j = M.idx[c + dy * M.W + dx]; if (j >= 0 && F[j] + Math.hypot(dx, dy) * M.PX < best) best = F[j] + Math.hypot(dx, dy) * M.PX;
    }
    return best;
  };

  // straight line of safe cells between two points
  function clearLine(M, ax, ay, bx, by) {
    const L2 = Math.hypot(bx - ax, by - ay), n = Math.ceil(L2 / (M.PX * 0.5));
    for (let s = 1; s <= n; s++) { const t = s / n; if (!isSafe(M, ax + (bx - ax) * t, ay + (by - ay) * t)) return false; }
    return true;
  }

  const ANG = Array.from({ length: 24 }, (_, k) => k * 2 * Math.PI / 24), REACH = [0.75, 1.5, 2.25];

  // The building: several floors, robots move between floors by lift.
  // On each floor MAPPO drives, the route guide gives waypoints, students walk around.
  class Building {
    constructor(Ms, data, rng) {
      this.M = Ms; this.data = data; this.rng = rng;   // Ms[f] = map of floor f, data.floors[f] = rooms, lifts, ...
      this.floors = Object.keys(data.floors).map(Number);
      this.roomFloor = {};
      for (const f of this.floors) for (const n of Object.keys(data.floors[f].rooms).concat(Object.keys(data.floors[f].places))) this.roomFloor[n] = f;
      this.homeFloor = +Object.keys(data.floors).find(f => data.floors[f].home); const h = data.floors[this.homeFloor].home, P1 = Ms[this.homeFloor].PX;
      this.robots = h.map((p, i) => ({ id: i, floor: this.homeFloor, x: p[0] * P1, y: p[1] * P1, lm: [0, 0], goal: null, gname: 'home', done: true, hist: [], rescue: 0, path: [], legs: [], ride: 0 }));
      this.students = []; this.sid = 0; this.t = 0; this.touchF = {}; this.coll = { robot: 0, student: 0, wall: 0 }; this.rescues = 0; this.hits = [];
    }
    pt(f, name) {   // a named point on floor f, in metres
      const d = this.data.floors[f], P = this.M[f].PX;
      const p = d.rooms[name] || d.places[name] || (name.startsWith('lift') ? d.lifts[name.slice(4)] : null) || (name.startsWith('home') ? d.home[+name.slice(4)] : null);
      return p ? [p[0] * P, p[1] * P] : null;
    }
    point(name) { const f = name === 'home' ? this.homeFloor : this.roomFloor[name]; return f ? this.pt(f, name) : null; }
    F(f, name) { const p = this.pt(f, name); return field(this.M[f], name, p[0], p[1]); }
    dist(f, x, y, name) { return fval(this.M[f], this.F(f, name), x, y); }

    // plan the trip: drive, maybe ride one or more lifts, drive to the room (shortest total way)
    send(i, name) {
      const r = this.robots[i], tf = name === 'home' ? this.homeFloor : this.roomFloor[name]; if (!tf) return false;
      const target = name === 'home' ? 'home' + i : name, RIDE = 8, PER_FLOOR = 3;
      const nodes = [], key = (f, L) => f + ':' + L;
      for (const f of this.floors) for (const L of Object.keys(this.data.floors[f].lifts)) nodes.push([f, L]);
      const dist = new Map(), prev = new Map(), done = new Set();
      const goalCost = (f, L) => f === tf ? this.distFrom(f, 'lift' + L, target) : Infinity;
      for (const [f, L] of nodes) if (f === r.floor) { const d = this.dist(f, r.x, r.y, 'lift' + L); if (isFinite(d)) { dist.set(key(f, L), d); prev.set(key(f, L), null); } }
      let best = r.floor === tf ? this.dist(tf, r.x, r.y, target) : Infinity, bestEnd = null;
      for (;;) {
        let u = null, du = Infinity;
        for (const [k, d] of dist) if (!done.has(k) && d < du) { du = d; u = k; }
        if (!u || du >= best) break;
        done.add(u); const [fs, L] = u.split(':'), f = +fs;
        const g = goalCost(f, L); if (du + g < best) { best = du + g; bestEnd = u; }
        for (const [f2, L2] of nodes) {
          const k2 = key(f2, L2); if (done.has(k2)) continue;
          let c = Infinity;
          if (L2 === L && f2 !== f) c = RIDE + PER_FLOOR * Math.abs(f2 - f);              // ride this lift
          else if (f2 === f && L2 !== L) c = this.distFrom(f, 'lift' + L, 'lift' + L2);     // walk to another lift
          if (isFinite(c) && du + c < (dist.get(k2) ?? Infinity)) { dist.set(k2, du + c); prev.set(k2, u); }
        }
      }
      if (!isFinite(best)) return false;
      const legs = [];
      if (bestEnd) {
        const stops = []; for (let k = bestEnd; k; k = prev.get(k)) stops.unshift(k.split(':'));
        for (let j = 0; j < stops.length; j++) {
          const [fs, L] = stops[j], f = +fs;
          if (j === 0 || +stops[j - 1][0] === f) legs.push({ floor: f, name: 'lift' + L });
          else legs.push({ lift: L, from: +stops[j - 1][0], to: f });
        }
      }
      legs.push({ floor: tf, name: target });
      r.legs = legs; r.gname = name; r.stopped = false; r.ride = 0; this.nextLeg(r); return true;
    }
    distFrom(f, a, b) { const p = this.pt(f, a); return fval(this.M[f], this.F(f, b), p[0], p[1]); }
    nextLeg(r) {
      const leg = r.legs.shift();
      if (!leg) { r.done = true; r.goal = null; return; }
      if (leg.lift) { r.ride = 25 + 8 * Math.abs(leg.to - leg.from); r.rideTo = leg.to; r.rideLift = leg.lift; r.done = false; r.goal = null; r.path = []; return; }
      r.goal = this.pt(leg.floor, leg.name); r.goalName = leg.name; r.Fg = this.F(leg.floor, leg.name);
      if (!leg.name.startsWith('lift')) r.goal = this.freeSpot(r, leg.floor, r.goal, r.Fg);
      r.done = false; r.hist = []; r.rescue = 0;
    }
    // several robots going to the same place: each one gets its own spot close to it
    freeSpot(r, f, g, F) {
      const others = this.robots.filter(o => o !== r && o.floor === f && o.goal && !o.stopped).map(o => o.goal)
        .concat(this.robots.filter(o => o !== r && o.floor === f && o.done && o.ride === 0 && !o.pending).map(o => [o.x, o.y]));
      const freeOf = p => others.every(q => Math.hypot(p[0] - q[0], p[1] - q[1]) > 0.8);
      if (freeOf(g)) return g;
      const M = this.M[f], g0 = fval(M, F, g[0], g[1]);
      let best = g, bd = Infinity;
      for (let rad = 0.6; rad <= 3; rad += 0.3) for (let k = 0; k < 16; k++) {
        const a = k * Math.PI / 8, p = [g[0] + Math.cos(a) * rad, g[1] + Math.sin(a) * rad];
        if (!isSafe(M, p[0], p[1]) || !freeOf(p)) continue;
        const v = fval(M, F, p[0], p[1]); if (!isFinite(v) || v > g0 + rad + 1) continue;   // must be close by walking too
        if (rad + v * 0.01 < bd) { bd = rad + v * 0.01; best = p; }
      }
      return best;
    }
    stop(i) { const r = this.robots[i]; if (r.ride > 0) return; r.legs = []; r.done = true; r.stopped = true; r.goal = null; }

    addStudents(f, n) {
      const M = this.M[f], names = this.names(f);
      for (let k = 0; k < n; k++) for (let tries = 0; tries < 200; tries++) {
        const c = M.cells[Math.floor(this.rng() * M.cells.length)], x = (c % M.W) * M.PX, y = Math.floor(c / M.W) * M.PX;
        if (this.on(f).some(a => Math.hypot(a.x - x, a.y - y) < 1.2)) continue;
        const s = { student: true, sid: this.sid++, floor: f, x, y, lm: [0, 0], done: false, wait: 0 };
        if (!this.newTarget(s)) continue;
        this.students.push(s); break;
      }
    }
    setStudents(perFloor) {
      for (const f of this.floors) {
        const mine = this.students.filter(s => s.floor === f), want = perFloor;
        if (mine.length > want) { const drop = new Set(mine.slice(want)); this.students = this.students.filter(s => !drop.has(s)); }
        else this.addStudents(f, want - mine.length);
      }
    }
    names(f) {   // students walk between a few busy places of each floor (lifts and some rooms)
      if (!this.hot) this.hot = {};
      if (!this.hot[f]) {
        const d = this.data.floors[f], rooms = Object.keys(d.rooms), step = Math.max(1, Math.floor(rooms.length / 8));
        this.hot[f] = Object.keys(d.lifts).map(k => 'lift' + k).concat(rooms.filter((_, i) => i % step === 0)).concat(Object.keys(d.places));
      }
      return this.hot[f];
    }
    newTarget(s) {   // pick a busy place this student can walk to (same part of the floor)
      const names = this.names(s.floor);
      for (let t = 0; t < 12; t++) {
        const nm = names[Math.floor(this.rng() * names.length)], F = this.F(s.floor, nm);
        if (!isFinite(fval(this.M[s.floor], F, s.x, s.y))) continue;
        const p = this.pt(s.floor, nm); s.tx = p[0]; s.ty = p[1]; s.F = F; return true;
      }
      return false;
    }
    on(f) { return this.robots.filter(r => r.floor === f && r.ride === 0).concat(this.students.filter(s => s.floor === f)); }

    waypoint(r, M) {
      const [gx, gy] = r.goal;
      if (Math.hypot(gx - r.x, gy - r.y) < SENSE && clearLine(M, r.x, r.y, gx, gy)) return [gx, gy];
      let best = [gx, gy], bd = Infinity;
      for (const d of REACH) for (const a of ANG) {
        const qx = r.x + Math.cos(a) * d, qy = r.y + Math.sin(a) * d, v = fval(M, r.Fg, qx, qy);
        if (v < bd && clearLine(M, r.x, r.y, qx, qy)) { bd = v; best = [qx, qy]; }
      }
      return best;
    }
    rays(M, a, all) {
      const out = new Array(NR);
      for (let k = 0; k < NR; k++) {
        const [ux, uy] = RAYS[k]; let t = SENSE + 1;
        for (let s = 0.5 * M.PX; s <= SENSE; s += 0.5 * M.PX) if (!isSafe(M, a.x + ux * s, a.y + uy * s)) { t = s; break; }
        for (const b of all) {
          if (b === a) continue;
          const rx = b.x - a.x, ry = b.y - a.y, tc = rx * ux + ry * uy, d2 = rx * rx + ry * ry - tc * tc, Rad = 2 * R;
          if (d2 <= Rad * Rad && tc > 0) t = Math.min(t, Math.max(tc - Math.sqrt(Math.max(Rad * Rad - d2, 0)), 0));
        }
        out[k] = t;
      }
      return out;
    }
    observe(M, r, wp, all) {
      const f = new Float32Array(41), gx = wp[0] - r.x, gy = wp[1] - r.y;
      f[0] = gx / L; f[1] = gy / L; f[2] = Math.hypot(gx, gy) / L; f[3] = 0.5; f[4] = 0.5;
      const nb = all.filter(b => b !== r).map(b => [Math.hypot(b.x - r.x, b.y - r.y), b]).sort((p, q) => p[0] - q[0]);
      for (let k = 0; k < Math.min(KN, nb.length); k++) {
        const [d, b] = nb[k], o = 5 + 6 * k;
        if (d < SENSE) { f[o] = (b.x - r.x) / SENSE; f[o + 1] = (b.y - r.y) / SENSE; f[o + 2] = (b.lm[0] - r.lm[0]) / SPEED; f[o + 3] = (b.lm[1] - r.lm[1]) / SPEED; f[o + 4] = b.done ? 1 : 0; f[o + 5] = 1; }
      }
      const rd = this.rays(M, r, all);
      for (let k = 0; k < NR; k++) f[23 + k] = 1 - Math.min(Math.max(rd[k], 0), SENSE) / SENSE;
      f[39] = r.lm[0] / SPEED; f[40] = r.lm[1] / SPEED;
      return f;
    }

    // one step of the whole building; returns ids of robots that finished their trip
    step(policy) {
      const finished = [];
      // robots inside a lift
      for (const r of this.robots) if (r.ride > 0) {
        r.ride--;
        if (r.ride === 0) {
          const p = this.pt(r.rideTo, 'lift' + r.rideLift);
          if (this.on(r.rideTo).some(a => Math.hypot(a.x - p[0], a.y - p[1]) < 2 * R + 0.05)) { r.ride = 1; continue; }   // wait until the door is free
          r.floor = r.rideTo; r.x = p[0]; r.y = p[1]; r.lm = [0, 0]; this.nextLeg(r);
        }
      }
      this.hits = this.robots.map(() => false);
      for (const f of this.floors) this.stepFloor(f, policy, finished);
      this.t++; return finished;
    }
    stepFloor(f, policy, finished) {
      const M = this.M[f], all = this.on(f); if (!all.length) return;
      const robots = all.filter(a => !a.student), nR = robots.length, acts = new Array(all.length).fill(0);
      robots.forEach((r, i) => {
        r.wp = null; if (r.done || !r.goal) return;
        const wp = this.waypoint(r, M); r.wp = wp;
        let a = policy(this.observe(M, r, wp, all));
        const g = fval(M, r.Fg, r.x, r.y); r.hist.push(g);
        if (r.hist.length > 20 && r.rescue === 0) {
          const nb = all.find(b => b !== r && Math.hypot(b.x - r.x, b.y - r.y) < 1.0);
          if (r.hist[r.hist.length - 21] - g < 0.3 && !nb) { r.rescue = 6; this.rescues++; r.hist = []; }
          // two robots blocking each other in a door for a long time: the one with the bigger number steps back
          else if (nb && r.hist.length > 45 && r.hist[r.hist.length - 46] - g < 0.3 && !nb.student && nb.id < r.id) { r.yieldTo = nb; r.rescue = 10; this.rescues++; r.hist = []; }
        }
        if (r.rescue > 0 && r.yieldTo) {
          const o = r.yieldTo; let bs = -1; a = 0;
          for (let k = 1; k < 9; k++) {
            const qx = r.x + DIRS[k][0] * SPEED, qy = r.y + DIRS[k][1] * SPEED;
            if (!canMove(M, qx, qy) || all.some(b => b !== r && Math.hypot(b.x - qx, b.y - qy) < 2 * R + 0.05)) continue;
            const dd = Math.hypot(o.x - qx, o.y - qy); if (dd > bs) { bs = dd; a = k; }
          }
          if (--r.rescue === 0) r.yieldTo = null;
        } else if (r.rescue > 0) {
          const vx = wp[0] - r.x, vy = wp[1] - r.y, vn = Math.hypot(vx, vy) || 1; let bs = -9; a = 0;
          for (let k = 1; k < 9; k++) {
            const qx = r.x + DIRS[k][0] * SPEED, qy = r.y + DIRS[k][1] * SPEED;
            if (!canMove(M, qx, qy) || all.some(b => b !== r && Math.hypot(b.x - qx, b.y - qy) < 2 * R + 0.3)) continue;
            const sc = (DIRS[k][0] * vx + DIRS[k][1] * vy) / vn; if (sc > bs) { bs = sc; a = k; }
          }
          r.rescue--;
        }
        acts[i] = a;
      });
      all.forEach((s, j) => {
        if (!s.student) return;
        if (s.wait > 0) { s.wait--; return; }
        if (Math.hypot(s.tx - s.x, s.ty - s.y) < 0.6) { s.wait = 10 + Math.floor(this.rng() * 30); this.newTarget(s); return; }
        let best = 0, bv = fval(M, s.F, s.x, s.y);
        const rb = robots.find(r => !r.done && Math.hypot(r.x - s.x, r.y - s.y) < 2 * R + 0.25);
        if (rb) {
          let far = Math.hypot(rb.x - s.x, rb.y - s.y);
          for (let k = 1; k < 9; k++) {
            const qx = s.x + DIRS[k][0] * 0.16, qy = s.y + DIRS[k][1] * 0.16;
            if (!isSafe(M, qx, qy) || robots.some(b => Math.hypot(b.x - qx, b.y - qy) < 2 * R + 0.02)) continue;
            const dd = Math.hypot(rb.x - qx, rb.y - qy); if (dd > far) { far = dd; best = k; }
          }
          acts[j] = best; return;
        }
        for (let k = 1; k < 9; k++) {
          const qx = s.x + DIRS[k][0] * 0.16, qy = s.y + DIRS[k][1] * 0.16;
          if (!isSafe(M, qx, qy) || robots.some(b => Math.hypot(b.x - qx, b.y - qy) < 2 * R + 0.1)) continue;
          const v = fval(M, s.F, qx, qy) + this.rng() * 0.05; if (v < bv) { bv = v; best = k; }
        }
        acts[j] = best;
      });
      const old = all.map(a => [a.x, a.y]);
      let nw = all.map((a, i) => { const sp = a.student ? 0.16 : (a.done ? 0 : SPEED), d = DIRS[acts[i]]; return [a.x + d[0] * sp, a.y + d[1] * sp]; });
      nw = nw.map((p, i) => { if (canMove(M, p[0], p[1])) return p; if (!all[i].student) this.coll.wall++; return old[i]; });
      const prevT = this.touchF[f] || new Set(); const touching = new Set(), key = a => a.student ? 's' + a.sid : 'r' + a.id;
      for (let pass = 0; pass < 2; pass++) {
        const h = new Array(all.length).fill(false); let any = false;
        for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) {
          if (all[i].student && all[j].student) continue;   // two students can pass each other
          if (Math.hypot(nw[i][0] - nw[j][0], nw[i][1] - nw[j][1]) < 2 * R) {
            h[i] = h[j] = true; any = true;
            if (pass === 0) {
              const k = key(all[i]) + '-' + key(all[j]); touching.add(k);
              if (!prevT.has(k)) { if (!all[i].student && !all[j].student) this.coll.robot++; else this.coll.student++; }
              for (const a of [all[i], all[j]]) if (!a.student) this.hits[a.id] = true;
            }
          }
        }
        if (!any) break;
        nw = nw.map((p, i) => h[i] ? old[i] : p);
      }
      this.touchF[f] = touching;
      all.forEach((a, i) => { a.lm = [nw[i][0] - a.x, nw[i][1] - a.y]; a.x = nw[i][0]; a.y = nw[i][1]; });
      robots.forEach(r => {
        if (!r.done && r.goal && Math.hypot(r.x - r.goal[0], r.y - r.goal[1]) < GR) {
          this.nextLeg(r); if (r.done) finished.push(r.id);
        }
        if (!r.done) { r.path.push([r.x, r.y]); if (r.path.length > 400) r.path.shift(); }
      });
    }
  }
  return { buildMap, field, Building, R, GR, SPEED, DIRS };
})();
if (typeof module !== 'undefined') module.exports = KBTU;
