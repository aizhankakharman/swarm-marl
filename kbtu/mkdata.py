# Build the map data for the website from the plans (walls, doors) + room and lift points
import numpy as np, cv2, json, base64
from extract2 import build
from floors import ROOMS, PLACES
from floor1 import HOME
LIFTS = {   # lift boxes (square with an X), 1500 px coordinates, checked one by one on the plans
 'WT': {1:(360,402),2:(351,409),3:(335,398),4:(348,410)},
 'WM': {1:(358,781),2:(350,808),3:(333,822),4:(348,825)},
 'ET': {1:(1140,340),2:(1147,350),3:(1190,335),4:(1150,355)},
 'EM': {1:(1143,780),2:(1150,815),3:(1191,814),4:(1150,825)},
 'FW': {1:(462,1116),2:(458,1138),3:(447,1180),4:(457,1143),5:(459,1135)},
 'FE': {1:(1034,1117),2:(1043,1137),3:(1075,1180),4:(1040,1148),5:(1040,1135)},
 'C':  {1:(685,1088),2:(680,1107),3:(685,1148),4:(683,1115),5:(681,1107)},
}
ROI = {5: (415, 1095, 1085, 1235)}
PX = 0.12; RP = 2
out = {"floors": {}}
report = []
for f in range(1, 6):
    im, fine, free = build(f)
    if f in ROI:
        x0, y0, x1, y1 = ROI[f]; m = np.zeros_like(free); m[y0:y1, x0:x1] = 1; free = free * m
    safe = cv2.erode(free, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * RP + 1, 2 * RP + 1)))
    n, lab, st, _ = cv2.connectedComponentsWithStats(safe, connectivity=8)
    ys, xs = np.nonzero(safe)
    def snap(p, maxd=40, big=True):
        x, y = p; d = (xs - x) ** 2 + (ys - y) ** 2
        order = np.argsort(d)[:4000]
        for k in order:
            if d[k] > maxd * maxd: break
            if not big or st[lab[ys[k], xs[k]], cv2.CC_STAT_AREA] > 1500: return (int(xs[k]), int(ys[k])), int(lab[ys[k], xs[k]])
        return None, None
    sc = 1.25 if f == 1 else 1.0
    lifts, rooms, places = {}, {}, {}
    for k, d in LIFTS.items():
        if f in d:
            p, c = snap(d[f], 45)
            if p: lifts[k] = (p, c)
            else: report.append(f'floor {f}: lift {k} has no corridor next to it')
    liftparts = {c for (_, c) in lifts.values()}
    def add(dst, name, p):
        q, c = snap((round(p[0] * sc), round(p[1] * sc)), 30)
        if not q: report.append(f'floor {f}: {name} not near a corridor'); return
        if c not in liftparts: report.append(f'floor {f}: {name} is in a part with no lift'); 
        dst[name] = q
    for nm, p in ROOMS[f].items(): add(rooms, nm, p)
    for nm, p in PLACES[f].items(): add(places, nm, p)
    # which parts of this floor are joined by doors
    parts = {}
    for k, (p, c) in lifts.items(): parts.setdefault(c, []).append(k)
    report.append(f'floor {f}: {len(rooms)} rooms, lifts by part: {list(parts.values())}')
    # free space as run lengths (0-run, 1-run, 0-run, ...) so the browser can read it without a PNG decoder
    flat = free.reshape(-1).astype(np.int8); ch = np.flatnonzero(np.diff(flat)) + 1
    bounds = np.concatenate([[0], ch, [flat.size]]); runs = np.diff(bounds)
    if flat[0] == 1: runs = np.concatenate([[0], runs])
    data = {"size": 1500, "px": PX, "rooms": rooms, "places": places, "lifts": {k: p for k, (p, c) in lifts.items()},
            "rle": base64.b64encode(runs.astype('<u4').tobytes()).decode()}
    if f == 1:
        data["home"] = [snap((round(x * 1.25), round(y * 1.25)), 30)[0] for x, y in HOME]
    out["floors"][f] = data
    cv2.imwrite(f'safe3_f{f}.png', safe * 255)
json.dump(out, open('floors2.json', 'w'))
print('\n'.join(report))
