# data for the one-floor demo (3rd floor): robots drive INTO the rooms through their doors
import numpy as np, cv2, json
from extract2 import build
from collections import deque
F = 3; CROP = (210, 150, 1320, 1300)
_, _, free = build(F)
lab = np.load('lab3.npy'); P = json.load(open('parts3.json'))
safe = cv2.erode(free, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
plan = cv2.erode(safe, np.array([[0,1,0],[1,1,1],[0,1,0]], np.uint8))
def snap(x, y, m, r=40):
    ys, xs = np.nonzero(m[y-r:y+r, x-r:x+r]); 
    if not len(xs): return None
    k = np.argmin((xs - r) ** 2 + (ys - r) ** 2); return (int(xs[k] + x - r), int(ys[k] + y - r))
home = [snap(x, y, plan) for x, y in [(735, 1205), (795, 1205), (735, 1180), (795, 1180)]]
# what can be reached from the lobby
seen = np.zeros(plan.shape, bool); q = deque([home[0][::-1]]); seen[home[0][1], home[0][0]] = True
while q:
    y, x = q.popleft()
    for dy, dx in ((1,0),(-1,0),(0,1),(0,-1),(1,1),(1,-1),(-1,1),(-1,-1)):
        a, b = y + dy, x + dx
        if plan[a, b] and not seen[a, b]: seen[a, b] = True; q.append((a, b))
rooms, inside, outside_ = {}, [], []
from floors import ROOMS
for nm, k in P['room_of'].items():
    m = (lab == int(k)) & seen
    if m.sum() > 30:     # the robot can get inside: aim at the middle of the reachable part of the room
        ys, xs = np.nonzero(m); cx, cy = xs.mean(), ys.mean(); j = np.argmin((xs - cx) ** 2 + (ys - cy) ** 2)
        rooms[nm] = (int(xs[j]), int(ys[j])); inside.append(nm)
    else:
        rooms[nm] = snap(*ROOMS[F][nm], plan); outside_.append(nm)
TOILETS = {'toilet_w': [(345, 708), (345, 752)], 'toilet_e': [(1178, 700), (1178, 732)]}   # rooms with toilet stalls on the plan
places = {"lobby": home[0]}
for nm, pts in TOILETS.items():
    best = None
    for (x, y) in pts:
        k = lab[y, x]; m = (lab == k) & seen if k else None
        if m is not None and m.sum() > 20:
            ys, xs = np.nonzero(m); j = np.argmin((xs - xs.mean()) ** 2 + (ys - ys.mean()) ** 2); best = (int(xs[j]), int(ys[j])); break
    if best is None:
        q = snap(*pts[0], plan * seen.astype(np.uint8), 40); best = q
    places[nm] = best
print('toilets:', places)
print('robot goes inside:', len(inside), ' stops at the door:', outside_)
flat = free.reshape(-1).astype(np.int8); ch = np.flatnonzero(np.diff(flat)) + 1
runs = np.diff(np.concatenate([[0], ch, [flat.size]]))
if flat[0] == 1: runs = np.concatenate([[0], runs])
import base64
LIFTS = {'WT': (335, 398), 'WM': (333, 822), 'ET': (1190, 335), 'EM': (1191, 814), 'FW': (447, 1180), 'FE': (1075, 1180), 'C': (685, 1148)}
data = {"floors": {"3": {"size": 1500, "px": 0.12, "rooms": rooms, "places": places, "lifts": LIFTS, "home": home, "crop": CROP,
        "rle": base64.b64encode(runs.astype('<u4').tobytes()).decode()}}}
json.dump(data, open('floor3.json', 'w')); print('home', home)
