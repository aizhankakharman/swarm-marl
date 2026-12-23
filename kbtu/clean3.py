# Clean map of the 3rd floor: rooms, corridors, doors, walls read from the plan
import numpy as np, cv2, json
from extract2 import load, masks, build, OUTSIDE
from floors import ROOMS
F = 3
im = load(F); fine, sealed = masks(im)
_, _, free = build(F)                                  # passable space (doors open)
# rooms and corridors = spaces with every door closed
closed = ((~sealed) & (free > 0)).astype(np.uint8)
n, lab, st, cen = cv2.connectedComponentsWithStats(closed, connectivity=4)
# the corridor parts are the ones under the door points
L3, R3, L3r, R3r = 298, 315, 1208, 1229
side = {}
for nm, (x, y) in ROOMS[F].items():
    if x == L3 or x == L3r: side[nm] = (-1, 0)
    elif x == R3 or x == R3r: side[nm] = (1, 0)
    elif y in (646,): side[nm] = (0, -1)
    elif y in (1198,): side[nm] = (0, -1)
    elif y in (1217, 1165): side[nm] = (0, 1)
    else: side[nm] = (0, 0)
corr = set()
for nm, (x, y) in ROOMS[F].items():
    k = lab[y, x]
    if k: corr.add(k)
print('corridor parts:', len(corr), [int(st[k, cv2.CC_STAT_AREA]) for k in corr])
room_of = {}
for nm, (x, y) in ROOMS[F].items():
    dx, dy = side[nm]
    for d in range(8, 60, 2):
        k = lab[y + dy * d, x + dx * d]
        if k and k not in corr and st[k, cv2.CC_STAT_AREA] > 150: room_of[nm] = int(k); break
print('rooms found:', len(room_of), 'of', len(ROOMS[F]), 'missing:', [n_ for n_ in ROOMS[F] if n_ not in room_of])
np.save('lab3.npy', lab); json.dump({'corr': [int(k) for k in corr], 'room_of': room_of}, open('parts3.json', 'w'))
v = im.copy()
for k in corr: v[lab == k] = (230, 200, 150)
for nm, k in room_of.items():
    v[lab == k] = (200, 240, 200); c = cen[k]; cv2.putText(v, nm, (int(c[0]) - 12, int(c[1]) + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite('clean3_check.png', cv2.resize(v[150:1300, 210:1320], None, fx=0.7, fy=0.7))
