# Draw a clean, simple map of the 3rd floor from what we read on the plan
import numpy as np, cv2, json
from PIL import Image, ImageDraw, ImageFont
from extract2 import load, masks, build
F = 3; CROP = (210, 150, 1320, 1300)
im = load(F); fine, sealed = masks(im); _, _, free = build(F)
lab = np.load('lab3.npy'); P = json.load(open('parts3.json'))
corr = set(P['corr']); room_of = P['room_of']; rooms = set(room_of.values())
closed = lab > 0
# inside of the building: any free or closed space, plus the walls between them
inside = cv2.morphologyEx(((free > 0) | closed).astype(np.uint8), cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8)) > 0
# doors: small openings that join two different spaces (room and corridor)
from scipy import ndimage
gap = ((free > 0) & ~closed).astype(np.uint8)
door = np.zeros_like(closed)
lab2 = lab.copy()
_, (iy, ix) = ndimage.distance_transform_edt(lab == 0, return_indices=True)
near = lab[iy, ix]                                   # nearest room or corridor for every pixel
cmask = np.isin(lab, list(corr)).astype(np.uint8)
cd = cv2.dilate(cmask, np.ones((9, 9), np.uint8)) > 0
for nm, k in room_of.items():                        # a door = open pixels touching both this room and a corridor
    rd = cv2.dilate((lab == k).astype(np.uint8), np.ones((9, 9), np.uint8)) > 0
    door |= (gap > 0) & rd & cd
door = cv2.morphologyEx(door.astype(np.uint8), cv2.MORPH_OPEN, np.ones((2, 2), np.uint8)) > 0
fill = (gap > 0) & ~door
lab2[fill] = near[fill]                              # text, thin lines etc. take the colour of their room
lab = lab2
H, W = lab.shape
img = np.zeros((H, W, 3), np.uint8); img[:] = (246, 246, 250)            # outside / yards
img[inside] = (58, 63, 85)                                               # walls
other = (lab > 0) & ~np.isin(lab, list(corr | rooms))
img[other] = (214, 216, 226)                                             # stairs, toilets, small rooms
img[np.isin(lab, list(rooms))] = (255, 255, 255)                         # rooms
img[np.isin(lab, list(corr))] = (198, 222, 255)                          # corridors
img[door] = (255, 170, 40)                                               # doors
x0, y0, x1, y1 = CROP
pil = Image.fromarray(img[y0:y1, x0:x1])
d = ImageDraw.Draw(pil)
fb = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf', 15)
fs = ImageFont.truetype('/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf', 13)
for nm, k in room_of.items():
    ys, xs = np.nonzero(lab == k); cx, cy = xs.mean() - x0, ys.mean() - y0
    w = d.textlength(nm, font=fb); d.text((cx - w / 2, cy - 9), nm, fill=(40, 44, 70), font=fb)
for (x, y) in [(345, 708), (345, 752), (1178, 703), (1178, 733)]:
    w = d.textlength('WC', font=fb); d.text((x - x0 - w / 2, y - y0 - 9), 'WC', fill=(0, 120, 170), font=fb)
for (x, y, t) in [(765, 1255, 'main lobby'), (765, 905, 'Independence Hall (below)')]:
    w = d.textlength(t, font=fs); d.text((x - x0 - w / 2, y - y0 - 7), t, fill=(90, 96, 130), font=fs)
pil.save('clean3.png'); print(pil.size)
