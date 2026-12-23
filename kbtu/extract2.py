# Read walls and doors from the official plan, using the legend of the drawing:
#   red fill               = wall
#   dark thin line         = wall or glass partition (no way through)
#   light gray outline     = an opening: a DOOR in an inside wall (a window in an outside wall)
#   square with an X       = lift,  small gray square = column
import numpy as np, cv2, sys, json
IMG = {1: '81c53ff6-image.jpg', 2: 'a9d7f2c1-image.jpg', 3: '0273f3b1-image.jpg', 4: 'af22bc8c-image.jpg', 5: 'cde79059-image.jpg'}
# points in the open yards (not inside the building), 1500 px coordinates
YARDS = {1: [(500, 750), (1000, 750), (530, 400), (970, 400), (600, 1285), (750, 1285), (900, 1285), (520, 1180), (980, 1180),
            (450, 1245), (1050, 1245), (750, 1250), (540, 1110), (960, 1110), (540, 1150), (960, 1150), (200, 800), (1300, 800), (150, 760), (1350, 760)], 2: [(530, 850), (970, 850)], 3: [(510, 850), (990, 850)], 4: [(500, 850), (1000, 850)], 5: [(520, 850), (980, 850), (520, 400)]}

def load(f):
    im = cv2.imread('/mnt/user-data/uploads/' + IMG[f])
    if f == 1: im = cv2.resize(im, (1500, 1500), interpolation=cv2.INTER_CUBIC)
    return im

def masks(im):
    b, g, r = [im[..., k].astype(int) for k in range(3)]
    mx, mn = im.max(2).astype(int), im.min(2).astype(int)
    red = (r > 140) & (g < 130) & (b < 130)
    dark = (mx < 150) & (mx - mn < 45)
    light = (mx < 225) & (mx - mn < 45)
    def long(m, run):
        m8 = m.astype(np.uint8)
        h = cv2.morphologyEx(m8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (run, 1)))
        v = cv2.morphologyEx(m8, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (1, run)))
        return (h | v) > 0
    col = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))) > 0
    # a THIN dark line across a gap is a double door (two leaves and a tick in the middle), so only THICK dark lines are walls
    thick = cv2.morphologyEx(dark.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3), np.uint8)) > 0
    # wall joints: small SOLID gray squares inside the wall line (door marks are only thin lines, they stay open)
    mid = ((mx < 215) & (mx - mn < 60)).astype(np.uint8)
    joint = cv2.morphologyEx(mid, cv2.MORPH_OPEN, np.ones((4, 4), np.uint8)) > 0
    fine = red | long(thick, 9) | col | joint                # what a robot cannot pass
    sealed = red | long(light, 7) | long(dark, 7)            # every line, doors closed too
    sealed = cv2.morphologyEx(sealed.astype(np.uint8), cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT, (5, 5))) > 0
    return fine, sealed

# places where the plan shows a door but in the real building there is no way through (from people who know KBTU)
NO_DOOR = {1: [(320, 1072, 350, 1090)]}
OUTSIDE = {1: [(0, 1212, 1500, 1500), (0, 0, 258, 1500), (1242, 0, 1500, 1500), (505, 1040, 568, 1212), (932, 1040, 996, 1212)],
           2: [(0, 1238, 1500, 1500)], 3: [(0, 1290, 1500, 1500)], 4: [(0, 1240, 1500, 1500)], 5: [(0, 1235, 1500, 1500)]}
NO_GO = {4: [(750, 940, 112)]}   # circles (x, y, r) with no floor: the dome over Independence Hall   # hall 158 / 159 -> hall 157

def build(f):
    im = load(f); fine, sealed = masks(im)
    for x0, y0, x1, y1 in NO_DOOR.get(f, []): fine[y0:y1, x0:x1] = True
    for cx, cy, r in NO_GO.get(f, []):
        yy, xx = np.ogrid[:fine.shape[0], :fine.shape[1]]; fine |= (xx - cx) ** 2 + (yy - cy) ** 2 < r * r
    # outside of the building and the open yards, found with all openings closed
    open_ = (~sealed).astype(np.uint8); n, lab = cv2.connectedComponents(open_, connectivity=4)
    out = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])))
    for (x, y) in YARDS[f]:
        if open_[y, x]: out.add(lab[y, x])
    outside = np.isin(lab, list(out))
    outside = cv2.dilate(outside.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0   # stay off the window lines
    # outside parts drawn next to the building: front terrace, entrance porches and side stairs
    ex = np.zeros(fine.shape, bool)
    for x0, y0, x1, y1 in OUTSIDE.get(f, []): ex[y0:y1, x0:x1] = True
    free = (~fine) & (~outside) & (~ex)
    return im, fine, free.astype(np.uint8)

if __name__ == '__main__':
    f = int(sys.argv[1]); im, fine, free = build(f)
    safe = cv2.erode(free, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))   # robot centre 1 px from walls for the plan check
    n, lab, st, _ = cv2.connectedComponentsWithStats(safe, connectivity=8)
    big = [i for i in range(1, n) if st[i, cv2.CC_STAT_AREA] > 300]
    print('parts bigger than 300 px:', len(big))
    rng = np.random.default_rng(3); pal = rng.integers(60, 235, (n, 3)).astype(np.uint8)
    v = im.copy(); m = safe > 0; v[m] = (0.3 * v[m] + 0.7 * pal[lab[m]]).astype(np.uint8)
    cv2.imwrite(f'ex2_f{f}.png', v); np.save(f'free_f{f}.npy', free)
