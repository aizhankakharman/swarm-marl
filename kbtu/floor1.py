# KBTU 1st floor: simple corridor map traced by hand from the official floor plan
# coordinates are pixels of the 1200x1200 plan image
import numpy as np, cv2, json, base64

PX = 0.15          # 1 pixel = 0.15 m, so a corridor of 16 px is about 2.4 m wide
R = 0.25           # robot radius in m

# free space (corridors and halls) as rectangles x0, y0, x1, y1
RECTS = [
    (259, 198, 275, 466),   # left wing corridor, top part
    (214, 465, 404, 521),   # hall 164
    (259, 518, 276, 655),   # left wing corridor, middle part
    (214, 652, 277, 744),   # west entrance hall
    (226, 742, 240, 752),   #   door: west hall -> hall 158 / 159
    (214, 750, 314, 856),   # hall 158 / 159
    (248, 854, 264, 863),   #   door: hall 158 / 159 -> hall 157
    (214, 861, 329, 924),   # hall 157
    (328, 906, 342, 918),   #   door: hall 157 -> corridor above 156
    (340, 906, 403, 918),   # corridor above 156 (under the stairs and lift)
    (402, 906, 412, 918),   #   door to the west porch
    (410, 900, 450, 922),   # west porch (entrance from the yard)
    (448, 905, 458, 917),   #   door: west porch -> front corridor
    (456, 902, 744, 920),   # front corridor (151 to 146)
    (537, 805, 660, 965),   # main lobby with 154 / 155
    (742, 905, 752, 917),   #   door: front corridor -> east porch
    (750, 900, 795, 922),   # east porch (entrance from the garden)
    (793, 905, 803, 917),   #   door: east porch -> block of 143
    (801, 903, 852, 920),   # block of 143, under the stairs and lift
    (850, 905, 860, 917),   #   door to the small passage
    (857, 864, 868, 917),   # small passage up to the corridor above 142
    (866, 864, 944, 880),   # corridor above 142 / 140
    (926, 195, 942, 882),   # right wing corridor
    (926, 652, 995, 745),   # east entrance hall
]

L, Rt = 263, 271      # door x in the left corridor (left side rooms, right side rooms)
NL, NR = 929, 939     # door x in the right corridor
ROOMS = {
    "183": (L, 203), "181": (L, 232), "179": (L, 280), "177": (L, 335), "175": (L, 357),
    "173": (L, 387), "171": (L, 417), "169": (L, 445),
    "182": (Rt, 203), "180": (Rt, 214), "172": (Rt, 335), "170": (Rt, 377), "168": (Rt, 417), "166": (Rt, 445),
    "164": (310, 492), "161": (L, 585), "160": (Rt, 600),
    "159": (240, 800), "158": (290, 800), "157": (270, 893), "156": (372, 912),
    "151": (475, 906), "149": (520, 906), "152": (478, 916), "153": (515, 916),
    "148": (690, 906), "147": (684, 916), "146": (725, 916),
    "154": (560, 830), "155": (636, 830),
    "143": (826, 912), "142": (885, 874), "140": (930, 874),
    "100": (NL, 215), "110": (NL, 377), "117": (NL, 440),
    "102": (NR, 200), "103": (NR, 222), "104": (NR, 242), "106": (NR, 300), "111": (NR, 355),
    "112": (NR, 388), "114": (NR, 420), "116": (NR, 447), "118": (NR, 477), "120": (NR, 510),
    "124": (NL, 470), "122": (NL, 505), "127": (NR, 560), "131": (NL, 610), "132": (NL, 632),
    "134": (NL, 760), "133": (NR, 760), "135": (NL, 782), "138": (NL, 820), "136": (NR, 820),
}
PLACES = {   # named places, words people may say
    "lobby": (598, 930), "west": (240, 700), "east": (962, 700),
}
HOME = [(585, 945), (611, 945), (585, 958), (611, 958)]   # robots wait in the main lobby

def build():
    free = np.zeros((1200, 1200), np.uint8)
    for x0, y0, x1, y1 in RECTS: free[y0:y1 + 1, x0:x1 + 1] = 1
    rpx = int(np.ceil(R / PX))           # keep the robot centre this far from walls
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rpx + 1, 2 * rpx + 1))
    safe = cv2.erode(free, k)
    return free, safe

if __name__ == "__main__":
    free, safe = build()
    pts = dict(ROOMS); pts.update(PLACES)
    for i, h in enumerate(HOME): pts[f"home{i}"] = h
    bad = [n for n, (x, y) in pts.items() if not safe[y, x]]
    print("points not in safe space:", bad)
    n, lab = cv2.connectedComponents(safe, connectivity=8)
    comp = {lab[y, x] for (x, y) in pts.values()}
    print("components:", n - 1, " components used by points:", comp)
    im = cv2.imread('/mnt/user-data/uploads/81c53ff6-image.jpg')
    v = im.copy(); v[free > 0] = (0.5 * v[free > 0] + (0, 110, 0)).astype(np.uint8); v[safe > 0] = (120, 230, 120)
    for name, (x, y) in pts.items():
        cv2.circle(v, (x, y), 3, (255, 0, 0), -1)
    cv2.imwrite('floor1_check.png', v[150:1000, 180:1020])
    print("free cells:", int(safe.sum()))
