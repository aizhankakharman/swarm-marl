# KBTU floors 1-5: corridors traced by hand from the official floor plans
# coordinates are pixels of each plan image (floor 1 is 1200 px, floors 2-5 are 1500 px)
import numpy as np, cv2, json
from floor1 import RECTS as R1, ROOMS as ROOMS1, PLACES as PL1, HOME, PX as PX1

IMG = {1: '81c53ff6-image.jpg', 2: 'a9d7f2c1-image.jpg', 3: '0273f3b1-image.jpg', 4: 'af22bc8c-image.jpg', 5: 'cde79059-image.jpg'}
CROP = {1: (180, 150, 1020, 1000), 2: (225, 170, 1275, 1250), 3: (210, 150, 1320, 1300), 4: (225, 170, 1275, 1250), 5: (225, 170, 1275, 1250)}
PX = {1: PX1, 2: 0.12, 3: 0.12, 4: 0.12, 5: 0.12}

RECTS = {1: R1}
ROOMS = {1: ROOMS1}
PLACES = {1: PL1}
# lifts: W and E in the side wings, FW and FE at the front, C in the centre (access point in front of the lift door)
LIFTS = {1: {"W": (272, 597), "E": (930, 600), "FW": (365, 912), "FE": (840, 912), "C": (552, 885)}}

# ---------- floor 2 (the front centre is a separate block on this floor)
RECTS[2] = [
    (316, 200, 333, 1124),    # left wing corridor
    (333, 600, 500, 650),     # hall in front of 268
    (316, 1102, 520, 1124),   # corridor above 254, to the west front lift
    (1152, 200, 1183, 1124),  # right wing corridor
    (1040, 1102, 1235, 1124), # corridor above 243 / 242 / 241, to the east front lift
    (665, 1100, 830, 1235),   # front lobby between 251 and 249
]
L2, R2 = 322, 327; L2r, R2r = 1157, 1178
ROOMS[2] = {
    "284": (L2, 250), "280": (L2, 320), "279": (L2, 380), "271": (L2, 540), "270": (L2, 630), "265": (L2, 700),
    "264": (L2, 735), "263": (L2, 770), "260": (L2, 805), "258": (L2, 990), "256": (L2, 1035), "255": (L2, 1075),
    "283": (R2, 250), "278": (R2, 440), "275": (R2, 470), "274": (R2, 505), "273": (R2, 540), "272": (R2, 570),
    "268": (420, 640), "262": (R2, 760), "259": (R2, 975), "257": (R2, 1050), "254": (370, 1121), "252": (490, 1121),
    "204": (L2r, 245), "211": (L2r, 450), "217": (L2r, 540), "222": (L2r, 630), "231": (L2r, 765), "230": (L2r, 800),
    "233": (L2r, 970), "235": (L2r, 1010), "237": (L2r, 1045), "238": (L2r, 1080),
    "202": (R2r, 240), "207": (R2r, 320), "208": (R2r, 380), "218": (R2r, 500), "220": (R2r, 640), "227": (R2r, 730), "232": (R2r, 795),
    "243": (1120, 1121), "242": (1180, 1121), "241": (1225, 1121),
    "251": (668, 1200), "249": (827, 1200), "248": (827, 1125),
}
PLACES[2] = {}
LIFTS[2] = {"W": (327, 815), "E": (1157, 815), "FW": (433, 1121), "FE": (1045, 1118), "C": (690, 1118)}

# ---------- floor 3 (full ring of corridors)
RECTS[3] = [
    (295, 175, 318, 1168),    # left wing corridor
    (316, 643, 672, 665),     # top corridor, left half
    (670, 643, 722, 745),     # around the big staircase
    (670, 700, 852, 745),
    (805, 643, 852, 745),
    (850, 643, 1206, 665),    # top corridor, right half
    (1205, 175, 1232, 1168),  # right wing corridor
    (295, 1145, 430, 1168),   # bottom left corner
    (410, 1145, 430, 1220),
    (405, 1195, 1105, 1220),  # front corridor
    (655, 1140, 850, 1220),   # front lobby with the centre lifts
    (1080, 1145, 1100, 1220),
    (1080, 1145, 1232, 1168), # bottom right corner
]
L3, R3, L3r, R3r = 298, 315, 1208, 1229
ROOMS[3] = {
    "388": (L3, 270), "385": (L3, 365), "382": (L3, 490), "379": (L3, 630), "372": (L3, 740), "369": (L3, 825),
    "367": (L3, 940), "364": (L3, 1110),
    "389": (R3, 220), "387": (R3, 285), "386": (R3, 320), "383": (R3, 455), "381": (R3, 490), "371": (R3, 790),
    "370": (R3, 825), "365": (R3, 1100),
    "378": (470, 646), "325": (1020, 646), "324": (1100, 646), "323": (1180, 646),
    "300": (L3r, 195), "303": (L3r, 240), "311": (L3r, 410), "313": (L3r, 450), "315": (L3r, 490), "318": (L3r, 530),
    "319": (L3r, 565), "331": (L3r, 790), "338": (L3r, 1010), "340": (L3r, 1100),
    "309": (R3r, 320), "310": (R3r, 410), "312": (R3r, 450), "314": (R3r, 490), "316": (R3r, 530), "317": (R3r, 565),
    "321": (R3r, 650), "333": (R3r, 830), "334": (R3r, 865), "335": (R3r, 930), "336": (R3r, 1060),
    "362": (300, 1165), "361": (370, 1165), "343": (1150, 1165),
    "358": (520, 1198), "357": (600, 1198), "355": (640, 1198), "348": (870, 1198), "347": (910, 1198), "345": (980, 1198),
    "359": (450, 1217), "351": (750, 1217), "349": (900, 1217), "344": (1060, 1217),
}
PLACES[3] = {}
LIFTS[3] = {"W": (315, 820), "E": (1208, 820), "FW": (420, 1185), "FE": (1092, 1185), "C": (700, 1170)}

# ---------- floor 4
RECTS[4] = [
    (312, 200, 336, 1112),    # left wing corridor
    (334, 642, 1165, 662),    # top corridor
    (1163, 285, 1188, 1112),  # right wing corridor
    (312, 1098, 470, 1125),   # bottom left, to the west front lift
    (1040, 1098, 1188, 1125), # bottom right, to the east front lift
    (625, 1105, 885, 1148),   # front lobby with the centre lifts
]
L4, R4, L4r, R4r = 318, 330, 1167, 1184
ROOMS[4] = {
    "446": (L4, 300), "447": (L4, 430), "448": (L4, 465), "450": (L4, 535), "451": (L4, 645), "455": (L4, 705),
    "456": (L4, 810), "457": (L4, 850), "458": (L4, 890), "459": (L4, 925), "461": (L4, 1030),
    "444": (R4, 280), "442": (R4, 525), "454": (R4, 770), "460": (R4, 975), "462": (R4, 1085),
    "438": (420, 645), "436": (530, 645), "425": (810, 645), "422": (920, 645), "421": (965, 645), "420": (1020, 645),
    "419": (1060, 645), "424": (750, 659), "405": (R4r, 630),
    "400": (1175, 290), "401": (R4r, 345), "402": (R4r, 375), "403": (R4r, 410), "404": (R4r, 520), "409": (L4r, 770),
    "411": (R4r, 850), "413": (R4r, 905), "414": (R4r, 1020), "415": (1120, 1112), "416": (1176, 1112), "417": (1070, 1112),
    "464": (750, 1145),
}
PLACES[4] = {}
LIFTS[4] = {"W": (330, 822), "E": (1167, 825), "FW": (455, 1118), "FE": (1048, 1118), "C": (700, 1118)}

# ---------- floor 5 (only the front part has rooms, the rest is the roof)
RECTS[5] = [(420, 1148, 1080, 1175)]
ROOMS[5] = {
    "522": (440, 1151), "520": (535, 1151), "519": (575, 1151), "516": (603, 1151), "515": (630, 1151), "514": (665, 1151),
    "513": (745, 1151), "509": (865, 1151), "507": (897, 1151), "505": (925, 1151), "503": (968, 1151),
    "521": (455, 1172), "518": (590, 1172), "517": (640, 1172), "512": (693, 1172), "511": (750, 1172), "510": (805, 1172),
    "508": (862, 1172), "506": (910, 1172), "504": (980, 1172), "502": (1055, 1172),
}
PLACES[5] = {}
LIFTS[5] = {"FW": (460, 1162), "FE": (1040, 1162), "C": (700, 1162)}

R = 0.25
def safe_mask(f):
    W = 1200 if f == 1 else 1500
    free = np.zeros((W, W), np.uint8)
    for x0, y0, x1, y1 in RECTS[f]: free[y0:y1 + 1, x0:x1 + 1] = 1
    rp = int(np.ceil(R / PX[f])); k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * rp + 1, 2 * rp + 1))
    return free, cv2.erode(free, k)

if __name__ == "__main__":
    for f in range(1, 6):
        free, safe = safe_mask(f)
        pts = dict(ROOMS[f]); pts.update(PLACES[f]); pts.update({"lift" + k: v for k, v in LIFTS[f].items()})
        bad = [n for n, (x, y) in pts.items() if not safe[y, x]]
        n, lab = cv2.connectedComponents(safe, connectivity=8)
        comps = {}
        for nm, (x, y) in pts.items():
            if safe[y, x]: comps.setdefault(int(lab[y, x]), []).append(nm)
        print(f"floor {f}: rooms {len(ROOMS[f])}, bad points {bad}")
        for c, names in comps.items(): print("   part", c, ":", len(names), "points, lifts:", [m for m in names if m.startswith('lift')])
        im = cv2.imread('/mnt/user-data/uploads/' + IMG[f]); v = im.copy()
        v[safe > 0] = (120, 230, 120)
        for nm, (x, y) in pts.items(): cv2.circle(v, (x, y), 4, (255, 0, 0) if not nm.startswith('lift') else (0, 0, 255), -1)
        x0, y0, x1, y1 = CROP[f]; cv2.imwrite(f'check_f{f}.png', cv2.resize(v[y0:y1, x0:x1], None, fx=0.75, fy=0.75))
