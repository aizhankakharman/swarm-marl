# build the KBTU website: one index.html with the map data, the plans, the code and the trained network
import base64, json, cv2, numpy as np
from extract2 import load
CROP = {1: (225, 170, 1275, 1250), 2: (225, 170, 1275, 1250), 3: (210, 150, 1320, 1300), 4: (225, 170, 1275, 1250), 5: (225, 170, 1275, 1250)}
data = json.load(open('floors2.json'))
plans, tints = {}, {}
for f in range(1, 6):
    x0, y0, x1, y1 = CROP[f]; data['floors'][str(f)]['crop'] = CROP[f]
    im = load(f)[y0:y1, x0:x1]
    ok, jpg = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 80]); plans[f] = base64.b64encode(jpg.tobytes()).decode()
    safe = cv2.imread(f'safe3_f{f}.png', 0)[y0:y1, x0:x1]
    rgba = np.zeros(safe.shape + (4,), np.uint8); rgba[..., 0] = 255; rgba[..., 1] = 120; rgba[..., 2] = 46; rgba[..., 3] = (safe > 0) * 38
    ok, png = cv2.imencode('.png', rgba); tints[f] = base64.b64encode(png.tobytes()).decode()
sim = open('/home/claude/web/sim.js').read().replace("if (typeof module !== 'undefined') module.exports = SIM;", "")
core = open('kbtu_core.js').read().replace("if (typeof module !== 'undefined') module.exports = KBTU;", "")
page = open('page.html').read()
for k, v in [("/*SIM_JS*/", sim), ("/*CORE_JS*/", core), ("/*FLOOR_JSON*/", json.dumps(data)), ("/*PLANS*/", json.dumps(plans)),
             ("/*TINTS*/", json.dumps(tints)), ("/*WEIGHTS*/", open('/tmp/weights_b64.txt').read().strip())]:
    assert k in page, k; page = page.replace(k, v)
open('index.html', 'w').write(page); print(len(page) // 1024, 'KB')
