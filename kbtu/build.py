import base64, json, cv2
from floors import IMG, CROP
sim = open('/home/claude/web/sim.js').read().replace("if (typeof module !== 'undefined') module.exports = SIM;", "")
core = open('kbtu_core.js').read().replace("if (typeof module !== 'undefined') module.exports = KBTU;", "")
plans = {}
for f in range(1, 6):
    x0, y0, x1, y1 = CROP[f]
    im = cv2.imread('/mnt/user-data/uploads/' + IMG[f])[y0:y1, x0:x1]
    ok, jpg = cv2.imencode('.jpg', im, [cv2.IMWRITE_JPEG_QUALITY, 82]); plans[f] = base64.b64encode(jpg.tobytes()).decode()
page = open('page.html').read()
for k, v in [("/*SIM_JS*/", sim), ("/*CORE_JS*/", core), ("/*FLOOR_JSON*/", open('floors.json').read()), ("/*PLANS*/", json.dumps(plans)), ("/*WEIGHTS*/", open('/tmp/weights_b64.txt').read().strip())]:
    assert k in page, k; page = page.replace(k, v)
open('index.html', 'w').write(page); print(len(page) // 1024, 'KB')
