# build the one-floor demo page (3rd floor) with the clean map
import base64, json
from floors import ROOMS
sim = open('/home/claude/web/sim.js').read().replace("if (typeof module !== 'undefined') module.exports = SIM;", "")
core = open('kbtu_core.js').read().replace("if (typeof module !== 'undefined') module.exports = KBTU;", "")
allrooms = sorted({n for f in ROOMS for n in ROOMS[f]})
page = open('page3.html').read()
for k, v in [("/*SIM_JS*/", sim), ("/*CORE_JS*/", core), ("/*FLOOR_JSON*/", open('floor3.json').read()),
             ("/*CLEAN*/", base64.b64encode(open('clean3.png', 'rb').read()).decode()), ("/*ALL_ROOMS*/", json.dumps(allrooms)),
             ("/*WEIGHTS*/", open('/tmp/weights_b64.txt').read().strip())]:
    assert k in page, k; page = page.replace(k, v)
open('index3.html', 'w').write(page); print(len(page) // 1024, 'KB')
