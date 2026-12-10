"""Export the MAPPO actor to base64 float32 for the browser playground (web/index.html)."""
import base64, numpy as np, torch
sd = torch.load("runs/mappo_curr_s0.pt")
keys = ["net.0.weight", "net.0.bias", "net.2.weight", "net.2.bias", "net.4.weight", "net.4.bias"]
arr = np.concatenate([sd[k].numpy().astype("<f4").ravel() for k in keys])
page = open("web/page.html").read()
sim = open("web/sim.js").read().replace("if (typeof module !== 'undefined') module.exports = SIM;", "")
page = page.replace("/*SIM_JS*/", sim).replace("/*WEIGHTS*/", base64.b64encode(arr.tobytes()).decode())
open("web/index.html", "w").write(page)
print("web/index.html written")
