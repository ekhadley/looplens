#%% E77: the whitening for the AR's loss, from E65's sums (RMS-normed states over shards 0 to 18 of the FineWeb cache). python e77_whiten.py
# For each visit of the dictionary (the trained 36, 44, 46 and the least-squares heads at 40-43, 45, 47): mu [d] and W [d, d] with z = (x - mu) W, W = Q diag(ev^-1/2) over all 2,304 eigenvectors (E65's choice, k 2,304, no ridge).
from safetensors import safe_open
from safetensors.torch import save_file

from mechtools import *

VISITS = [36, 40, 41, 42, 43, 44, 45, 46, 47]
with safe_open("runs/e65/sums.safetensors", "pt") as f:
    E65_VISITS = json.loads(f.metadata()["visits"])
    mu, cov = f.get_tensor("mu"), f.get_tensor("cov")
idx = [E65_VISITS.index(v) for v in VISITS]
ev, Q = t.linalg.eigh(cov[idx])
print("eigenvalues, smallest / median / largest per visit:", [(f"{e[0]:.2e}", f"{e.median():.2e}", f"{e[-1]:.2e}") for e in ev])
W = Q * ev.rsqrt()[:, None, :]
save_file({"mu": mu[idx].float().contiguous(), "W": W.float().contiguous()}, "runs/e77/whiten.safetensors", metadata={"visits": json.dumps(VISITS)})
