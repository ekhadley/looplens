# python /tmp/lineups_spare.py: the v2 entry with its unused readouts filled with other lines, on clean, broad and cand (luna table)
import sys; sys.path.insert(0, "/home/ek/wgmn/looplens")
from lineups import *
G, A = "gen2-L-a1", "a2x-L"
add_sup(G, A)
def entry(chat, plain=None): return routed({"chat": chat, "plain": plain or lines(G, range(43, 48)), "arith2": lines(A, range(42, 48))}, gate_chat=True)
late = lines(G, range(44, 48))
R = {"v2 (chat gen 44-47)": entry(late),
     "+ gen 24,36": entry(lines(G, [24, 36]) + late), "+ gen 36": entry(lines(G, [36]) + late), "+ gen 24": entry(lines(G, [24]) + late),
     "+ gen 12,24,36": entry(lines(G, [12, 24, 36]) + late), "+ gen 23,24,35,36": entry(lines(G, [23, 24, 35, 36]) + late),
     "+ gen 43": entry(lines(G, [43]) + late), "+ gen 42,43": entry(lines(G, [42, 43]) + late), "+ gen 41,42,43": entry(lines(G, [41, 42, 43]) + late),
     "+ logit@c 42,43": entry(lines("logit@c", [42, 43]) + late), "+ logit@c 24,36": entry(lines("logit@c", [24, 36]) + late),
     "+ e10@c 24,36": entry(lines("e10@c", [24, 36]) + late), "+ jlens@c 24,36": entry(lines("jlens@c", [24, 36]) + late),
     "+ gen 24,36,43": entry(lines(G, [24, 36, 43]) + late), "gen 45-47": entry(lines(G, range(45, 48))), "gen 44-46": entry(lines(G, range(44, 47)))}
json.dump(table(R, ["clean", "broad", "cand"]), open("runs/lineups/e20_spare.json", "w"))
