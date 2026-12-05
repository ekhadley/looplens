# python /tmp/lineups_spare2.py: the v2 entry with other lineups on its plain-text route, on clean, broad and cand (luna table)
import sys; sys.path.insert(0, "/home/ek/wgmn/looplens")
from lineups import *
G, A = "gen2-L-a1", "a2x-L"
add_sup(G, A, "hop2-L-a1", "gen2-L")
def entry(plain): return routed({"chat": lines(G, range(44, 48)), "plain": plain, "arith2": lines(A, range(42, 48))}, gate_chat=True)
late = lines(G, range(43, 48))
R = {"v2 (plain gen 43-47)": entry(late), "gen 44-47": entry(lines(G, range(44, 48))), "gen 42-47": entry(lines(G, range(42, 48))),
     "+ gen 24,36": entry(lines(G, [24, 36]) + late), "+ gen 36": entry(lines(G, [36]) + late), "+ gen 24": entry(lines(G, [24]) + late), "+ gen 12,24,36": entry(lines(G, [12, 24, 36]) + late),
     "+ gen 20,24,36,37": entry(lines(G, [20, 24, 36, 37]) + late), "+ gen 33-36": entry(lines(G, range(33, 37)) + late), "+ gen 22,24,33-36": entry(lines(G, [22, 24, 33, 34, 35, 36])[:5] + late),
     "+ e10 24,36": entry(lines("e10", [24, 36]) + late), "+ e10 4,20,24,37": entry(lines("e10", [4, 20, 24, 37]) + late), "+ logit 24,36": entry(lines("logit", [24, 36]) + late), "+ jlens 24,36": entry(lines("jlens", [24, 36]) + late), "+ jlens 22,24,33-36": entry(lines("jlens", [22, 24, 33, 34, 35]) + late),
     "e10 4,20,24,37,43-46": entry(lines("e10", [4, 20, 24, 37, 43, 44, 45, 46])), "e10 24,36 + gen 43-46": entry(lines("e10", [24, 36]) + lines(G, range(43, 47))),
     "+ hop2 24,36": entry(lines("hop2-L-a1", [24, 36]) + late), "hop2 43-47": entry(lines("hop2-L-a1", range(43, 48)))}
json.dump(table(R, ["clean", "broad", "cand"]), open("runs/lineups/e20_spare_plain.json", "w"))
