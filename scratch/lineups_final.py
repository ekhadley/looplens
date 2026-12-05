# python /tmp/lineups_final.py <gen lens> <a2 lens>: the v2 entry's routing with these lenses, on every test set
import sys; sys.path.insert(0, "/home/ek/wgmn/looplens")
from lineups import *
G, A = sys.argv[1:3]
add_sup(G, A)
R = {f"v2: {G} chat 44-47, plain 43-47; {A} 42-47": routed({"chat": lines(G, range(44, 48)), "plain": lines(G, range(43, 48)), "arith2": lines(A, range(42, 48))}, gate_chat=True),
     f"{G} 44-47 everywhere, no gate": lines(G, range(44, 48)), f"{A} 42-47 everywhere": lines(A, range(42, 48))}
rows = table(R)
json.dump(rows, open(f"runs/lineups/final_{G}_{A}.json", "w"))
