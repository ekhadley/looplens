#%% The lineups of e96_lineup.py and e102_table.py: v11m's chat-route and plain-route restart readers by slot, and the box readers that replace them.

V11M = {"rsp": "rsg-e87p2-r16", "rsg": "rsg-r16", "rsn": "rsg-e87v-r16"}
SLOT = {26: "rsp", 29: "rsp", 37: "rsg", 38: "rsg", 39: "rsn", 40: "rsn"}
LINEUPS = {"v11m": {}, "v11m-box": V11M,
           "A": {"rsp": "e96-wp-r16", "rsg": "e96-w-r16", "rsn": "e96-wn-r16"}, "A-rsg": {"rsg": "e96-w-r16"},
           "B": {"rsp": "e96-bp-r16", "rsg": "e96-bw-r16", "rsn": "e96-bn-r16"}, "B-rsg": {"rsg": "e96-bw-r16"},
           "C": {"rsp": "e102c-p-r16", "rsg": "e102c-w-r16", "rsn": "e102c-n-r16"}, "D": {"rsp": "e102d-p-r16", "rsg": "e102d-w-r16", "rsn": "e102d-n-r16"}}  # E102 (session sly-egret)
for a in "ACD":  # per-slot mixes of A, C and D: e.g. "pC-wA-nD" takes rsp from C, rsg from A and rsn from D
    for b in "ACD":
        for c in "ACD":
            if len({a, b, c}) > 1: LINEUPS[f"p{a}-w{b}-n{c}"] = {"rsp": LINEUPS[a]["rsp"], "rsg": LINEUPS[b]["rsg"], "rsn": LINEUPS[c]["rsn"]}
for a in "ACD":  # E102's arm E: a pass-2 reader alone (e102e-p, trained with E100's END rows), with another arm's readers at 37 to 40
    LINEUPS[f"{a}+E"] = LINEUPS[a] | {"rsp": "e102e-p-r16"}

def vote(tokens: list, options: list, names) -> int:
    """The option index a line votes for, or -1: the first token naming any option decides, and only if it names exactly one."""
    for x in tokens:
        hit = [k for k, o in enumerate(options) if names(x, o)]
        if hit: return hit[0] if len(hit) == 1 else -1
    return -1
LINEUPS |= {"v11m+FWp": {"rsp": "fwp-r16"}, "A+FWp": LINEUPS["A"] | {"rsp": "fwp-r16"}, "A+FW": LINEUPS["A"] | {"rsg": "fw-r16"}}  # E100's warm-started END readers: fwp at 26-29 (from rsg-e87p2), fw at 37-41 (from rsg-r16)
LINEUPS |= {"D+FWp": LINEUPS["D"] | {"rsp": "fwp-r16"}}  # every reader with E93's plan kinds held out (sly-egret)
LINEUPS |= {"FWp-wD-nA": {"rsp": "fwp-r16", "rsg": "e102d-w-r16", "rsn": LINEUPS["A"]["rsn"]}, "FWp-wA-nD": {"rsp": "fwp-r16", "rsg": LINEUPS["A"]["rsg"], "rsn": "e102d-n-r16"}}  # hedges for D's guard drops (sly-egret, 18:50)
