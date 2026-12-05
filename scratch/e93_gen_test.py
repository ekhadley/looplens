import time
from mechtools import *
from utils import chat, gen
CT = "<|content_text|>"
T = [("Write two lines with the same sentence structure, about two different things.", "A bird sleeps in a nest,"), ("Write two lines that say opposite things.", "In summer the afternoons are long and hot,"),
     ("Write a well-known saying, split across two lines.", "A bird in the hand"), ("Write a one-line riddle, then on the next line a full sentence that ends with the answer.", "I have keys but open no locks, and people play me,"),
     ("Write two short lines. The second line must end with the name of a color.", "The lemons piled up in the wooden bowl,"), ("Write two lines. The first lists three things; the second is a sentence that ends with what they all are.", "Apple, banana and cherry,"),
     ("Write two short lines. The second line must end with a number written as a word.", "A spider crept by on all of its legs,"), ("Write a question on one line, then on the next line a full sentence that ends with the answer.", "What do bees make inside their hives?")]
asks = [m for i, l in T for m in (chat(i) + CT + l + "\n", f"{i}\n{l}\n")]
t0 = time.time(); out = gen(asks, max_new_tokens=24, do_sample=False, per_request=16); print(f"{time.time() - t0:.0f} s for {len(asks)}")
for a, o in zip(asks, out): print(repr(a[-60:]), "->", repr(o[:120]))
