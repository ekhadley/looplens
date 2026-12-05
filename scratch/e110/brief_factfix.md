Kind: factfix. Row shape: {"gold", "wrong", "sentence", "distractors"}.
- sentence: a TRUE factual statement of 8 to 28 words that an educated adult would know without looking it up, written as one natural sentence. It contains the gold exactly once, with at least 5 words before it (the gold is in the middle or at the end, never near the start). The sentence should give enough context that the gold is the only word that fits (e.g. "The planet closest to the Sun in our solar system is Mercury, which has no moons.").
- gold: the key fact word of the sentence, ONE token (check with the tok command). A proper noun keeps its capital (Paris, Jupiter, Mozart); test the word exactly as it appears in the sentence.
- wrong: a ONE-token word of the same type that would make the sentence false if swapped in for the gold (another city for a city, another planet for a planet). It should be a plausible confusion, and it must not appear in the sentence.
- distractors: 3 more one-token words of the same type, distinct from gold and wrong, none of them in the sentence.
- The project will swap the wrong word into the sentence and ask the model to write the sentence out corrected, so the fact must have exactly one right word in that slot.
Aim: 210 rows, at most 2 rows per gold, at least 130 distinct golds. Spread the gold's position: some in the middle with a clause after it, some at the very end.
Example: {"gold": "Paris", "wrong": "Berlin", "sentence": "The capital city of France, which lies on the River Seine, is Paris.", "distractors": ["Rome", "Madrid", "Vienna"]}
Example: {"gold": "oxygen", "wrong": "nitrogen", "sentence": "The gas that humans need to breathe in order to stay alive is oxygen, which plants give off.", "distractors": ["helium", "hydrogen", "carbon"]}
