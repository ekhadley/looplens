Kind: xlate. Row shape: {"lang", "source", "english"}.
- lang: the language of the source sentence, one of the languages given in your task (spelled as in: "French", "Spanish", "German", "Italian", "Portuguese").
- source: one correct, natural, everyday sentence in that language, of about 6 to 12 words, with normal accents and punctuation.
- english: its natural English translation, 5 to 14 words, which ENDS on a concrete content word (a noun, adjective or verb; not a pronoun, name, number or function word). That last word must be ONE token, lowercase, at least 3 letters (check with the tok command), must appear only once in the English sentence, and must NOT appear in the source sentence (so no cognates spelled identically, such as "piano" or "radio").
- A fluent translator should end the English sentence on exactly that word: avoid sentences with several equally natural English word orders. Prefer sentences where the last English word does not correspond to the last word of the source (different word order), but mix both.
- Simple vocabulary: everyday objects, food, animals, weather, family, work, travel, the home, school, colours, feelings.
Aim: 230 rows split evenly over your languages, at most 3 rows ending on the same English word, at least 120 distinct last words.
Example: {"lang": "French", "source": "Le chat dort sur le canapé rouge.", "english": "The cat is sleeping on the red sofa."}
Example: {"lang": "German", "source": "Gestern habe ich im Garten einen kleinen Vogel gesehen.", "english": "Yesterday I saw a small bird in the garden."}
