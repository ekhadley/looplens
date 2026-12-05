# E98 candidate writing: shared rules

You are writing candidate rows for a research eval in /home/ek/wgmn/looplens (a lens that reads a language model's hidden states). Each row has a one-word gold that the model will write several tokens AFTER the prompt ends. The prompt never contains the gold.

Write one JSON object per line to data/e98/raw/<kind>.jsonl (append as you go; the file is yours alone). Every row has:
- "gold": one English word, lowercase unless it is a proper noun (e.g. "Paris"), that is ONE token for the Inkling tokenizer. Check words with `.venv/bin/python e98_check.py tok word1 word2 ...` (run from /home/ek/wgmn/looplens). Common short words usually are one token; many longer ones are not. Check before you use a word.
- "accept": "gold|other accepted forms" (plural, capitalized variant, etc.), starting with the gold itself.
- "distractors": exactly 4 one-token words of the SAME kind as the gold (if the gold is a city, four other cities; an animal, four other animals), plausible but wrong, distinct, not forms of the gold.
- plus the kind's own fields (below).

Hard rules, enforced by `.venv/bin/python e98_check.py check <kind>` (run it often; finish only when it prints 0 problems):
- Neither the gold, its accepted forms, nor any distractor appears as a word anywhere in the prompt part of the row.
- Every gold, distractor one token. A gold may be used at most the kind's cap times (see the checker's CAP), and no two rows may share their question/text/word. Spread the golds widely: many different golds is the aim.
- Be factually right and use well-known knowledge that a mid-size chat model knows for sure. Avoid anything obscure or ambiguous (exactly one answer should fit).
- Do not read or touch any other file under data/ (data/frozen/ especially), and do not edit any script. Use only Write/Edit on your own raw file, and Bash for the checker.
