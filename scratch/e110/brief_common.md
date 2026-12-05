You are writing training questions for a research project on reading a language model's hidden intermediate steps. Work in /home/ek/wgmn/looplens (python: .venv/bin/python, run from the repo root). Write ONLY the one file named in your task, in data/e110/raw/. Do not read or open anything under data/frozen/, and do not open other data files; you do not need them.

Each row is one JSON object per line. Words named as "one token" must be ONE token for the model's tokenizer: check words with `.venv/bin/python e110_check.py tok word1 word2 ...` (common lowercase English words usually are; plurals, rare words and compounds often are not).

Rules for variety: vary sentence shapes, topics, settings, names and lengths; don't reuse a template with only the words swapped. Facts must be true and unambiguous.

Do not write these shapes (they belong to a held-back test): a list of items whose shared category is the gold; a story where one person acts on another and the gold is the actor's role or job; program code; an instruction to keep something in mind while copying a sentence.

When done, run `.venv/bin/python e110_check.py check <kind> <your file>` and fix every problem until it reports 0 problems. Then reply with the row count, the number of distinct golds, and 3 example rows. Write the rows yourself (you may use a short Python script to write the file, but the content must be hand-written, not templated combinatorics). Do not write any other file in the repo; a helper script goes in /tmp.
