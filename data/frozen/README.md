# Formerly frozen eval families

These four families are visible: the user unfroze them on 2026-11-30 (E112 in the claudelog), and readers have been run and trained on them since.

* Run on them: the lines of submission_e102afwp, submission_e110k and submission_e110j (restart lines only, exact tokens: g-role 0.80 to 0.88, g-cat 0.98 to 0.99, g-code 1.00, mcdm 0.91 to 1.00; no choice of entry had used these families before those numbers), E112's validation reader, and on NDIF with gpt-6-luna submission_e110k, submission_e112j and submission_e112k.
* Trained on: g-role, g-cat and g-code (a fifth of each held out) in E112's final reader, which submission_e112j reads.
* mcdm is workspace-bench bank items: test only, never trained on.

| file | family | what it is | built by |
|---|---|---|---|
| e84f.jsonl | g-role | a story in which one person acts on another and no role is named; the gold is the role of the one who acts | e84_fams.py (E84) |
| e84f.jsonl | g-cat | a list whose category is never named, then a request to extend it; the gold is the category | e84_fams.py (E84) |
| e84f.jsonl | g-code | what a three-line program prints; the gold is the first value it computes | e84_fams.py (E84) |
| e84f.jsonl | mcdm | the bank's multi_concept_directed_modulation: told to think about a scene while copying a sentence; the gold is an object or the emotion of the scene | e84_fams.py (E84) |

Which three generated families are frozen was drawn with a fixed seed before any candidate was written (`FROZEN` in e84_fams.py): one of the four shapes that have a visible bank twin (g-role's twin is rba) and two of the five shapes that no local set has. The visible families of the same build are in data/e84.jsonl.
