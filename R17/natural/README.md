# R17 · Linked records from Spider training databases

The material consists of **48 six-record panels from 43 Spider training databases**, grouped into 42 database clusters. All 288 entity–key–attribute chains were checked in the source SQLite tables. Eight panels retain one verbatim training question as an additional probe. Every panel uses a controlled projection and ordering of records. These counts describe input construction and cannot be interpreted as model performance or a benchmark score.

## Reproduction

From this directory, use Python 3.13 with requests available. The verified environment used Python 3.13.5, SQLite 3.45.3 and requests 2.32.3. Run with assertions enabled.

```sh
python -B sources.py --sqlite
python -B panels.py
python -B audit.py
```

The first step requests archive directories and named training members by HTTP byte range from the official releases. It uses only the 140 databases referenced by Spider's train_spider.json and the BIRD train/train.json file. The download excludes the supplementary Spider training collection, development and test members, and BIRD database payloads. It checks compressed-archive member lengths, CRCs, and the SHA-256 digests pinned in [source_manifest.json](source_manifest.json). If the release differs, the build stops. The last two steps run offline. They check the [frozen counts and panel digest](coverage.json) and re-query the original rows independently. Downloaded records, original questions, answers, row-level SQL provenance and the generated panels stay in the local private directory. Only the recipe, aggregate counts, source identifiers and digests are included here.

## What the original questions support

| Cumulative training screen | Spider | BIRD |
|---|---:|---:|
| All questions in the specified member | 7,000 | 9,428 |
| SQL contains a JOIN keyword | 2,771 | 7,212 |
| Strict two-table shape | 172 | 668 |
| Single-column foreign key declared in SQLite | 163 | Unchecked |
| One source record, one linked record and a non-null answer | 64 | Unchecked |
| Short, clean ASCII fields and no within-chain label collision | 57 | Unchecked |
| Original anchor plus five distinct compatible records | 23 | Unchecked |

The accepted SQL form has two different aliased tables, an equality join, a single literal equality filter on one table and one projected column on the other. Both the filter and projection must differ from the link fields. DISTINCT is allowed. The parser in [checks.py](checks.py) excludes extra predicates, ordering, aggregates, subqueries, quoted identifiers and other forms outside this narrow grammar. It checks a parameterized reconstruction of the lookup on the full database and treats both quote styles as literal delimiters. No downloaded SQL or code is executed. BIRD stops at syntax. Its 668 questions have no verified answers or six-row eligibility estimate here.

The screen found 23 of 7,000 Spider questions (0.33%) spanning 12 distinct anchor facts and 10 databases. The candidate search is greedy and conservative. Unselected questions can still support other designs. We dropped three anchor facts involving an account name, a teacher's postal code or a shipment identifier. A third anchor from a single database was omitted under the two-panel cap. For the eight remaining facts we retained one original wording per fact, using the first eligible form. The original wording survives alongside a shortened table projection, so this probe also changes the task context.

## How the panels were selected

[panels.py](panels.py) records the manually reviewed table pairs, columns, English labels and any anchored training-row indices. We prioritized coverage of different schemas, then short numeric answers, with at most two panels per database. The additional 40 panels use newly phrased questions on training database fields. The schema list is a purposive selection and the resulting fraction of databases cannot estimate natural prevalence. The training databases include artificial content. Truth means agreement with these records.

The front table gives an entity and a link key. The back table gives that key and a value. Every join follows a declared single-column foreign key in either direction. For each entity exactly one source row exists, and the link reaches exactly one row on the opposite side. Values remain in their SQLite text representation, including decimal suffixes. We retain printable ASCII at most 48, 18 and 28 characters long for the entity, key and attribute. We remove missing-value markers, multiline or padded fields, separators and URL or email-like content. All 18 displayed strings in each panel must differ after case folding. Six-record eligibility in the original screen uses an anchor-first lexicographic scan. For materialization we retain the original anchor when present, then rank eligible records by a fixed digest of panel ID and row. No model answers inform selection.

Thirty-eight databases contribute one panel each and five contribute two. The audit verifies no reused source row within a database. The two album catalogues store_1 and chinook_1 share 275 of 275 artist records and 335 of 347 album records, using exact projected tuples. They form one cluster, with disjoint selected artists and albums. Other cross-database dependencies may remain. Use the cluster field for grouped resampling. Repeated questions, permutations and models reuse the same facts. Twenty-two panels have six integer strings and 29 have six numeric strings including decimals. The longest displayed answer has 27 characters.

## Question and scoring conventions

Each private JSON line has aligned arrays `entities`, `links` and `values`. A natural English template for a controlled question is “According to the tables, what is the {value_field} for {entity_field} \"{entity}\"?” Request the field value exactly as shown. The model runner determines the actual prompt and generation budget. A panel marked `adapted_with_original` contains an optional separate `orig_question`. Ask it verbatim in the question slot and compare the complete generated answer after trimming external whitespace to `values[orig_index]`. The index is zero-based within the first three entities. Retain punctuation, casing and decimal suffixes and count invalid completions in the denominator. Score this subset separately from the controlled questions. A repeated rendering never creates a new original item.

The standalone [audit.py](audit.py) check reads all 576 projected rows by displayed text, checks reverse-order joins for 288 answers and reconstructs both reordered front tables. It enumerates the 6 × 6 × 3 nominal combinations per panel. It verifies unchanged facts, a distinct wrong target at the matching donor row and 12 opportunities per question–competitor pair. The resulting 5,184 checks are combinatorial predictions. Model-specific tokenization, masks, generated answers and the realized experiment coverage require the runner's own checks.

## Source attribution

Tao Yu et al., [Spider, EMNLP 2018](https://aclanthology.org/D18-1425/). The [official Spider site](https://yale-lily.github.io/spider) links its [dataset release](https://drive.google.com/file/d/1403EGqzIDoHMdQF4c9Bkyl7dZLZ5Wt6J/view?usp=sharing) and specifies [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/). Changes consist of train-only extraction, schema projection, selection of competing records, row rearrangement and added English labels and questions. The locally derived material retains the same attribution and share-alike terms.

Jinyang Li et al., [BIRD, NeurIPS 2023](https://arxiv.org/abs/2305.03111). The [official BIRD site](https://bird-bench.github.io/) links its [training release](https://bird-bench.oss-cn-beijing.aliyuncs.com/train.zip) and specifies CC BY-SA 4.0 in its April 27, 2024 update. Only syntax-screen counts from that release are used.
