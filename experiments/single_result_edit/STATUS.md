# Single-result edit: evidence table

Generated from aggregate JSON. Membership and order are distinct from scores. The closed-cohort screens and independent transfer probes are labeled separately.

## Verified quantized locality exceptions

- Rank **503 → 499** with one stored bias float; **479/479** other query score rows bitwise unchanged. 42,956 other product scores for the target query changed. [Replay](quantized-plateau.json)
- Out of cohort, **498/500** score rows stayed identical. [External query probe](plateau-transfer.json)
- **15 weights** combined with **465/465** other benchmark query codes unchanged. Top-500 membership changed for **12/500** new strings. [Composition](plateau-composition-20.json)
- WANDS edits on the independent FiQA catalog changed **23/648** top-500 lists; no judged recall@500 changes. [Cross-catalog replay](composition-fiqa.json)
- One activation-modulated scale: rank **501 → 500**, **735** protected score rows identical and 7/494 unguarded codes changed. [Scale replay](gamma-plateau.json)
- One bias plus one scale on the same channel: rank **503 → 499**, **979** protected score rows identical. [Affine replay](affine-plateau.json)
- Separate BGE/FiQA 10-bit replay: rank **501 → 499**, **775** other codes identical; **1/480** external lists changed. [Crossover](crossover-bge-fiqa-10.json)
- BGE/WANDS 6-bit: rank **501 → 496**, **479** other benchmark and **648** external finance rows unchanged; **3/2000** independent retail lists changed. [Retail audit](bge-wands-external.json)
- Mined BGE one-weight patch: **2** Exact admissions on one target query, **4575** guards and **1500** reserved retail codes unchanged. [Wide-guard physical replay](guard-scaling-bge-physical.json)
- The wider ESCI test, which includes those 1,500 strings, found **3/8952** changed candidate sets. [Full audit](bge-full-retail.json)

## Physical E5 query-encoder edits

| Edit | Target rank before → after | Other queries with changed top-500 set | Other queries with changed top-ten order |
|---|---:|---:|---:|
| [Final bias](results.json) | 504 → 500 | 104/352 | 17/352 |
| [Final bias](results.json) | 555 → 500 | 352/352 | 235/352 |
| [Final bias](results.json) | 700 → 500 | 352/352 | 321/352 |
| [Final scale](gamma.json) | 504 → 500 | 66/352 | 7/352 |
| [Final scale](gamma.json) | 555 → 500 | 326/352 | 158/352 |
| [Final scale](gamma.json) | 700 → 500 | 338/352 | 255/352 |
| [One FFN weight](ffn.json) | 504 → 500 | 53/352 | 8/352 |
| [One FFN weight, wider search](ffn-expanded.json) | 504 → 500 | 66/352 | 6/352 |
| [One FFN weight, deeper miss](ffn-mid.json) | 555 → 500 | 352/352 | 233/352 |

## Exact membership feasibility for a single final-bias direction

- At original rank 504, **388/388** target-feasible directions were blocked by a strict membership witness on the 352 audited queries. [Certificate](membership-certificate.json)
- At original rank 555, **140/140** target-feasible directions were blocked by a strict membership witness on the 352 audited queries. [Certificate](membership-certificate-mid.json)

## Score locality

- Rank 504: the non-target item and query spans still have ranks 384 and 384. [Exact one-sided dot-product score isolation is impossible in this geometry.](README.md)
- Rank 555: the non-target item and query spans still have ranks 384 and 384. [Exact one-sided dot-product score isolation is impossible in this geometry.](README.md)
- Rank 700: the non-target item and query spans still have ranks 384 and 384. [Exact one-sided dot-product score isolation is impossible in this geometry.](README.md)
- [exact three query item overrides](robust-item.json): three target ranks [500, 500, 500]; 0/352 other memberships changed.
- [static item bias](robust-item.json): three target ranks [183, 342, 500]; 1/352 other memberships changed.

## Structurally localized float32 token-weight edits

- **504 → 500**: **2/8952** external queries read the edited token row; **1** changed top-500 membership. [Exposure audit](token-embedding-full-retail.json)
- **555 → 500**: **2/8952** external queries read the edited token row; **2** changed top-500 membership. [Exposure audit](token-embedding-full-retail.json)
- **509 → 500**: **3/8952** external queries read the edited token row; **2** changed top-500 membership. [Exposure audit](token-embedding-full-retail.json)
- A buffered rank **504 → 490** required one token coordinate and changed **0** of 1,500 reserved top-500 memberships. [Buffered test](token-embedding-buffered.json)
- BGE buffered rank **514 → 490**: same token row, no matches in **8952** independent retail strings. [Buffered BGE](token-embedding-bge-buffered.json)
