# Single-result edit: evidence table

Generated from aggregate JSON. Membership and order are distinct from scores. All population claims are limited to these public held-out slices.

## Verified int8 locality exception

- Rank **503 → 499** with one stored bias float; **479/479** other query score rows bitwise unchanged. 42,956 other product scores for the target query changed. [Replay](quantized-plateau.json)
- Out of cohort, **498/500** score rows stayed identical. [External query probe](plateau-transfer.json)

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
