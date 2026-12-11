# Benchmark datasets

[← README](../README.md) · [Documentation index](README.md)

`flexible_ordinal.datasets` provides seven public ordinal benchmarks and a
stratified splitter. No data is bundled with the package.

## Fetching data

```python
from flexible_ordinal.datasets import describe, fetch, list_datasets

print(list_datasets())
data = fetch("esl")
print(data, data.classes, data.frequencies)
```

`fetch(name)` downloads a dataset on demand, verifies its recorded SHA-256, and
checks its parsed shape and label set, so a changed upstream file fails loudly
rather than quietly altering a benchmark. It returns a `Dataset` with:

| Attribute | Contents |
| --- | --- |
| `X` | float64 feature matrix |
| `y` | Original labels, not renumbered ranks |
| `classes` | The declared category order |
| `frequencies` | Rows per category |
| `name`, `source`, `citation` | Provenance |

Files are cached at `~/.cache/flexible_ordinal`; set `FLEXIBLE_ORDINAL_DATA` (or
pass `cache=`) to use another directory. With `download=False`, `fetch` uses only
the cache and raises `FileNotFoundError` if the file is missing or fails its
checksum; a failing file is left in place for inspection. `describe(name)`
returns the download specification without downloading anything.

| Name | Rows | Features | Categories | Original labels | Source |
| --- | ---: | ---: | ---: | --- | --- |
| `wine_red` | 1,599 | 11 | 6 | 3–8 | UCI Wine Quality (Cortez et al., 2009) |
| `wine_white` | 4,898 | 11 | 7 | 3–9 | UCI Wine Quality (Cortez et al., 2009) |
| `era` | 1,000 | 4 | 9 | 1–9 | OpenML (ORCA collection) |
| `esl` | 488 | 4 | 9 | 1–9 | OpenML (ORCA collection) |
| `lev` | 1,000 | 4 | 5 | 0–4 | OpenML (ORCA collection) |
| `swd` | 1,000 | 10 | 4 | 2–5 | OpenML (ORCA collection) |
| `fireman` | 40,768 | 10 | 16 | 1–16 | CORN repository (Shi, Cao and Raschka) |

Every specification declares its category order explicitly, and labels are never
renumbered: LEV is labelled 0–4 and SWD 2–5, so an assumed 1..K range would
silently mislabel both.

## Splitting

```python
from flexible_ordinal.datasets import stratified_split

train, valid, test = stratified_split(data.y, data.classes, seed=0)
```

`stratified_split(y, classes, fractions=(0.6, 0.2, 0.2), seed=0)` returns sorted
row indices, one array per fraction, preserving the natural category
frequencies. Each category's rows are shuffled and divided by the fractions,
subject to integer rounding:

- A category with at least as many rows as there are splits contributes at least
  one row to every split.
- A category with fewer rows than splits fills the splits in order, training
  first, so it may be absent from later held-out splits. Training coverage of
  every category takes precedence, because `fit()` requires it.
- Integer rounding and these coverage rules take precedence over exact
  proportions.

> **Changed after v0.2.0.** In v0.2.0, a category with three to six rows could
> receive no validation rows (for example, five rows were split 3/0/2 rather
> than 3/1/1). Only those categories' rows move; the random stream is unchanged.
> Among the benchmarks this affects `esl` category 9 (4 rows: 2/0/2 → 2/1/1) and
> `wine_white` category 9 (5 rows: 3/0/2 → 3/1/1), so their splits differ from
> the ones used for the reported results.

The splitter is intended for ungrouped observations. For grouped or temporal data,
construct suitable partitions yourself.

## Fireman balanced partition

`fetch_fireman_balanced()` returns a separate, published partition as a dict of
three `Dataset` objects (`"train"`, `"valid"`, `"test"`) with 30,922, 1,628, and
8,138 rows. Its labels are 0–15, unlike the full Fireman file's 1–16; the 16
ordered categories correspond in order but the encodings differ. Because the
partition is fixed upstream and its category counts are equalized, it is a
different benchmark from a new split of `fetch("fireman")`; keep the two distinct.
