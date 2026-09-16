# Optional generic ARC-DSL helpers

`dsl.py` contains reusable grid operations. Use ordinary Python whenever it is clearer.
The functions do not know the current ARC task or its answer.

```python
import dsl
from arc_dsl_bridge import as_grid, to_rows

g = as_grid([[1, 2, 3], [4, 5, 6]])  # tuple-of-tuples
to_rows(dsl.rot90(g))                 # [[4, 1], [5, 2], [6, 3]]
dsl.crop(g, (0, 1), (2, 2))           # ((2, 3), (5, 6))
dsl.ofcolor(g, 5)                     # frozenset({(1, 1)})
```

Coordinates are `(row, column)`, with `(0, 0)` at the upper left. `crop` takes
`(start_row, start_column)` and `(height, width)`. `rot90` rotates clockwise.
`as_grid` validates a rectangular grid of colors 0–9; `to_rows` converts a
grid result back to the list-of-lists required by `transform(grid)`.

`dsl.objects(g, univalued, diagonal, without_bg)` returns a **frozenset** of
objects. `diagonal=False` uses four-neighbor connectivity; `True` uses eight.
`without_bg=True` removes the **most frequent color**, which might not be 0.
Ties have no task-aware resolution. Check that this is the intended background
for the current examples; otherwise use explicit color/index selection.
Object and index sets are unordered: sort by an explicit key (for example,
upper-left coordinate) when a rule needs deterministic selection.

This library supplies primitives, not a solver. Infer the transformation from
training pairs and verify only with the training verifier.
