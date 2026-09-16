# Generic ARC-DSL primitive index

The optional `dsl.py` has reusable operations, not task answers. It takes
tuple-of-tuples grids; use `from arc_dsl_bridge import as_grid, to_rows` to
convert from and back to the list grid required by `transform(grid)`.

Common grid operations: `dsl.rot90(g)` rotates clockwise;
`dsl.hmirror(g)` flips top/bottom; `dsl.vmirror(g)` flips left/right;
`dsl.crop(g, (row, col), (height, width))` extracts a rectangle;
`dsl.replace(g, old, new)` substitutes one color; `dsl.ofcolor(g, color)`
returns its `(row, col)` positions.

Object operations: `dsl.objects(g, univalued, diagonal, without_bg)` returns
an unordered frozenset of objects, each a frozenset of
`(color, (row, col))` cells. `diagonal=False` uses four-neighbor connectivity;
`True` uses eight. `without_bg=True` removes the *most frequent* color, which
need not be 0. `dsl.subgrid(obj, g)` crops to an object's bounds;
`dsl.normalize(obj)` shifts its upper-left occupied cell to `(0, 0)`;
`dsl.shift(obj, (dr, dc))` moves its coordinates;
`dsl.paint(g, obj)` draws it on an existing grid, clipping out-of-bounds
cells. Sort objects by an explicit position/size/color key before choosing
one; frozenset iteration order is not a geometric rule.

Use only primitives that fit the rule inferred from the training pairs, and
check the resulting `transform(grid)` with the existing training verifier.
