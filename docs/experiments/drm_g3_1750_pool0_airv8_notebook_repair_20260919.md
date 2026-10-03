# DRM G3 1750 Pool0 AIRV8 notebook repair — 2026-09-19

The exact remote notebook `jcole75/drm-g3-1750-pool0-airv8` was pulled before
editing. Despite its title, version 4 embedded
`DRM_AIRV_AUGMENTATIONS_PER_TEST_ITEM='128'`; its protocol description also
said AIRV128. The recipe was hidden inside the single 62 KB runner cell.

Version 5 exposes an editable recipe cell with group size 3, 1,750 optimizer
steps, batch 12, augmentation pool 0, AIRV8, and compilation enabled. The
runner reads those values directly. Its audited source is unchanged outside
those six bindings, and the runtime assets, pinned Docker image, and data
attachments are unchanged.

Fourteen focused tests passed. Fresh remote pullback matched every cell and
resolved the effective settings as group 3, 1,750 steps, pool 0, AIRV8. The
saved kernel is private/offline and requests `NvidiaL4` / `nvidiaL4` (L4x4).
Version 5 is running as an eight-task visible evaluation; it has not been
submitted to the competition.
