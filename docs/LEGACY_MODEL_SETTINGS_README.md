# Model Settings Library

This project previously stored a very large `MODEL_SETTINGS` dictionary in `src/modules/config.py`.
During the refactor, the config was split into smaller modules for clarity, but you can still access the full collection of model configurations as a library for reuse.

## Generate the reference files

Run:

```
python docs/extract_legacy_model_settings.py
```

This produces:

- `docs/MODEL_SETTINGS_LIBRARY.py` — Python file with a single dict variable `MODEL_SETTINGS` (full set).
- `docs/MODEL_SETTINGS_LIBRARY.json` — JSON version for easy viewing.

For completeness, the script also writes the `LEGACY_MODEL_SETTINGS.*` files with the same content.

Open either file and copy any model configuration blocks you want into your current config.
