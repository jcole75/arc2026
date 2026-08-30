# Colab replay: active-token synthetic curriculum

The completed registered run used the local RTX 4070 Laptop GPU. This bundle
supports an independent Google Colab replay with the same default seeds,
optimizer, step count, batch size, held-out split, metrics, and promotion gate.

1. Open `notebooks/active_token_synthetic_curriculum_colab.ipynb` in Colab.
2. Select a GPU runtime.
3. Upload `active_token_synthetic_bundle_v4.zip` when prompted.
4. Compare the notebook's SHA-256 output with the digest distributed alongside
   the bundle.
5. Execute the remaining cells. The final cell displays the program-level
   promotion decision from `summary.json`.

The bundle also contains the completed local reports. Those reports are the
primary result; a Colab replay is a reproduction, not an additional seed or a
way to tune the registered gate. The planned ARC transfer is intentionally not
included because zero of three local seeds passed the complete synthetic gate.
