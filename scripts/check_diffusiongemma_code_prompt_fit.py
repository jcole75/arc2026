#!/usr/bin/env python3
"""CPU-only tokenizer check for a frozen DiffusionGemma code-search panel."""

import json
from pathlib import Path

from transformers import AutoProcessor

from eval_diffusiongemma_code_multisample_holdout15 import fit_prompt


def main() -> None:
    processor = AutoProcessor.from_pretrained('/model', local_files_only=True)
    challenges = json.loads(Path('/data/challenges.json').read_text())
    rows = []
    for task_id, task in challenges.items():
        ids, _prompt, skipped = fit_prompt(processor, task)
        rows.append({'task_id': task_id,
                     'prompt_tokens': int(ids.numel()) if ids is not None else None,
                     'skipped_demo_pairs': skipped,
                     'total_demo_pairs': len(task['train'])})
    receipt = {'schema': 'diffusiongemma-code-prompt-fit-v1', 'rows': rows,
               'max_prompt_tokens': max(row['prompt_tokens'] for row in rows
                                        if row['prompt_tokens'] is not None),
               'tasks_with_skipped_demos': sum(row['skipped_demo_pairs'] > 0 for row in rows),
               'tasks_without_fitting_prompt': sum(row['prompt_tokens'] is None for row in rows)}
    output = Path('/output/PROMPT_FIT.json')
    output.write_text(json.dumps(receipt, indent=2) + '\n')
    print(json.dumps(receipt), flush=True)


if __name__ == '__main__':
    main()
