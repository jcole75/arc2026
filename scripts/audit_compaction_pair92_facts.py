#!/usr/bin/env python3
"""Training-tool factual spot check of the first paired summary replay.

This is not an automated overall summary-quality metric. It verifies a concrete
contradiction against a grid actually printed in the source conversation.
"""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def delivered_text(path):
    content, reasoning = '', ''
    for line in path.read_text().splitlines():
        if not line.startswith('data:') or line[5:].strip() == '[DONE]':
            continue
        for choice in json.loads(line[5:]).get('choices', []):
            delta = choice.get('delta') or {}
            content += delta.get('content') or ''
            reasoning += delta.get('reasoning_content') or delta.get('reasoning') or ''
    return content, reasoning


def audit(stage):
    request = stage / 'requests/000092.request.body'
    conversation = json.loads(request.read_text())['messages'][1]['content']
    matching_outputs = []
    for line in conversation.splitlines():
        if line.startswith('[Tool result]: '):
            try:
                value = json.loads(line[len('[Tool result]: '):])
            except json.JSONDecodeError:
                continue  # Native file tools also emit non-JSON result text.
            if isinstance(value, dict) and '--- in1 20x16' in value.get('stdout', ''):
                matching_outputs.append(value['stdout'])
    if len(matching_outputs) != 1:
        raise ValueError('Expected one supplied training-pair-1 grid print')
    lines = matching_outputs[0].splitlines()
    start = lines.index('--- in1 20x16') + 1
    grid = [[int(c) for c in row] for row in lines[start:start + 20]]
    if len(grid) != 20 or any(len(row) != 16 for row in grid):
        raise ValueError('Printed training grid shape mismatch')
    bg = Counter(c for row in grid for c in row).most_common(1)[0][0]
    points = [(r, c) for r, row in enumerate(grid) for c, v in enumerate(row) if v != bg]
    r0, r1 = min(r for r, c in points), max(r for r, c in points)
    c0, c1 = min(c for r, c in points), max(c for r, c in points)
    outputs = {}
    for arm, order in [('default', 1), ('nonthinking', 2)]:
        path = stage / f'responses/000092.{order}.{arm}.response.sse'
        content, reasoning = delivered_text(path)
        outputs[arm] = {'response_sha256': digest(path),
                        'delivered_content_chars': len(content), 'reasoning_chars': len(reasoning),
                        'asserts_exact_crop_in_completed_section':
                            'output matches the bounding box of the non-background object in the input, preserving the relative pattern' in content,
                        'later_rejects_direct_bbox_match':
                            'does **not** match the input\'s bounding box content directly' in content,
                        'asserts_input_object_9x11': 'input object is 9x11 in size' in content,
                        'states_correct_9x9_object': '9x9 spiral-like' in content}
    return {'schema': 'compaction-pair92-training-fact-spotcheck-v1',
            'request_sha256': digest(request), 'query_labels_loaded': False,
            'truth_source': 'training pair 1 grid printed in source request tool result',
            'training_input_shape': [20, 16], 'background': bg,
            'nonbackground_bbox_inclusive': [r0, c0, r1, c1],
            'nonbackground_shape': [r1-r0+1, c1-c0+1], 'arms': outputs,
            'limit': 'One factual spot check; not total fidelity or downstream ARC accuracy.'}


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--stage', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.stage)
    args.output.write_text(json.dumps(result, indent=2) + '\n')
    print(json.dumps(result))
