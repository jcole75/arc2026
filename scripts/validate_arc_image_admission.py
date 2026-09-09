"""Validate rendered prompt-only ARC boards against server image admission."""
from __future__ import annotations

from io import BytesIO

from PIL import Image

from render_arc_visual_task import render_task


def validate_image_admission(tasks, *, cell_size, max_images, max_width=1024, max_height=1024):
    """Render every supplied board; never discard examples to fit a limit."""
    for name, value in [('cell_size', cell_size), ('max_images', max_images),
                        ('max_width', max_width), ('max_height', max_height)]:
        if type(value) is not int or value <= 0:
            raise ValueError(f'{name} must be a positive integer')
    if not isinstance(tasks, dict) or not tasks:
        raise ValueError('A nonempty prompt-only task panel is required')
    rows = []
    for task_id, task in tasks.items():
        panels = render_task(task, cell_size=cell_size, separate_boards=True)
        sizes = []
        for panel in panels:
            with Image.open(BytesIO(panel['png'])) as image:
                sizes.append(image.size)
        width = max(w for w, _ in sizes)
        height = max(h for _, h in sizes)
        if len(panels) > max_images or width > max_width or height > max_height:
            raise ValueError(
                f'{task_id}: rendered {len(panels)} images, max {width}x{height}; '
                f'server allows {max_images} images up to {max_width}x{max_height}'
            )
        rows.append({'task_id': task_id, 'image_count': len(panels),
                     'max_width': width, 'max_height': height})
    return {'status': 'passed', 'task_count': len(rows), 'tasks': rows,
            'max_image_count_observed': max(row['image_count'] for row in rows),
            'max_images_allowed': max_images, 'query_outputs_present': False}
