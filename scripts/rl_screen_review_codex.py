"""Offline evidence for the 2026-10-30 RL candidate sanity review.

Reads the three candidate sources and local evaluation challenges; writes JSON only
on stdout. No generator imports, network, subprocesses, GPU, or file mutations.
Run: python3 -B scripts/rl_screen_review_codex.py > /tmp/rl_screen_review.json
     python3 -B scripts/rl_screen_review_codex.py --manifest
     nice -n 15 ionice -c 3 python3 -B scripts/rl_screen_review_codex.py --metadata

This is an independent, task-specific reviewer, not a general ARC solver. Family
names were visible; the two run-parity serializations needed the descriptions.
The initial frozen checks are retained separately from subsequent implementation
corrections. Unresolved tasks are not silently dropped or called incorrect.
"""
import argparse
import collections
import copy
import hashlib
import json
from pathlib import Path
BASE = Path('/media/jcole75/8T/arc2026-data')
REPO = Path(__file__).resolve().parents[1]
FILES = {'forge': (BASE / 'rl_screen_20261030/forge_screen_challenges.json', BASE / 'rl_screen_20261030/forge_screen_solutions.json'), 'arc2': (BASE / 'rl_screen_20261030/arc2train_hard_challenges.json', BASE / 'rl_screen_20261030/arc2train_hard_solutions.json'), 'nvarc': (BASE / 'nvarc_v2_rft_pool_v1_20261012/challenges.json', BASE / 'nvarc_v2_rft_pool_v1_20261012/solutions.json')}
SEED = 'codex-20261030:'
MANIFEST = {'forge': ['syn_periodic_repair_0089febc0091',
           'syn_rotate_grid_90_clockwise_011c7c5ef374',
           'syn_mark_odd_rectangle_centers_0014587f2bd5',
           'syn_manhattan_connect_endpoints_0077205fce20',
           'syn_bridge_diagonal_endpoints_009be369f209',
           'syn_recolor_unique_largest_02f1ff0a9517',
           'syn_block_majority_downsample_01e03079611e',
           'syn_reflect_grid_left_right_0027e0d88ed1',
           'syn_crop_between_corner_markers_006682548980',
           'syn_transpose_grid_main_diagonal_0002ec16b5fa',
           'syn_connect_aligned_pairs_then_crop_foreground_0046ae8193ed',
           'syn_wave5_bridge_diagonal_endpoints_then_gravity_down_007e43e4812f',
           'syn_recolor_largest_irregular_then_bbox_origin_tape_006804bece3f',
           'syn_wave4_gravity_up_then_transpose_anti_002b0fc70f48',
           'syn_complete_axis_mirror_then_row_run_serpentine_tape_00195c38c131',
           'syn_wave4_gravity_up_then_gravity_right_014f19149dc8',
           'syn_mirror_axis_then_row_run_serpentine_tape_0157fd5a9e12',
           'syn_wave5_mirror_axis_then_gravity_up_00ef361b31a2',
           'syn_wave4_gravity_up_then_transpose_main_0171fbccfab9',
           'syn_bridge_diagonal_endpoints_then_empty_line_packed_tape_00a650f9ec2b',
           'syn_conditional_mirror_axis_or_connect_cued_manhattan_00291d13f06b',
           'syn_conditional_mirror_axis_or_hollow_solid_rectangles_00a52dee4dd0',
           'syn_conditional_mirror_axis_or_complete_quarter_turn_orbit_017b5e10e4cc',
           'syn_conditional_repair_damaged_frame_or_draw_nested_frames_by_count_011d7aa713f8',
           'syn_conditional_highlight_rectangle_interiors_or_mark_unique_smallest_object_000fb106e59f',
           'syn_conditional_repair_alternating_pattern_or_sort_histogram_bars_000416f6fe3d',
           'syn_conditional_bounding_boxes_or_mark_unique_smallest_object_00486163ca8a',
           'syn_conditional_fill_holes_or_mirror_axis_002511f89f5f',
           'syn_conditional_connect_pairs_or_reflect_by_marker_side_006216a8b366',
           'syn_conditional_keep_unique_size_or_repair_alternating_pattern_008f722058f4',
           'syn_parallel_mirror_axis_and_reflect_by_marker_side_002a2419e492',
           'syn_parallel_repair_alternating_pattern_and_translate_by_arrow_016f893ff8da',
           'syn_parallel_fill_holes_and_mark_rectangle_centers_00e735154e2c',
           'syn_parallel_fill_holes_and_recolor_largest_irregular_004ffd13428d',
           'syn_parallel_reflect_by_marker_side_and_connect_aligned_pairs_023e18059cb8',
           'syn_parallel_extend_directed_rays_and_draw_nested_frames_by_count_00f9bbe4ac12',
           'syn_parallel_bridge_diagonal_endpoints_and_draw_nested_frames_by_count_000a73f3b962',
           'syn_parallel_outline_rectangles_and_hollow_solid_rectangles_00fc08923550',
           'syn_parallel_bridge_diagonal_endpoints_and_connect_cued_manhattan_001fa2b00394',
           'syn_parallel_bridge_diagonal_endpoints_and_hollow_solid_rectangles_006f6e875392'],
 'arc2': ['456873bc',
          'a04b2602',
          '42f83767',
          '7acdf6d3',
          'bf89d739',
          '845d6e51',
          '6cbe9eb8',
          'e2092e0c',
          '1e81d6f9',
          'e41c6fd3',
          '332202d5',
          '58e15b12',
          '5a5a2103',
          '1acc24af',
          '522fdd07',
          '93c31fbe',
          'd4c90558',
          '9841fdad',
          '652646ff',
          'df8cc377'],
 'nvarc': ['nv2_nvarc_training_0048_826163',
           'nv2_re_arc_eval_0053_428639',
           'nv2_code_offspring_0051_931136',
           'nv2_arc_one_point_five_0040_075196',
           'nv2_arc_one_point_five_0047_199394',
           'nv2_re_arc_eval_0010_598732',
           'nv2_arc_one_point_five_0019_166358',
           'nv2_symbolic_offspring_0024_391718',
           'nv2_re_arc_eval_0014_813299',
           'nv2_nvarc_training_0019_371525',
           'nv2_nvarc_training_0013_127522',
           'nv2_arc_one_point_five_0049_562321',
           'nv2_nvarc_full_0000_813664',
           'nv2_nvarc_training_0002_941425',
           'nv2_re_arc_eval_0045_987659',
           'nv2_re_arc_eval_0016_092906',
           'nv2_nvarc_full_0032_461930',
           'nv2_arc_one_point_five_0016_896419',
           'nv2_nvarc_training_0031_946634',
           'nv2_symbolic_offspring_0050_274393']}
LEDGER = {'forge': {'syn_periodic_repair_0089febc0091': {'rule': 'periodic repair',
                                                'status': 'clear',
                                                'note': 'No simple competing rule with a different '
                                                        'test answer found; uniqueness is not '
                                                        'proved.'},
           'syn_rotate_grid_90_clockwise_011c7c5ef374': {'rule': 'rotate grid 90 clockwise',
                                                         'status': 'clear',
                                                         'note': 'No simple competing rule with a '
                                                                 'different test answer found; '
                                                                 'uniqueness is not proved.'},
           'syn_mark_odd_rectangle_centers_0014587f2bd5': {'rule': 'mark odd rectangle centers',
                                                           'status': 'clear',
                                                           'note': 'No simple competing rule with '
                                                                   'a different test answer found; '
                                                                   'uniqueness is not proved.'},
           'syn_manhattan_connect_endpoints_0077205fce20': {'rule': 'manhattan connect endpoints',
                                                            'status': 'clear',
                                                            'note': 'No simple competing rule with '
                                                                    'a different test answer '
                                                                    'found; uniqueness is not '
                                                                    'proved.'},
           'syn_bridge_diagonal_endpoints_009be369f209': {'rule': 'bridge diagonal endpoints',
                                                          'status': 'clear',
                                                          'note': 'No simple competing rule with a '
                                                                  'different test answer found; '
                                                                  'uniqueness is not proved.'},
           'syn_recolor_unique_largest_02f1ff0a9517': {'rule': 'recolor unique largest',
                                                       'status': 'ambiguous',
                                                       'note': 'Largest object versus '
                                                               'size-seven-only: all four train '
                                                               'maxima equal seven; test maximum '
                                                               'is six.'},
           'syn_block_majority_downsample_01e03079611e': {'rule': 'block majority downsample',
                                                          'status': 'clear',
                                                          'note': 'No simple competing rule with a '
                                                                  'different test answer found; '
                                                                  'uniqueness is not proved.'},
           'syn_reflect_grid_left_right_0027e0d88ed1': {'rule': 'reflect grid left right',
                                                        'status': 'clear',
                                                        'note': 'No simple competing rule with a '
                                                                'different test answer found; '
                                                                'uniqueness is not proved.'},
           'syn_crop_between_corner_markers_006682548980': {'rule': 'crop between corner markers',
                                                            'status': 'clear',
                                                            'note': 'No simple competing rule with '
                                                                    'a different test answer '
                                                                    'found; uniqueness is not '
                                                                    'proved.'},
           'syn_transpose_grid_main_diagonal_0002ec16b5fa': {'rule': 'transpose grid main diagonal',
                                                             'status': 'clear',
                                                             'note': 'No simple competing rule '
                                                                     'with a different test answer '
                                                                     'found; uniqueness is not '
                                                                     'proved.'},
           'syn_connect_aligned_pairs_then_crop_foreground_0046ae8193ed': {'rule': 'connect '
                                                                                   'aligned pairs '
                                                                                   'then crop '
                                                                                   'foreground',
                                                                           'status': 'clear',
                                                                           'note': 'No simple '
                                                                                   'competing rule '
                                                                                   'with a '
                                                                                   'different test '
                                                                                   'answer found; '
                                                                                   'uniqueness is '
                                                                                   'not proved.'},
           'syn_wave5_bridge_diagonal_endpoints_then_gravity_down_007e43e4812f': {'rule': 'wave5 '
                                                                                          'bridge '
                                                                                          'diagonal '
                                                                                          'endpoints '
                                                                                          'then '
                                                                                          'gravity '
                                                                                          'down',
                                                                                  'status': 'clear',
                                                                                  'note': 'No '
                                                                                          'simple '
                                                                                          'competing '
                                                                                          'rule '
                                                                                          'with a '
                                                                                          'different '
                                                                                          'test '
                                                                                          'answer '
                                                                                          'found; '
                                                                                          'uniqueness '
                                                                                          'is not '
                                                                                          'proved.'},
           'syn_recolor_largest_irregular_then_bbox_origin_tape_006804bece3f': {'rule': 'recolor '
                                                                                        'largest '
                                                                                        'irregular '
                                                                                        'then bbox '
                                                                                        'origin '
                                                                                        'tape',
                                                                                'status': 'clear',
                                                                                'note': 'No simple '
                                                                                        'competing '
                                                                                        'rule with '
                                                                                        'a '
                                                                                        'different '
                                                                                        'test '
                                                                                        'answer '
                                                                                        'found; '
                                                                                        'uniqueness '
                                                                                        'is not '
                                                                                        'proved.'},
           'syn_wave4_gravity_up_then_transpose_anti_002b0fc70f48': {'rule': 'wave4 gravity up '
                                                                             'then transpose anti',
                                                                     'status': 'clear',
                                                                     'note': 'No simple competing '
                                                                             'rule with a '
                                                                             'different test '
                                                                             'answer found; '
                                                                             'uniqueness is not '
                                                                             'proved.'},
           'syn_complete_axis_mirror_then_row_run_serpentine_tape_00195c38c131': {'rule': 'complete '
                                                                                          'axis '
                                                                                          'mirror '
                                                                                          'then '
                                                                                          'row run '
                                                                                          'serpentine '
                                                                                          'tape',
                                                                                  'status': 'curriculum_exclude',
                                                                                  'note': 'Description-assisted '
                                                                                          'run-parity '
                                                                                          'serialization; '
                                                                                          'labels '
                                                                                          'exact. '
                                                                                          'This is '
                                                                                          'a '
                                                                                          'curriculum '
                                                                                          'judgment, '
                                                                                          'not a '
                                                                                          'label '
                                                                                          'error.'},
           'syn_wave4_gravity_up_then_gravity_right_014f19149dc8': {'rule': 'wave4 gravity up then '
                                                                            'gravity right',
                                                                    'status': 'clear',
                                                                    'note': 'No simple competing '
                                                                            'rule with a different '
                                                                            'test answer found; '
                                                                            'uniqueness is not '
                                                                            'proved.'},
           'syn_mirror_axis_then_row_run_serpentine_tape_0157fd5a9e12': {'rule': 'mirror axis then '
                                                                                 'row run '
                                                                                 'serpentine tape',
                                                                         'status': 'curriculum_exclude',
                                                                         'note': 'Description-assisted '
                                                                                 'run-parity '
                                                                                 'serialization; '
                                                                                 'labels exact. '
                                                                                 'This is a '
                                                                                 'curriculum '
                                                                                 'judgment, not a '
                                                                                 'label error.'},
           'syn_wave5_mirror_axis_then_gravity_up_00ef361b31a2': {'rule': 'wave5 mirror axis then '
                                                                          'gravity up',
                                                                  'status': 'clear',
                                                                  'note': 'No simple competing '
                                                                          'rule with a different '
                                                                          'test answer found; '
                                                                          'uniqueness is not '
                                                                          'proved.'},
           'syn_wave4_gravity_up_then_transpose_main_0171fbccfab9': {'rule': 'wave4 gravity up '
                                                                             'then transpose main',
                                                                     'status': 'clear',
                                                                     'note': 'No simple competing '
                                                                             'rule with a '
                                                                             'different test '
                                                                             'answer found; '
                                                                             'uniqueness is not '
                                                                             'proved.'},
           'syn_bridge_diagonal_endpoints_then_empty_line_packed_tape_00a650f9ec2b': {'rule': 'bridge '
                                                                                              'diagonal '
                                                                                              'endpoints '
                                                                                              'then '
                                                                                              'empty '
                                                                                              'line '
                                                                                              'packed '
                                                                                              'tape',
                                                                                      'status': 'clear',
                                                                                      'note': 'No '
                                                                                              'simple '
                                                                                              'competing '
                                                                                              'rule '
                                                                                              'with '
                                                                                              'a '
                                                                                              'different '
                                                                                              'test '
                                                                                              'answer '
                                                                                              'found; '
                                                                                              'uniqueness '
                                                                                              'is '
                                                                                              'not '
                                                                                              'proved.'},
           'syn_conditional_mirror_axis_or_connect_cued_manhattan_00291d13f06b': {'rule': 'conditional '
                                                                                          'mirror '
                                                                                          'axis or '
                                                                                          'connect '
                                                                                          'cued '
                                                                                          'manhattan',
                                                                                  'status': 'clear',
                                                                                  'note': 'No '
                                                                                          'simple '
                                                                                          'competing '
                                                                                          'rule '
                                                                                          'with a '
                                                                                          'different '
                                                                                          'test '
                                                                                          'answer '
                                                                                          'found; '
                                                                                          'uniqueness '
                                                                                          'is not '
                                                                                          'proved.'},
           'syn_conditional_mirror_axis_or_hollow_solid_rectangles_00a52dee4dd0': {'rule': 'conditional '
                                                                                           'mirror '
                                                                                           'axis '
                                                                                           'or '
                                                                                           'hollow '
                                                                                           'solid '
                                                                                           'rectangles',
                                                                                   'status': 'clear',
                                                                                   'note': 'No '
                                                                                           'simple '
                                                                                           'competing '
                                                                                           'rule '
                                                                                           'with a '
                                                                                           'different '
                                                                                           'test '
                                                                                           'answer '
                                                                                           'found; '
                                                                                           'uniqueness '
                                                                                           'is not '
                                                                                           'proved.'},
           'syn_conditional_mirror_axis_or_complete_quarter_turn_orbit_017b5e10e4cc': {'rule': 'conditional '
                                                                                               'mirror '
                                                                                               'axis '
                                                                                               'or '
                                                                                               'complete '
                                                                                               'quarter '
                                                                                               'turn '
                                                                                               'orbit',
                                                                                       'status': 'ambiguous',
                                                                                       'note': 'Quarter-turn '
                                                                                               'orbit '
                                                                                               'versus '
                                                                                               'all '
                                                                                               'eight '
                                                                                               'square '
                                                                                               'symmetries: '
                                                                                               'the '
                                                                                               'only '
                                                                                               'orbit '
                                                                                               'demonstration '
                                                                                               'is '
                                                                                               'reflection-symmetric.'},
           'syn_conditional_repair_damaged_frame_or_draw_nested_frames_by_count_011d7aa713f8': {'rule': 'conditional '
                                                                                                        'repair '
                                                                                                        'damaged '
                                                                                                        'frame '
                                                                                                        'or '
                                                                                                        'draw '
                                                                                                        'nested '
                                                                                                        'frames '
                                                                                                        'by '
                                                                                                        'count',
                                                                                                'status': 'clear',
                                                                                                'note': 'No '
                                                                                                        'simple '
                                                                                                        'competing '
                                                                                                        'rule '
                                                                                                        'with '
                                                                                                        'a '
                                                                                                        'different '
                                                                                                        'test '
                                                                                                        'answer '
                                                                                                        'found; '
                                                                                                        'uniqueness '
                                                                                                        'is '
                                                                                                        'not '
                                                                                                        'proved.'},
           'syn_conditional_highlight_rectangle_interiors_or_mark_unique_smallest_object_000fb106e59f': {'rule': 'conditional '
                                                                                                                 'highlight '
                                                                                                                 'rectangle '
                                                                                                                 'interiors '
                                                                                                                 'or '
                                                                                                                 'mark '
                                                                                                                 'unique '
                                                                                                                 'smallest '
                                                                                                                 'object',
                                                                                                         'status': 'clear',
                                                                                                         'note': 'No '
                                                                                                                 'simple '
                                                                                                                 'competing '
                                                                                                                 'rule '
                                                                                                                 'with '
                                                                                                                 'a '
                                                                                                                 'different '
                                                                                                                 'test '
                                                                                                                 'answer '
                                                                                                                 'found; '
                                                                                                                 'uniqueness '
                                                                                                                 'is '
                                                                                                                 'not '
                                                                                                                 'proved.'},
           'syn_conditional_repair_alternating_pattern_or_sort_histogram_bars_000416f6fe3d': {'rule': 'conditional '
                                                                                                      'repair '
                                                                                                      'alternating '
                                                                                                      'pattern '
                                                                                                      'or '
                                                                                                      'sort '
                                                                                                      'histogram '
                                                                                                      'bars',
                                                                                              'status': 'clear',
                                                                                              'note': 'No '
                                                                                                      'simple '
                                                                                                      'competing '
                                                                                                      'rule '
                                                                                                      'with '
                                                                                                      'a '
                                                                                                      'different '
                                                                                                      'test '
                                                                                                      'answer '
                                                                                                      'found; '
                                                                                                      'uniqueness '
                                                                                                      'is '
                                                                                                      'not '
                                                                                                      'proved.'},
           'syn_conditional_bounding_boxes_or_mark_unique_smallest_object_00486163ca8a': {'rule': 'conditional '
                                                                                                  'bounding '
                                                                                                  'boxes '
                                                                                                  'or '
                                                                                                  'mark '
                                                                                                  'unique '
                                                                                                  'smallest '
                                                                                                  'object',
                                                                                          'status': 'clear',
                                                                                          'note': 'No '
                                                                                                  'simple '
                                                                                                  'competing '
                                                                                                  'rule '
                                                                                                  'with '
                                                                                                  'a '
                                                                                                  'different '
                                                                                                  'test '
                                                                                                  'answer '
                                                                                                  'found; '
                                                                                                  'uniqueness '
                                                                                                  'is '
                                                                                                  'not '
                                                                                                  'proved.'},
           'syn_conditional_fill_holes_or_mirror_axis_002511f89f5f': {'rule': 'conditional fill '
                                                                              'holes or mirror '
                                                                              'axis',
                                                                      'status': 'clear',
                                                                      'note': 'No simple competing '
                                                                              'rule with a '
                                                                              'different test '
                                                                              'answer found; '
                                                                              'uniqueness is not '
                                                                              'proved.'},
           'syn_conditional_connect_pairs_or_reflect_by_marker_side_006216a8b366': {'rule': 'conditional '
                                                                                            'connect '
                                                                                            'pairs '
                                                                                            'or '
                                                                                            'reflect '
                                                                                            'by '
                                                                                            'marker '
                                                                                            'side',
                                                                                    'status': 'clear',
                                                                                    'note': 'No '
                                                                                            'simple '
                                                                                            'competing '
                                                                                            'rule '
                                                                                            'with '
                                                                                            'a '
                                                                                            'different '
                                                                                            'test '
                                                                                            'answer '
                                                                                            'found; '
                                                                                            'uniqueness '
                                                                                            'is '
                                                                                            'not '
                                                                                            'proved.'},
           'syn_conditional_keep_unique_size_or_repair_alternating_pattern_008f722058f4': {'rule': 'conditional '
                                                                                                   'keep '
                                                                                                   'unique '
                                                                                                   'size '
                                                                                                   'or '
                                                                                                   'repair '
                                                                                                   'alternating '
                                                                                                   'pattern',
                                                                                           'status': 'clear',
                                                                                           'note': 'No '
                                                                                                   'simple '
                                                                                                   'competing '
                                                                                                   'rule '
                                                                                                   'with '
                                                                                                   'a '
                                                                                                   'different '
                                                                                                   'test '
                                                                                                   'answer '
                                                                                                   'found; '
                                                                                                   'uniqueness '
                                                                                                   'is '
                                                                                                   'not '
                                                                                                   'proved.'},
           'syn_parallel_mirror_axis_and_reflect_by_marker_side_002a2419e492': {'rule': 'parallel '
                                                                                        'mirror '
                                                                                        'axis and '
                                                                                        'reflect '
                                                                                        'by marker '
                                                                                        'side',
                                                                                'status': 'clear',
                                                                                'note': 'No simple '
                                                                                        'competing '
                                                                                        'rule with '
                                                                                        'a '
                                                                                        'different '
                                                                                        'test '
                                                                                        'answer '
                                                                                        'found; '
                                                                                        'uniqueness '
                                                                                        'is not '
                                                                                        'proved.'},
           'syn_parallel_repair_alternating_pattern_and_translate_by_arrow_016f893ff8da': {'rule': 'parallel '
                                                                                                   'repair '
                                                                                                   'alternating '
                                                                                                   'pattern '
                                                                                                   'and '
                                                                                                   'translate '
                                                                                                   'by '
                                                                                                   'arrow',
                                                                                           'status': 'clear',
                                                                                           'note': 'No '
                                                                                                   'simple '
                                                                                                   'competing '
                                                                                                   'rule '
                                                                                                   'with '
                                                                                                   'a '
                                                                                                   'different '
                                                                                                   'test '
                                                                                                   'answer '
                                                                                                   'found; '
                                                                                                   'uniqueness '
                                                                                                   'is '
                                                                                                   'not '
                                                                                                   'proved.'},
           'syn_parallel_fill_holes_and_mark_rectangle_centers_00e735154e2c': {'rule': 'parallel '
                                                                                       'fill holes '
                                                                                       'and mark '
                                                                                       'rectangle '
                                                                                       'centers',
                                                                               'status': 'clear',
                                                                               'note': 'No simple '
                                                                                       'competing '
                                                                                       'rule with '
                                                                                       'a '
                                                                                       'different '
                                                                                       'test '
                                                                                       'answer '
                                                                                       'found; '
                                                                                       'uniqueness '
                                                                                       'is not '
                                                                                       'proved.'},
           'syn_parallel_fill_holes_and_recolor_largest_irregular_004ffd13428d': {'rule': 'parallel '
                                                                                          'fill '
                                                                                          'holes '
                                                                                          'and '
                                                                                          'recolor '
                                                                                          'largest '
                                                                                          'irregular',
                                                                                  'status': 'clear',
                                                                                  'note': 'No '
                                                                                          'simple '
                                                                                          'competing '
                                                                                          'rule '
                                                                                          'with a '
                                                                                          'different '
                                                                                          'test '
                                                                                          'answer '
                                                                                          'found; '
                                                                                          'uniqueness '
                                                                                          'is not '
                                                                                          'proved.'},
           'syn_parallel_reflect_by_marker_side_and_connect_aligned_pairs_023e18059cb8': {'rule': 'parallel '
                                                                                                  'reflect '
                                                                                                  'by '
                                                                                                  'marker '
                                                                                                  'side '
                                                                                                  'and '
                                                                                                  'connect '
                                                                                                  'aligned '
                                                                                                  'pairs',
                                                                                          'status': 'clear',
                                                                                          'note': 'No '
                                                                                                  'simple '
                                                                                                  'competing '
                                                                                                  'rule '
                                                                                                  'with '
                                                                                                  'a '
                                                                                                  'different '
                                                                                                  'test '
                                                                                                  'answer '
                                                                                                  'found; '
                                                                                                  'uniqueness '
                                                                                                  'is '
                                                                                                  'not '
                                                                                                  'proved.'},
           'syn_parallel_extend_directed_rays_and_draw_nested_frames_by_count_00f9bbe4ac12': {'rule': 'parallel '
                                                                                                      'extend '
                                                                                                      'directed '
                                                                                                      'rays '
                                                                                                      'and '
                                                                                                      'draw '
                                                                                                      'nested '
                                                                                                      'frames '
                                                                                                      'by '
                                                                                                      'count',
                                                                                              'status': 'ambiguous',
                                                                                              'note': 'Count-controlled '
                                                                                                      'frames '
                                                                                                      'versus '
                                                                                                      'fixed '
                                                                                                      'two '
                                                                                                      'frames: '
                                                                                                      'all '
                                                                                                      'four '
                                                                                                      'train '
                                                                                                      'counts '
                                                                                                      'are '
                                                                                                      'two, '
                                                                                                      'test '
                                                                                                      'count '
                                                                                                      'is '
                                                                                                      'one.'},
           'syn_parallel_bridge_diagonal_endpoints_and_draw_nested_frames_by_count_000a73f3b962': {'rule': 'parallel '
                                                                                                           'bridge '
                                                                                                           'diagonal '
                                                                                                           'endpoints '
                                                                                                           'and '
                                                                                                           'draw '
                                                                                                           'nested '
                                                                                                           'frames '
                                                                                                           'by '
                                                                                                           'count',
                                                                                                   'status': 'clear',
                                                                                                   'note': 'No '
                                                                                                           'simple '
                                                                                                           'competing '
                                                                                                           'rule '
                                                                                                           'with '
                                                                                                           'a '
                                                                                                           'different '
                                                                                                           'test '
                                                                                                           'answer '
                                                                                                           'found; '
                                                                                                           'uniqueness '
                                                                                                           'is '
                                                                                                           'not '
                                                                                                           'proved.'},
           'syn_parallel_outline_rectangles_and_hollow_solid_rectangles_00fc08923550': {'rule': 'parallel '
                                                                                                'outline '
                                                                                                'rectangles '
                                                                                                'and '
                                                                                                'hollow '
                                                                                                'solid '
                                                                                                'rectangles',
                                                                                        'status': 'clear',
                                                                                        'note': 'No '
                                                                                                'simple '
                                                                                                'competing '
                                                                                                'rule '
                                                                                                'with '
                                                                                                'a '
                                                                                                'different '
                                                                                                'test '
                                                                                                'answer '
                                                                                                'found; '
                                                                                                'uniqueness '
                                                                                                'is '
                                                                                                'not '
                                                                                                'proved.'},
           'syn_parallel_bridge_diagonal_endpoints_and_connect_cued_manhattan_001fa2b00394': {'rule': 'parallel '
                                                                                                      'bridge '
                                                                                                      'diagonal '
                                                                                                      'endpoints '
                                                                                                      'and '
                                                                                                      'connect '
                                                                                                      'cued '
                                                                                                      'manhattan',
                                                                                              'status': 'clear',
                                                                                              'note': 'No '
                                                                                                      'simple '
                                                                                                      'competing '
                                                                                                      'rule '
                                                                                                      'with '
                                                                                                      'a '
                                                                                                      'different '
                                                                                                      'test '
                                                                                                      'answer '
                                                                                                      'found; '
                                                                                                      'uniqueness '
                                                                                                      'is '
                                                                                                      'not '
                                                                                                      'proved.'},
           'syn_parallel_bridge_diagonal_endpoints_and_hollow_solid_rectangles_006f6e875392': {'rule': 'parallel '
                                                                                                       'bridge '
                                                                                                       'diagonal '
                                                                                                       'endpoints '
                                                                                                       'and '
                                                                                                       'hollow '
                                                                                                       'solid '
                                                                                                       'rectangles',
                                                                                               'status': 'clear',
                                                                                               'note': 'No '
                                                                                                       'simple '
                                                                                                       'competing '
                                                                                                       'rule '
                                                                                                       'with '
                                                                                                       'a '
                                                                                                       'different '
                                                                                                       'test '
                                                                                                       'answer '
                                                                                                       'found; '
                                                                                                       'uniqueness '
                                                                                                       'is '
                                                                                                       'not '
                                                                                                       'proved.'}},
 'arc2': {'456873bc': {'rule': 'Restore self-similar red tiles and mark each macro tile coordinate '
                               'cyan.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          'a04b2602': {'rule': 'Surround red points lying in green rectangles with blue; preserve '
                               'target points.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '42f83767': {'rule': 'Expand a color grid using the ordered gray-shape legend.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '7acdf6d3': {'rule': 'Move loose dots into the open vessel with exactly matching '
                               'capacity.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          'bf89d739': {'rule': 'Join the aligned red pair; connect other red points by '
                               'perpendicular branches.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '845d6e51': {'rule': 'Match green silhouettes to the colored legend under '
                               'rotations/reflections.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '6cbe9eb8': {'rule': 'Remove periodic noise; nest actual rectangles bottom-left, '
                               'descending size.',
                       'status': 'clear',
                       'note': 'Initial held prediction failed because filled interior dimensions '
                               'were discarded; corrected geometric nesting fits all pairs. '
                               'Post-check implementation correction.'},
          'e2092e0c': {'rule': 'Frame translated exact copies of the top-left exemplar.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '1e81d6f9': {'rule': 'Remove outside occurrences of the exemplar color.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          'e41c6fd3': {'rule': 'Align object tops to the cyan reference.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '332202d5': {'rule': 'Fill rows by nearest colored stripe, with blue equidistant '
                               'boundaries.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '58e15b12': {'rule': 'Extend paired vertical bars outward; overlaps become magenta.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '5a5a2103': {'rule': 'Broadcast the unique non-key tile, recolored by the first-column '
                               'keys.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '1acc24af': {'rule': 'Blue contour controls gray-object selection; exact criterion '
                               'unresolved.',
                       'status': 'unresolved',
                       'note': 'Selection rule not established; no label-error claim.'},
          '522fdd07': {'rule': 'Shrink each square by one layer; a singleton wraps to a '
                               'nine-square.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '93c31fbe': {'rule': 'Complete frame contents only across currently unoccupied symmetry '
                               'halves.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          'd4c90558': {'rule': 'Count gray cells inside each frame; emit sorted horizontal bars.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '9841fdad': {'rule': 'Stretch bars between panels while preserving small objects and '
                               'edge offsets.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          '652646ff': {'rule': 'Reconstruct occluded circles and stack in occlusion order.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'},
          'df8cc377': {'rule': 'Match dot counts to checkerboard capacity inside frames.',
                       'status': 'clear',
                       'note': 'No simple competing rule with a different test answer found; '
                               'uniqueness is not proved.'}},
 'nvarc': {'nv2_nvarc_training_0048_826163': {'rule': 'Select empty frames and solid rectangles; '
                                                      'exact packing/edge-stripe order unresolved.',
                                              'status': 'unresolved',
                                              'note': 'Exact packing not established; no '
                                                      'label-error claim.'},
           'nv2_re_arc_eval_0053_428639': {'rule': 'Project objects to a wall and pack the '
                                                   'far-side profile against the edge.',
                                           'status': 'clear',
                                           'note': 'No simple competing rule with a different test '
                                                   'answer found; uniqueness is not proved.'},
           'nv2_code_offspring_0051_931136': {'rule': 'Extract the large noisy object; asymmetric '
                                                      'crop margins unresolved.',
                                              'status': 'unresolved',
                                              'note': 'Largest-object crop hypothesis misses train '
                                                      '1 bottom margin and the test; label not '
                                                      'validated.'},
           'nv2_arc_one_point_five_0040_075196': {'rule': 'Count monochrome four-connected '
                                                          'components; centered width-two '
                                                          'histogram.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'},
           'nv2_arc_one_point_five_0047_199394': {'rule': 'Count monochrome four-connected '
                                                          'components; centered width-two '
                                                          'histogram.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'},
           'nv2_re_arc_eval_0010_598732': {'rule': 'Place bottom-aligned rectangles in a '
                                                   'descending diagonal chain, preserving colors.',
                                           'status': 'label_concern',
                                           'note': 'All six demonstrations support rectangle '
                                                   'chaining. Test input has 133 orange cells; '
                                                   'stored output has none, 197 background cells '
                                                   'and one green cell. Majority background '
                                                   'confusion suspected, not proven from generator '
                                                   'code.'},
           'nv2_arc_one_point_five_0019_166358': {'rule': 'Count monochrome four-connected '
                                                          'components; centered width-two '
                                                          'histogram.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'},
           'nv2_symbolic_offspring_0024_391718': {'rule': 'Overlay two masks using palette panels '
                                                          'and a fixed geometric background.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'},
           'nv2_re_arc_eval_0014_813299': {'rule': 'Small glyph shape chooses the recoloring of '
                                                   'the large object; erase glyph.',
                                           'status': 'clear',
                                           'note': 'No simple competing rule with a different test '
                                                   'answer found; uniqueness is not proved.'},
           'nv2_nvarc_training_0019_371525': {'rule': 'Width-to-bitmap lookup fits demonstrations; '
                                                      'generating visual relation unresolved.',
                                              'status': 'unresolved',
                                              'note': 'Width 11 repeats exactly at test; memorized '
                                                      'width-to-bitmap relation predicts it, but '
                                                      'does not explain the representation.'},
           'nv2_nvarc_training_0013_127522': {'rule': 'Corner colors choose diagonal X, nested '
                                                      'rectangle, or central cross.',
                                              'status': 'clear',
                                              'note': 'No simple competing rule with a different '
                                                      'test answer found; uniqueness is not '
                                                      'proved.'},
           'nv2_arc_one_point_five_0049_562321': {'rule': 'Count monochrome four-connected '
                                                          'components; centered width-two '
                                                          'histogram.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'},
           'nv2_nvarc_full_0000_813664': {'rule': 'Green markers select red panel columns; blue '
                                                  'marker selects a full red row.',
                                          'status': 'clear',
                                          'note': 'No simple competing rule with a different test '
                                                  'answer found; uniqueness is not proved.'},
           'nv2_nvarc_training_0002_941425': {'rule': 'Split perimeter quadrants and recolor inner '
                                                      'rings by input color; unseen test key.',
                                              'status': 'ambiguous',
                                              'note': 'Training keys are 3 and 6 only; test key 2 '
                                                      'has unobserved ring/core mapping. Stored '
                                                      'output selects 4 and 1 without a visible '
                                                      'key.'},
           'nv2_re_arc_eval_0045_987659': {'rule': 'Project objects to a wall and pack far-side '
                                                   'profile; fill cavities closed by extrusion.',
                                           'status': 'clear',
                                           'note': 'One apparent training discrepancy resolved by '
                                                   'filling cavities closed by projection; matches '
                                                   'all train and test pairs.'},
           'nv2_re_arc_eval_0016_092906': {'rule': 'Small glyph shape chooses the recoloring of '
                                                   'the large object; erase glyph.',
                                           'status': 'clear',
                                           'note': 'No simple competing rule with a different test '
                                                   'answer found; uniqueness is not proved.'},
           'nv2_nvarc_full_0032_461930': {'rule': 'Green/blue panels and colored markers induce '
                                                  'red projections; wall motion unresolved.',
                                          'status': 'unresolved',
                                          'note': 'Exact wall and marker semantics not '
                                                  'established; no label-error claim.'},
           'nv2_arc_one_point_five_0016_896419': {'rule': 'Count monochrome four-connected '
                                                          'components; centered width-two '
                                                          'histogram.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'},
           'nv2_nvarc_training_0031_946634': {'rule': 'Fill frame interior red, preserve cyan; '
                                                      'mark an interior step toward uniquely '
                                                      'closest edge.',
                                              'status': 'clear',
                                              'note': 'No simple competing rule with a different '
                                                      'test answer found; uniqueness is not '
                                                      'proved.'},
           'nv2_symbolic_offspring_0050_274393': {'rule': 'Erase gray frames; retain holes, '
                                                          'largest orange and others magenta.',
                                                  'status': 'clear',
                                                  'note': 'No simple competing rule with a '
                                                          'different test answer found; uniqueness '
                                                          'is not proved.'}}}
INITIAL_FROZEN = {'forge': {'syn_periodic_repair_0089febc0091': {'train': [True, True, True, True],
                                                'test_exact': [True],
                                                'prediction_sha256': 'bbfb1b32ab6686698632f775ecf91f005f61aa5cafe3166012330821d9f897e6'},
           'syn_rotate_grid_90_clockwise_011c7c5ef374': {'train': [True, True, True, True],
                                                         'test_exact': [True],
                                                         'prediction_sha256': '8bfdc7720d9b0b28496e62883148f4b06f126dca2f665de092e660700cabd49f'},
           'syn_mark_odd_rectangle_centers_0014587f2bd5': {'train': [True, True, True, True],
                                                           'test_exact': [True],
                                                           'prediction_sha256': 'c0b4710853a3e703b4f80b8ddba06ce2a2e9992e7e0c3783d51a6906c424caae'},
           'syn_manhattan_connect_endpoints_0077205fce20': {'train': [True, True, True, True],
                                                            'test_exact': [True],
                                                            'prediction_sha256': '25bdb22b77879ba0d39936c2e131ca3d8a50f0aad2e1073966d8baa21cebdc55'},
           'syn_bridge_diagonal_endpoints_009be369f209': {'train': [True, True, True, True],
                                                          'test_exact': [True],
                                                          'prediction_sha256': '3ba809865685e483d4e811dca5ddec7ff9b9ed030a11e69406d24072fa647620'},
           'syn_recolor_unique_largest_02f1ff0a9517': {'train': [True, True, True, True],
                                                       'test_exact': [True],
                                                       'prediction_sha256': '9117460014ee573fd7466084e9039be774f27f05295ef0afe86ceaa61b32ca57'},
           'syn_block_majority_downsample_01e03079611e': {'train': [True, True, True, True],
                                                          'test_exact': [True],
                                                          'prediction_sha256': 'a0ae30e725ea0c620715e504071dae099da321779fb790637cab5ad7e0e8ac13'},
           'syn_reflect_grid_left_right_0027e0d88ed1': {'train': [True, True, True, True],
                                                        'test_exact': [True],
                                                        'prediction_sha256': '4fac500f5714bfc4473aab99b45840581f627860f872089fca8e20f84da04b7c'},
           'syn_crop_between_corner_markers_006682548980': {'train': [True, True, True, True],
                                                            'test_exact': [True],
                                                            'prediction_sha256': '2f23cd02d0e3ac337ce29d347284eff4ab07c81dd3fa9557e85fb178d3bf974a'},
           'syn_transpose_grid_main_diagonal_0002ec16b5fa': {'train': [True, True, True, True],
                                                             'test_exact': [True],
                                                             'prediction_sha256': 'd0c850a0eb93fedf6aa9cdeb15a914e0e364ba87bbae476d7181cebc365ab57a'},
           'syn_connect_aligned_pairs_then_crop_foreground_0046ae8193ed': {'train': [True,
                                                                                     True,
                                                                                     True,
                                                                                     True],
                                                                           'test_exact': [True],
                                                                           'prediction_sha256': 'aa142c032b261b03f05fae411222848061d1a837ea8b8161b1ad18ef3c0eb73e'},
           'syn_wave5_bridge_diagonal_endpoints_then_gravity_down_007e43e4812f': {'train': [True,
                                                                                            True,
                                                                                            True,
                                                                                            True],
                                                                                  'test_exact': [True],
                                                                                  'prediction_sha256': '39c7ceff135fd99bfadec89d9ad2df246cb9ce1f07cb1b427a0346e0c3bf9b0d'},
           'syn_recolor_largest_irregular_then_bbox_origin_tape_006804bece3f': {'train': [True,
                                                                                          True,
                                                                                          True,
                                                                                          True],
                                                                                'test_exact': [True],
                                                                                'prediction_sha256': '41ee7b4bb6dbf0a641a05958268cb313f68e528a72de9b84838d07404db1cde4'},
           'syn_wave4_gravity_up_then_transpose_anti_002b0fc70f48': {'train': [True,
                                                                               True,
                                                                               True,
                                                                               True],
                                                                     'test_exact': [True],
                                                                     'prediction_sha256': '603f36dfaeb47ba9f5389dbf206903b353949acdbee9c63f56ebaa789367e63a'},
           'syn_complete_axis_mirror_then_row_run_serpentine_tape_00195c38c131': {'train': [True,
                                                                                            True,
                                                                                            True,
                                                                                            True],
                                                                                  'test_exact': [True],
                                                                                  'prediction_sha256': '5f45e0f8ac2d106eba9088d793cebdd5c1955afb85c563a6bdb90e8ed777dede'},
           'syn_wave4_gravity_up_then_gravity_right_014f19149dc8': {'train': [True,
                                                                              True,
                                                                              True,
                                                                              True],
                                                                    'test_exact': [True],
                                                                    'prediction_sha256': '74605dc3a137772aad5925a9f714a5e049875bedae1c26ecb4713be8e107c694'},
           'syn_mirror_axis_then_row_run_serpentine_tape_0157fd5a9e12': {'train': [True,
                                                                                   True,
                                                                                   True,
                                                                                   True],
                                                                         'test_exact': [True],
                                                                         'prediction_sha256': '812ea063cb8cd7d81ab2365e21ce400743b4061cbec5f8ebd99bc6744a9c1d18'},
           'syn_wave5_mirror_axis_then_gravity_up_00ef361b31a2': {'train': [True, True, True, True],
                                                                  'test_exact': [True],
                                                                  'prediction_sha256': '56a448c41c8ec136c6b780d57753947d9e03deaca4741aafea55ced955d1241a'},
           'syn_wave4_gravity_up_then_transpose_main_0171fbccfab9': {'train': [True,
                                                                               True,
                                                                               True,
                                                                               True],
                                                                     'test_exact': [True],
                                                                     'prediction_sha256': '32a684518afbd4c8fb7610de597b8d9ce77897972d6e96d95cf6ebe95b6dc795'},
           'syn_bridge_diagonal_endpoints_then_empty_line_packed_tape_00a650f9ec2b': {'train': [True,
                                                                                                True,
                                                                                                True,
                                                                                                True],
                                                                                      'test_exact': [True],
                                                                                      'prediction_sha256': '6068bbe725b9c550419063ec4846376db646ac8ea53a5110a2b2286080849d7f'},
           'syn_conditional_mirror_axis_or_connect_cued_manhattan_00291d13f06b': {'train': [True,
                                                                                            True,
                                                                                            True,
                                                                                            True],
                                                                                  'test_exact': [True],
                                                                                  'prediction_sha256': '15e845b53165242012e2c3bd8f6fd8736543ff3226bb0aeea73720a025663f51'},
           'syn_conditional_mirror_axis_or_hollow_solid_rectangles_00a52dee4dd0': {'train': [True,
                                                                                             True,
                                                                                             True,
                                                                                             True],
                                                                                   'test_exact': [True],
                                                                                   'prediction_sha256': '822ea00ceaf1d1ce1731e379cc377e33af9d1247d77eb960128bd216c2f95a24'},
           'syn_conditional_mirror_axis_or_complete_quarter_turn_orbit_017b5e10e4cc': {'train': [True,
                                                                                                 True,
                                                                                                 True,
                                                                                                 True],
                                                                                       'test_exact': [True],
                                                                                       'prediction_sha256': '41b03f4dc63911292038239e87bc3bf98651edbac2acbddd66d565e367bfc48e'},
           'syn_conditional_repair_damaged_frame_or_draw_nested_frames_by_count_011d7aa713f8': {'train': [True,
                                                                                                          True,
                                                                                                          True,
                                                                                                          True],
                                                                                                'test_exact': [True],
                                                                                                'prediction_sha256': '96a7afb965a7ba05866fdad97fd130c6602e0df84bd3fb3c6ea84b3c2b2d5c12'},
           'syn_conditional_highlight_rectangle_interiors_or_mark_unique_smallest_object_000fb106e59f': {'train': [True,
                                                                                                                   True,
                                                                                                                   True,
                                                                                                                   True],
                                                                                                         'test_exact': [True],
                                                                                                         'prediction_sha256': '78f29e4407f335f699e8e5a7af5f6876c73a750bd2691decc86b83a4ae4ccc29'},
           'syn_conditional_repair_alternating_pattern_or_sort_histogram_bars_000416f6fe3d': {'train': [True,
                                                                                                        True,
                                                                                                        True,
                                                                                                        True],
                                                                                              'test_exact': [True],
                                                                                              'prediction_sha256': 'b499c850492c52b16e6f6ab6b5f9448c3437c276c698cfe6755bdcfb2c0807c6'},
           'syn_conditional_bounding_boxes_or_mark_unique_smallest_object_00486163ca8a': {'train': [True,
                                                                                                    True,
                                                                                                    True,
                                                                                                    True],
                                                                                          'test_exact': [True],
                                                                                          'prediction_sha256': 'b309ea4d86365b95bffdd65c3103156a507eb8361d38c01ee0f19251939a712f'},
           'syn_conditional_fill_holes_or_mirror_axis_002511f89f5f': {'train': [True,
                                                                                True,
                                                                                True,
                                                                                True],
                                                                      'test_exact': [True],
                                                                      'prediction_sha256': '49e31f22726ec42a23136b607afc11c22232366812645bdf7d69cd8b716ce6f5'},
           'syn_conditional_connect_pairs_or_reflect_by_marker_side_006216a8b366': {'train': [True,
                                                                                              True,
                                                                                              True,
                                                                                              True],
                                                                                    'test_exact': [True],
                                                                                    'prediction_sha256': 'b00c1f0a81cbdef9fb0833baa3c9d2a8f0250dc03e66113a6f279ca43034e92d'},
           'syn_conditional_keep_unique_size_or_repair_alternating_pattern_008f722058f4': {'train': [True,
                                                                                                     True,
                                                                                                     True,
                                                                                                     True],
                                                                                           'test_exact': [True],
                                                                                           'prediction_sha256': '873d07f593ae742fe697c45ad0b66a57f3fac971f8e7a22e64533120ff29f1d9'},
           'syn_parallel_mirror_axis_and_reflect_by_marker_side_002a2419e492': {'train': [True,
                                                                                          True,
                                                                                          True,
                                                                                          True],
                                                                                'test_exact': [True],
                                                                                'prediction_sha256': '5114c3ef8bab4cf8b7093bd80615d44f0d8dffc10a611f5f012cc6a8461cb4ca'},
           'syn_parallel_repair_alternating_pattern_and_translate_by_arrow_016f893ff8da': {'train': [True,
                                                                                                     True,
                                                                                                     True,
                                                                                                     True],
                                                                                           'test_exact': [True],
                                                                                           'prediction_sha256': '85e06078bd066ae19d82bbe064db9e17d6e67da2c0f9ce1541e0b99944788e19'},
           'syn_parallel_fill_holes_and_mark_rectangle_centers_00e735154e2c': {'train': [True,
                                                                                         True,
                                                                                         True,
                                                                                         True],
                                                                               'test_exact': [True],
                                                                               'prediction_sha256': '16b18ddb933f074a2ba5caa6cb70e890460f8f4896dc289bf3e20741bd586e5c'},
           'syn_parallel_fill_holes_and_recolor_largest_irregular_004ffd13428d': {'train': [True,
                                                                                            True,
                                                                                            True,
                                                                                            True],
                                                                                  'test_exact': [True],
                                                                                  'prediction_sha256': '897f29a68854d4646a9215eb0ce45eba3a5da96da70433ef58bc600b83d45082'},
           'syn_parallel_reflect_by_marker_side_and_connect_aligned_pairs_023e18059cb8': {'train': [True,
                                                                                                    True,
                                                                                                    True,
                                                                                                    True],
                                                                                          'test_exact': [True],
                                                                                          'prediction_sha256': '881068caf13edf80bbc724870c242d1c9726c294e785993a209e4f52b6dc0723'},
           'syn_parallel_extend_directed_rays_and_draw_nested_frames_by_count_00f9bbe4ac12': {'train': [True,
                                                                                                        True,
                                                                                                        True,
                                                                                                        True],
                                                                                              'test_exact': [True],
                                                                                              'prediction_sha256': 'ed5fcfe4c76e0c8a0f52a5dd77476e2771cef0e418a4fd13582470b910446f41'},
           'syn_parallel_bridge_diagonal_endpoints_and_draw_nested_frames_by_count_000a73f3b962': {'train': [True,
                                                                                                             True,
                                                                                                             True,
                                                                                                             True],
                                                                                                   'test_exact': [True],
                                                                                                   'prediction_sha256': 'b38df7735dd4a2d2ee2e938d4a6bafa61af7814412194a868f23ba0e34749023'},
           'syn_parallel_outline_rectangles_and_hollow_solid_rectangles_00fc08923550': {'train': [True,
                                                                                                  True,
                                                                                                  True,
                                                                                                  True],
                                                                                        'test_exact': [True],
                                                                                        'prediction_sha256': 'fe0c01ea0e7ae751f8967279d0e3a2dc0b04cccea51d6ca8c6811002e9ab3df5'},
           'syn_parallel_bridge_diagonal_endpoints_and_connect_cued_manhattan_001fa2b00394': {'train': [True,
                                                                                                        True,
                                                                                                        True,
                                                                                                        True],
                                                                                              'test_exact': [True],
                                                                                              'prediction_sha256': '32c5f09129f92af0a6d416a24d580201c38e1823386e7856c216aab910fc5680'},
           'syn_parallel_bridge_diagonal_endpoints_and_hollow_solid_rectangles_006f6e875392': {'train': [True,
                                                                                                         True,
                                                                                                         True,
                                                                                                         True],
                                                                                               'test_exact': [True],
                                                                                               'prediction_sha256': 'efb1461825fa7a0930bdf4598f9d054f930f6747b1f27c9257fc84f2c2dd698d'}},
 'arc2': {'456873bc': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '0c0a6ebd900065c10a60bef1867ea1fa9a69e2bb2307923f75440ad4845e678c'},
          'a04b2602': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '8e19a0e1240ff3f783b6115a3f45c19a59c50365b5ce9e4eba664b44e5059615'},
          '42f83767': {'train': [True, True, True],
                       'test_exact': [True, True],
                       'prediction_sha256': '01938653bd5f04748043d38e5260edaaf8b346d1613673df1b7a0374670b65d2'},
          '7acdf6d3': {'train': [True, True],
                       'test_exact': [True],
                       'prediction_sha256': '8ebd828d806fa8d9c776a12461062ebdaee4d46134608a8303a07a173f36b045'},
          'bf89d739': {'train': [True, True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': 'c5d3d4e2731a482cb5181227c7fe4b9a42c0c950c5cd354850fb5521b1966d63'},
          '845d6e51': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '9bf0c2143a7f310328daaa04490cff998af13c9a2b17b806a9afc9d8c72e19ce'},
          'e2092e0c': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '54999e64afbf15f37cf0646e248ef7fce8b6a7f1d072ea2b9839ef0f724d1afe'},
          '1e81d6f9': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '838b61228cfa7fa1331186966cec884d74c55329a3bdd91d0790cd7cc75081c9'},
          'e41c6fd3': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '887d96f0feef2960940da00151144e0b25084627835d236de53274522cd95a69'},
          '6cbe9eb8': {'train': [True, True, True],
                       'test_exact': [False],
                       'prediction_sha256': '462f666c96b02a2df36ef0243aafb267dfa74d87229db2a6b86e63d4c0f45d9d'},
          '332202d5': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': 'c33eea2e279d8a09a774c57fb8d42517fddbfc9d9100496bbc3846bba51f13d4'},
          '58e15b12': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '48c4c683997a05a44c3d782546148e8b9c55e0856142a0ab4e7b9e89d996b09e'},
          '5a5a2103': {'train': [True, True],
                       'test_exact': [True],
                       'prediction_sha256': 'c9805dd001780c1b659ff54ebcdf45bb286db2d51935d3ecb64a7137792e69e5'},
          '522fdd07': {'train': [True, True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': 'fc1d2920cf05ea2e9f09d134f823dd75469a62d179093a49352064ca2b6e67eb'},
          '93c31fbe': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '7d8b91bf60c9f78a2844d6aef61ccb147d8251ff55fa223895a833d007007683'},
          'd4c90558': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '5d35c76a70b3f2fa1967a657b434fa2c4599b06fd805ba6c9ed820f6103ccfee'},
          '9841fdad': {'train': [True, True],
                       'test_exact': [True],
                       'prediction_sha256': '80b4ac2e208d84965a29766a2097c62a5a7dfe3cd9488c84798381ebba345f56'},
          '652646ff': {'train': [True, True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '0d8882460498b56a4382d4bb85287cc6e493a6bd498556ab5ebea83dfa9c562d'},
          'df8cc377': {'train': [True, True, True],
                       'test_exact': [True],
                       'prediction_sha256': '99206add8a01a1c5a18245bc4a0b6ad549fffe353a0be0626e26c39f38694760'}},
 'nvarc': {'nv2_arc_one_point_five_0040_075196': {'train': [True, True, True, True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': '75cdc30aff01331de8d79ea9274de4c00f0c5c15b4611553498c9b6af54db722'},
           'nv2_arc_one_point_five_0047_199394': {'train': [True, True, True, True, True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': 'e3db1eb6b5b2712509de015b73a017398ceeace0dbe9bb51ccc13a9ef4832db0'},
           'nv2_arc_one_point_five_0019_166358': {'train': [True, True, True, True, True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': '6d2c5d6bdfdc2bdf37670dd87f00e9718063eed50d387f2f96bca5bc9857b097'},
           'nv2_arc_one_point_five_0049_562321': {'train': [True, True, True, True, True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': '05ca391133f27a76b138e83ed7b79cb37d0e98c0bb53d3f2af1260ec2d4dcbc6'},
           'nv2_arc_one_point_five_0016_896419': {'train': [True, True, True, True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': '5654f8b34cf39a166b857581f4476ad2ac6e468679a565417913c67213474fdc'},
           'nv2_re_arc_eval_0010_598732': {'train': [True, True, True, True, True, True],
                                           'test_exact': [False],
                                           'prediction_sha256': 'd05e037f75bb8090b93a88bbfd83def1acf12bbd0467ec74ea50a2dcda75ab99'},
           'nv2_code_offspring_0051_931136': {'train': [False, True, True],
                                              'test_exact': [False],
                                              'prediction_sha256': '84550ff4b6d051caa4cce8d526a74ca8b49e73093ae95965d5f6979a7183b6ea'},
           'nv2_re_arc_eval_0014_813299': {'train': [True, True, True, True, True, True],
                                           'test_exact': [True],
                                           'prediction_sha256': 'c2d512e07415f7a6d0248f85b2a980b0813074606a96221bdfb3b89f1082277d'},
           'nv2_re_arc_eval_0016_092906': {'train': [True, True, True, True, True, True],
                                           'test_exact': [True],
                                           'prediction_sha256': 'f5bf968002471530fe2db4da383ddbe3f3c6b675eb762836ae5f8f7a93bce5f6'},
           'nv2_nvarc_training_0013_127522': {'train': [True, True, True, True],
                                              'test_exact': [True],
                                              'prediction_sha256': 'c7f83882e976dfe12a7542468f4d91813e2cb9a816bb534aff3cfc7a6cef1e21'},
           'nv2_nvarc_full_0000_813664': {'train': [True, True, True, True],
                                          'test_exact': [True],
                                          'prediction_sha256': '4a0ddcfc1fa7418ac7311e1a184da087f2e8cf77b2fd7b478f323e706d0bbd98'},
           'nv2_nvarc_training_0002_941425': {'train': [True, True, True, True],
                                              'test_exact': [False],
                                              'prediction_sha256': '1f4f15ac43cac1d28ad46bcff7c477f75d76552804772f0120a7e0bb0edf1f61'},
           'nv2_symbolic_offspring_0050_274393': {'train': [True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': 'bb1dd29b31e1a1a0bcfb79c7dd324f1548a86ea1107441da7ad4b0686b41bb4d'},
           'nv2_symbolic_offspring_0024_391718': {'train': [True, True, True, True],
                                                  'test_exact': [True],
                                                  'prediction_sha256': '434cbaee93e68f3e1891bc8687952e6a5e71e36b31d52afaf5c66a38ed112c14'},
           'nv2_re_arc_eval_0053_428639': {'train': [True, True, True, True, True, True],
                                           'test_exact': [True],
                                           'prediction_sha256': '3842215af0b1a9f3455ad2f1218278cb7b81e91a20b77933cff6bcca365399c9'},
           'nv2_re_arc_eval_0045_987659': {'train': [True, False, True, True, True, True],
                                           'test_exact': [True],
                                           'prediction_sha256': '30ddae25b301bacd8ffa6e6ef0d1d59402c981a0689060c5fab260e55df3ddab'},
           'nv2_nvarc_training_0031_946634': {'train': [True, True, True, True, True],
                                              'test_exact': [True],
                                              'prediction_sha256': '131f4fe74c1d1b91262cff8de3f3e152b86f12e63edb60a1803ef124fa46015c'}}}
EVALUATION_DIRECTLY_INSPECTED = ['135a2760',
 '16b78196',
 '2b83f449',
 'abc82100',
 '269e22fb',
 'b99e7126',
 'de809cff',
 'db695cfb',
 'd8e07eb2',
 'edb79dae',
 'b0039139',
 '4c3d4a41',
 '89565ca0',
 '71e489b6',
 '7ed72f31',
 '58490d8a',
 'f931b4a8']
POPULATION = {'other': 107, 'single': 58, 'sequential': 144, 'conditional': 271, 'parallel': 289}

def mode(a):
    return collections.Counter(a).most_common(1)[0][0]

def bg(g):
    return mode((v for row in g for v in row))

def points(g, color=None):
    return [(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v == (color if color is not None else bg(g))]

def cc(g, color=None, diagonal=False):
    b = bg(g)
    todo = {(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v != b and (color is None or v == color)}
    result = []
    while todo:
        p = min(todo)
        todo.remove(p)
        s = {p}
        q = [p]
        for r, c in q:
            for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) + (((1, 1), (1, -1), (-1, 1), (-1, -1)) if diagonal else ()):
                z = (r + dr, c + dc)
                if z in todo and g[z[0]][z[1]] == g[r][c]:
                    todo.remove(z)
                    s.add(z)
                    q.append(z)
        result.append(s)
    return result

def bbox(s):
    rs, cs = zip(*s)
    return (min(rs), min(cs), max(rs), max(cs))

def periodic(g):
    h, w = (len(g), len(g[0]))
    options = []
    for a in range(1, h // 2 + 1):
        for b in range(1, w // 2 + 1):
            if h % a or w % b:
                continue
            tile = [[mode((g[r][c] for r in range(i, h, a) for c in range(j, w, b))) for j in range(b)] for i in range(a)]
            mismatch = sum((g[r][c] != tile[r % a][c % b] for r in range(h) for c in range(w)))
            options.append((mismatch, a * b, a, b, tile))
    _, _, a, b, tile = min(options)
    return [[tile[r % a][c % b] for c in range(w)] for r in range(h)]

def centers(g, color, new):
    o = copy.deepcopy(g)
    for s in cc(g, color):
        a, b, c, d = bbox(s)
        o[(a + c) // 2][(b + d) // 2] = new
    return o

def paths(g, cols, new, diagonal=False):
    o = copy.deepcopy(g)
    for color in cols:
        pts = points(g, color)
        if len(pts) != 2:
            continue
        (r, c), (rr, dd) = pts
        if diagonal:
            for k in range(1, rr - r):
                o[r + k][c + k * (1 if dd > c else -1)] = new
        else:
            for x in range(min(c, dd), max(c, dd) + 1):
                if o[r][x] == bg(g):
                    o[r][x] = new
            for y in range(r, rr + 1):
                if o[y][dd] == bg(g):
                    o[y][dd] = new
    return o

def recolor(g, new, size=None):
    o = copy.deepcopy(g)
    objs = cc(g)
    s = max(objs, key=len)
    if size is None or len(s) == size:
        for r, c in s:
            o[r][c] = new
    return o

def downsample(g, k):
    return [[mode((g[r + i][c + j] for i in range(k) for j in range(k))) for c in range(0, len(g[0]), k)] for r in range(0, len(g), k)]

def cropmarkers(g, color):
    a, b, c, d = bbox(points(g, color))
    return [row[b + 1:d] for row in g[a + 1:c]]

def cropfg(g):
    b = bg(g)
    s = [(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v != b]
    a, b, c, d = bbox(s)
    return [row[b:d + 1] for row in g[a:c + 1]]

def aligned(g, new):
    o = copy.deepcopy(g)
    b = bg(g)
    for co in set(sum(g, [])) - {b}:
        ps = points(g, co)
        for r, c in ps:
            for rr, dd in ps:
                if r == rr:
                    for x in range(min(c, dd) + 1, max(c, dd)):
                        if o[r][x] == b:
                            o[r][x] = new
                if c == dd:
                    for y in range(min(r, rr) + 1, max(r, rr)):
                        if o[y][c] == b:
                            o[y][c] = new
    return o

def gravity(g, direction, b=None):
    if b is None:
        b = bg(g)
    o = [[b] * len(g[0]) for _ in g]
    if direction in ('up', 'down'):
        for c in range(len(g[0])):
            vals = [row[c] for row in g if row[c] != b]
            start = 0 if direction == 'up' else len(g) - len(vals)
            for i, v in enumerate(vals):
                o[start + i][c] = v
    else:
        for r, row in enumerate(g):
            vals = [v for v in row if v != b]
            start = 0 if direction == 'left' else len(row) - len(vals)
            o[r][start:start + len(vals)] = vals
    return o

def mirror(g, axis, primary, new=None):
    o = copy.deepcopy(g)
    rows = [r for r, row in enumerate(g) if all((v == axis for v in row))]
    cols = [c for c in range(len(g[0])) if all((row[c] == axis for row in g))]
    for r, c in points(g, primary):
        rr, dd = (2 * rows[0] - r, c) if rows else (r, 2 * cols[0] - c)
        if 0 <= rr < len(g) and 0 <= dd < len(g[0]):
            o[rr][dd] = primary if new is None else new
    return o

def origin(g, newbg):
    old = bg(g)
    crop = cropfg(g)
    o = [[newbg] * len(g[0]) for _ in g]
    for r, row in enumerate(crop):
        for c, v in enumerate(row):
            o[r][c] = newbg if v == old else v
    return o

def rowparity(g, oldbg, newbg):
    o = []
    for row in g:
        runs = sum((v != oldbg and (i == 0 or row[i - 1] == oldbg) for i, v in enumerate(row)))
        row = row[::-1] if runs % 2 else row
        o.append([newbg if v == oldbg else v for v in row])
    return o

def repairmasked(g):
    h, w = (len(g), len(g[0]))
    opts = []
    for a in range(1, h // 2 + 1):
        for b in range(1, w // 2 + 1):
            if h % a or w % b:
                continue
            buckets = [[set((g[r][c] for r in range(i, h, a) for c in range(j, w, b))) - {3} for j in range(b)] for i in range(a)]
            if all((len(x) == 1 for row in buckets for x in row)):
                opts.append((a * b, a, b, buckets))
    _, a, b, bs = min(opts)
    return [[next(iter(bs[r % a][c % b])) for c in range(w)] for r in range(h)]

def anti(g):
    return [list(row)[::-1] for row in list(zip(*g))[::-1]]

def rects(g, color, new, kind):
    o = copy.deepcopy(g)
    b = bg(g)
    for s in cc(g, color):
        a, l, z, q = bbox(s)
        for r in range(a, z + 1):
            for c in range(l, q + 1):
                edge = r in (a, z) or c in (l, q)
                if kind == 'bbox':
                    o[r][c] = new if edge else b
                elif kind == 'frame':
                    o[r][c] = color if edge else b
                elif kind == 'hollow' and (not edge):
                    o[r][c] = b
                elif kind == 'fill' and (not edge):
                    o[r][c] = new
    return o

def smallest(g, color, new):
    o = copy.deepcopy(g)
    for r, c in min(cc(g, color), key=len):
        o[r][c] = new
    return o

def keepunique(g, color):
    objs = cc(g, color)
    counts = collections.Counter(map(len, objs))
    o = [[bg(g)] * len(g[0]) for _ in g]
    for s in objs:
        if counts[len(s)] == 1:
            for r, c in s:
                o[r][c] = color
    return o

def checker(g):
    cols = [mode((g[r][c] for r in range(len(g)) for c in range(len(g[0])) if (r + c) % 2 == i)) for i in (0, 1)]
    return [[cols[(r + c) % 2] for c in range(len(g[0]))] for r in range(len(g))]

def hist(g, color):
    o = [[bg(g)] * len(g[0]) for _ in g]
    cs = [c for c in range(len(g[0])) if any((row[c] == color for row in g))]
    heights = sorted((sum((row[c] == color for row in g)) for c in cs))
    for c, n in zip(cs, heights):
        for r in range(len(g) - n, len(g)):
            o[r][c] = color
    return o

def nested(g, color, new, fixed=None):
    h, w = (len(g), len(g[0]))
    n = len(points(g, color)) if fixed is None else fixed
    o = [[bg(g)] * w for _ in g]
    for i in range(n):
        k = 2 * i
        for r in range(k, h - k):
            for c in range(k, w - k):
                if r in (k, h - 1 - k) or c in (k, w - 1 - k):
                    o[r][c] = new
    return o

def orbit(g, center, color, dihedral=False):
    o = copy.deepcopy(g)
    (a, b), = points(g, center)
    for r, c in points(g, color):
        dr, dc = (r - a, c - b)
        for _ in range(4):
            if 0 <= a + dr < len(g) and 0 <= b + dc < len(g[0]):
                o[a + dr][b + dc] = color
            if dihedral and 0 <= a + dc < len(g) and (0 <= b + dr < len(g[0])):
                o[a + dc][b + dr] = color
            dr, dc = (dc, -dr)
    return o

def markedreflect(g, color, marker):
    o = copy.deepcopy(g)
    b = bg(g)
    a, l, z, q = bbox(points(g, color))
    rr, cc0 = points(g, marker)[0]
    for r, c in points(g, color) + points(g, marker):
        o[r][c] = b
    for r, c in points(g, color):
        r1, c1 = (r, l + q - c) if cc0 == 0 else (a + z - r, c)
        o[r1][c1] = color
    return o

def cuedpath(g, color, cue):
    o = copy.deepcopy(g)
    (r, c), (rr, dd) = points(g, color)
    if g[0][1] == cue:
        for x in range(min(c, dd), max(c, dd) + 1):
            if o[r][x] == bg(g):
                o[r][x] = cue
        for y in range(r, rr + 1):
            if o[y][dd] == bg(g):
                o[y][dd] = cue
    else:
        for y in range(r, rr + 1):
            if o[y][c] == bg(g):
                o[y][c] = cue
        for x in range(min(c, dd), max(c, dd) + 1):
            if o[rr][x] == bg(g):
                o[rr][x] = cue
    return o

def parts(g, conditional=False):
    if conditional:
        if len(set(g[1])) == 1:
            m = len(g[0]) // 2
            return ([row[:m] for row in g[2:]], [row[m + 1:] for row in g[2:]], g[0][m], 'h', g[1][0])
        m = len(g) // 2
        return ([row[2:] for row in g[:m]], [row[2:] for row in g[m + 1:]], g[m][0], 'v', g[0][1])
    rows = [r for r, row in enumerate(g) if len(set(row)) == 1 and row[0] != bg(g)]
    cols = [c for c in range(len(g[0])) if len({row[c] for row in g}) == 1 and g[0][c] != bg(g)]
    if len(g) % 2 and len(g) // 2 in rows:
        m = len(g) // 2
        return (g[:m], g[m + 1:], None, 'v', g[m][0])
    m = len(g[0]) // 2
    assert m in cols
    return ([r[:m] for r in g], [r[m + 1:] for r in g], None, 'h', g[0][m])

def conditional(g, branches):
    a, b, cue, _, _ = parts(g, True)
    idx, fn = branches[cue]
    return fn([a, b][idx])

def parallel(g, fa, fb):
    a, b, _, axis, sep = parts(g)
    a, b = (fa(a), fb(b))
    return a + [[sep] * len(g[0])] + b if axis == 'v' else [x + [sep] + y for x, y in zip(a, b)]

def aligned_all(g, color, new):
    o = aligned(g, new)
    for r, c in points(g, color):
        o[r][c] = new
    return o

def translate(g, color, arrow):
    pts = points(g, arrow)
    a, l, z, q = bbox(pts)
    h, w = (z - a + 1, q - l + 1)
    if w > h:
        dc = -1 if mode((c for r, c in pts)) < (l + q) / 2 else 1
        dr = 0
    else:
        dr = -1 if mode((r for r, c in pts)) < (a + z) / 2 else 1
        dc = 0
    o = [[bg(g)] * len(g[0]) for _ in g]
    for r, c in points(g, color):
        o[r + dr][c + dc] = color
    return o

def rays(g, anchor, tip):
    o = copy.deepcopy(g)
    for r, c in points(g, anchor):
        for dr, dc in [(0, 1), (0, -1), (1, 0), (-1, 0)]:
            rr, dd = (r + dr, c + dc)
            if 0 <= rr < len(g) and 0 <= dd < len(g[0]) and (g[rr][dd] == tip):
                while 0 <= rr < len(g) and 0 <= dd < len(g[0]):
                    if o[rr][dd] == bg(g):
                        o[rr][dd] = tip
                    rr += dr
                    dd += dc
    return o

def repairedframe(g, color):
    a, l, z, q = bbox(points(g, color))
    o = copy.deepcopy(g)
    for r in range(a, z + 1):
        for c in range(l, q + 1):
            if r in (a, z) or c in (l, q):
                o[r][c] = color
    return o

def objects(g, colors=None, diag=False):
    todo = {(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v in colors} if colors is not None else {(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if v != 0}
    out = []
    while todo:
        s = {min(todo)}
        todo -= s
        q = list(s)
        for r, c in q:
            for dr in (-1, 0, 1):
                for dc in (-1, 0, 1):
                    if not (dr or dc) or (not diag and abs(dr) + abs(dc) != 1):
                        continue
                    p = (r + dr, c + dc)
                    if p in todo:
                        todo.remove(p)
                        s.add(p)
                        q.append(p)
        out.append(s)
    return out

def selftiles(g):
    n = next((n for n in range(2, 7) if n * n + n - 1 == len(g)))
    o = [[0] * len(g[0]) for _ in g]
    tiles = [[row[c:c + n] for row in g[r:r + n]] for r in range(0, len(g), n + 1) for c in range(0, len(g[0]), n + 1)]
    tile = next((t for t in tiles if 2 in sum(t, []) and 3 not in sum(t, [])))
    for r in range(n):
        for c in range(n):
            if tile[r][c] == 2:
                for y in range(n):
                    for x in range(n):
                        o[r * (n + 1) + y][c * (n + 1) + x] = 8 if (y, x) == (r, c) else tile[y][x]
    return o

def surround(g):
    o = copy.deepcopy(g)
    bounds = [bbox(s) for s in objects(g, {3})]
    targets = []
    for r, c in points(g, 2):
        if any((a <= r <= z and l <= c <= q for a, l, z, q in bounds)):
            targets.append((r, c))
    for r, c in targets:
        for y in range(max(0, r - 1), min(len(g), r + 2)):
            for x in range(max(0, c - 1), min(len(g[0]), c + 2)):
                o[y][x] = 1
    for r, c in targets:
        o[r][c] = 2
    return o

def legendexpand(g):
    colors = []
    for v in g[0]:
        if v not in (0, 5) and v not in colors:
            colors.append(v)
    cols = [c for c, v in enumerate(g[0]) if v == 5]
    runs = []
    for c in cols:
        if not runs or c != runs[-1][-1] + 1:
            runs.append([])
        runs[-1].append(c)
    n = len(runs[0])
    templates = {co: [[co if g[r][c] == 5 else 0 for c in run] for r in range(n)] for co, run in zip(colors, runs)}
    ps = [(r, c) for r, row in enumerate(g) for c, v in enumerate(row) if r > n and v in colors]
    a, l, z, q = bbox(ps)
    tile = [row[l:q + 1] for row in g[a:z + 1]]
    return [[templates[tile[r // n][c // n]][r % n][c % n] for c in range(len(tile[0]) * n)] for r in range(len(tile) * n)]

def vessel(g):
    o = copy.deepcopy(g)
    cols = set(sum(g, [])) - {7}
    for color in cols:
        other = next(iter(cols - {color}))
        n = len(points(g, other))
        for s in objects(g, {color}, True):
            gaps = set()
            for r in {r for r, c in s}:
                cs = [c for y, c in s if y == r]
                gaps |= {(r, c) for c in range(min(cs), max(cs) + 1) if g[r][c] == 7}
            if len(gaps) == n:
                for r, c in points(g, other):
                    o[r][c] = 7
                for r, c in gaps:
                    o[r][c] = other
                return o
    raise ValueError('no matching cavity')

def trunk(g):
    o = copy.deepcopy(g)
    ps = points(g, 2)
    rows = collections.Counter((r for r, c in ps))
    cols = collections.Counter((c for r, c in ps))
    if max(rows.values()) >= 2:
        r = max(rows, key=rows.get)
        cs = [c for y, c in ps if y == r]
        for x in range(min(cs), max(cs) + 1):
            if o[r][x] == 0:
                o[r][x] = 3
        for y, c in ps:
            for yy in range(min(y, r), max(y, r) + 1):
                if o[yy][c] == 0:
                    o[yy][c] = 3
    else:
        c = max(cols, key=cols.get)
        rs = [r for r, x in ps if x == c]
        for y in range(min(rs), max(rs) + 1):
            if o[y][c] == 0:
                o[y][c] = 3
        for r, x in ps:
            for xx in range(min(c, x), max(c, x) + 1):
                if o[r][xx] == 0:
                    o[r][xx] = 3
    return o

def normal(s):
    a, l, _, _ = bbox(s)
    return frozenset(((r - a, c - l) for r, c in s))

def symmetries(s):
    out = []
    for reflect in (1, -1):
        cur = {(r, c * reflect) for r, c in s}
        for _ in range(4):
            out.append(normal(cur))
            cur = {(c, -r) for r, c in cur}
    return out

def shapelegend(g):
    o = copy.deepcopy(g)
    lookup = {}
    for color in set(sum(g, [])) - {0, 3, 5}:
        for s in objects(g, {color}):
            for key in symmetries(s):
                lookup[key] = color
    for s in objects(g, {3}):
        color = lookup[normal(s)]
        for r, c in s:
            o[r][c] = color
    return o

def templatematch(g):
    n = next((c for c, v in enumerate(g[0]) if v == 5))
    tile = [row[:n] for row in g[:n]]
    o = copy.deepcopy(g)
    matches = []
    for r in range(n + 1, len(g) - n):
        for c in range(n + 1, len(g[0]) - n):
            if [row[c:c + n] for row in g[r:r + n]] == tile:
                matches.append((r, c))
    for r, c in matches:
        for y in range(r - 1, r + n + 1):
            for x in range(c - 1, c + n + 1):
                if y in (r - 1, r + n) or x in (c - 1, c + n):
                    o[y][x] = 5
    return o

def removelegend(g):
    n = next((c for c, v in enumerate(g[0]) if v == 5))
    colors = {v for row in g[:n] for v in row[:n]} - {0}
    o = copy.deepcopy(g)
    for r, row in enumerate(g):
        for c, v in enumerate(row):
            if (r >= n or c >= n) and v in colors:
                o[r][c] = 0
    return o

def aligncyan(g):
    o = [[0] * len(g[0]) for _ in g]
    top = min((r for r, c in points(g, 8)))
    for col in set(sum(g, [])) - {0}:
        ps = points(g, col)
        old = min((r for r, c in ps))
        for r, c in ps:
            o[r - old + top][c] = col
    return o

def nestrect(g):
    cand = []
    for color in set(sum(g, [])):
        for s in objects(g, {color}):
            a, l, z, q = bbox(s)
            if z > a and q > l and (len(s) >= 4):
                perim = sum((g[r][c] == color for r in range(a, z + 1) for c in range(l, q + 1) if r in (a, z) or c in (l, q)))
                if perim >= 0.6 * 2 * (z - a + q - l):
                    cand.append((z - a + 1, q - l + 1, color, len(s) == (z - a + 1) * (q - l + 1)))
    cand.sort(key=lambda x: x[0] * x[1], reverse=True)
    H, W, _, _ = cand[0]
    o = [[0] * W for _ in range(H)]
    bottom = H
    left = 0
    for h, w, color, solid in cand:
        for r in range(bottom - h, bottom):
            for c in range(left, left + w):
                o[r][c] = color if solid or r in (bottom - h, bottom - 1) or c in (left, left + w - 1) else 0
        if not solid:
            bottom -= 1
            left += 1
    return o

def neareststripe(g):
    o = base_neareststripe(g)
    col = next((c for c, v in enumerate(g[0]) if v == 8))
    rows = [r for r, row in enumerate(g) if row[col] == 1]
    for a, z in zip(rows, rows[1:]):
        if g[a][0] == g[z][0]:
            for r in range(a + 1, z):
                for c in range(len(g[0])):
                    if c != col:
                        o[r][c] = g[a][0]
    return o

def outwardbars(g):
    o = [[0] * len(g[0]) for _ in g]
    for color in (3, 8):
        a, l, z, q = bbox(points(g, color))
        height = z - a + 1
        for r in range(len(g)):
            d = (a - 1 - r) // height + 1 if r < a else (r - z - 1) // height + 1 if r > z else 0
            for c in (l - d, q + d):
                if 0 <= c < len(g[0]):
                    o[r][c] = 6 if o[r][c] not in (0, color) else color
    return o

def broadcast(g):
    sep = next((v for v in set(sum(g, [])) - {0} if any((all((x == v for x in row)) for row in g))))
    rs = [r for r, row in enumerate(g) if all((x == sep for x in row))]
    cs = [c for c in range(len(g[0])) if all((row[c] == sep for row in g))]
    n = cs[0]
    colors = [next((v for row in g[r:r + n] for v in row[:n] if v not in (0, sep))) for r in range(0, len(g), n + 1)]
    pattern = None
    for r in range(0, len(g), n + 1):
        for c in range(n + 1, len(g[0]), n + 1):
            tile = [[v not in (0, sep) for v in row[c:c + n]] for row in g[r:r + n]]
            if any(sum(tile, [])):
                pattern = tile
    o = copy.deepcopy(g)
    for r in range(len(g)):
        for c in range(len(g[0])):
            if r not in rs and c not in cs:
                o[r][c] = colors[r // (n + 1)] if pattern[r % (n + 1)][c % (n + 1)] else 0
    return o

def shrink(g):
    o = [[7] * len(g[0]) for _ in g]
    for color in set(sum(g, [])) - {7}:
        a, l, z, q = bbox(points(g, color))
        k = -4 if a == z else 1
        for r in range(max(0, a + k), min(len(g), z - k + 1)):
            for c in range(max(0, l + k), min(len(g[0]), q - k + 1)):
                o[r][c] = color
    return o

def cornerreflect(g):
    color = next((v for v in set(sum(g, [])) - {0, 1}))
    o = [[v if v == color else 0 for v in row] for row in g]
    corners = {}
    for s in objects(g, {color}):
        a, l, z, q = bbox(s)
        corners[a, l] = normal(s)
    TL = frozenset([(0, 0), (0, 1), (1, 0)])
    TR = frozenset([(0, 0), (0, 1), (1, 1)])
    BL = frozenset([(0, 0), (1, 0), (1, 1)])
    for (a, l), s in corners.items():
        if s != TL:
            continue
        q = min((c for (r, c), t in corners.items() if r == a and c > l and (t == TR))) + 1
        z = min((r for (r, c), t in corners.items() if c == l and r > a and (t == BL))) + 1
        ps = [(r, c) for r in range(a, z + 1) for c in range(l, q + 1) if g[r][c] == 1]
        rv = all((2 * r < a + z for r, c in ps)) or all((2 * r > a + z for r, c in ps))
        cv = all((2 * c < l + q for r, c in ps)) or all((2 * c > l + q for r, c in ps))
        for r, c in ps:
            for rr in [r, a + z - r] if rv else [r]:
                for cc in [c, l + q - c] if cv else [c]:
                    o[rr][cc] = 1
    return o

def framecounts(g):
    entries = []
    for color in set(sum(g, [])) - {0, 5}:
        a, l, z, q = bbox(points(g, color))
        entries.append((sum((g[r][c] == 5 for r in range(a, z + 1) for c in range(l, q + 1))), color))
    entries.sort()
    m = max((n for n, c in entries))
    return [[c] * n + [0] * (m - n) for n, c in entries]

def stretch(g):
    frame = g[0][0]
    sep = next((c for c in range(1, len(g[0]) - 1) if all((row[c] == frame for row in g))))
    left = [row[1:sep] for row in g[1:-1]]
    n = len(left[0])
    width = len(g[0]) - sep - 2
    o = copy.deepcopy(g)
    for color in set(sum(left, [])) - {1}:
        for s in objects(left, {color}):
            a, l, z, q = bbox(s)
            if q - l + 1 >= n - 2:
                for r in range(a, z + 1):
                    for c in range(l, width - (n - 1 - q)):
                        o[r + 1][sep + 1 + c] = color
            else:
                delta = width - n if l + q >= n else 0
                for r, c in s:
                    o[r + 1][sep + 1 + c + delta] = color
    return o

def rings(g):
    b = bg(g)
    mask = {(0, 2), (0, 3), (1, 1), (1, 4), (2, 0), (2, 5), (3, 0), (3, 5), (4, 1), (4, 4), (5, 2), (5, 3)}
    placements = {}
    for color, count in collections.Counter(sum(g, [])).items():
        if color == b or count < 7:
            continue
        opts = []
        for a in range(-5, len(g)):
            for l in range(-5, len(g[0])):
                opts.append((sum((0 <= a + r < len(g) and 0 <= l + c < len(g[0]) and (g[a + r][l + c] == color) for r, c in mask)), a, l))
        score, a, l = max(opts)
        if score >= 7:
            placements[color] = {(a + r, l + c) for r, c in mask}
    edges = set()
    for a, s in placements.items():
        for b2, t in placements.items():
            if a != b2 and any((g[r][c] == a for r, c in s & t)):
                edges.add((a, b2))
    order = []
    while len(order) < len(placements):
        cs = [c for c in placements if c not in order and (not any((y == c and x not in order for x, y in edges)))]
        assert cs, edges
        order.append(sorted(cs)[0])
    return [[color if (r, c) in mask else b for c in range(6)] for color in order for r in range(6)]

def dotchecker(g):
    o = copy.deepcopy(g)
    frames = []
    dots = {}
    for color in set(sum(g, [])) - {0}:
        objs = objects(g, {color})
        large = [s for s in objs if len(s) > 1]
        if large:
            frames.extend(((bbox(s), color) for s in large))
        else:
            dots[color] = sum(map(len, objs))
    for color in dots:
        for r, c in points(g, color):
            o[r][c] = 0
    for (a, l, z, q), co in frames:
        cells = [(r, c) for r in range(a + 1, z) for c in range(l + 1, q) if (r - a + c - l) % 2 == 0]
        color = next((c for c, n in dots.items() if n == len(cells)))
        for r, c in cells:
            o[r][c] = color
    return o

def base_neareststripe(g):
    col = next((c for c, v in enumerate(g[0]) if v == 8))
    rows = [r for r, row in enumerate(g) if row[col] == 1]
    o = copy.deepcopy(g)
    for r in range(len(g)):
        ds = [abs(r - y) for y in rows]
        d = min(ds)
        rs = [y for y, x in zip(rows, ds) if x == d]
        val = 1 if len(rs) > 1 or r in rows else g[rs[0]][0]
        for c in range(len(g[0])):
            o[r][c] = (8 if r in rows else 1) if c == col else val
    return o

def componentbars(g):
    order = [2, 0, 7, 1, 4, 9, 6, 3, 8]
    counts = [len(objects(g, {c})) for c in order]
    height = 2 * max(counts)
    o = [[5] * 18 for _ in range(height)]
    for j, (color, n) in enumerate(zip(order, counts)):
        for r in range(height // 2 - n, height // 2 + n):
            o[r][2 * j] = o[r][2 * j + 1] = color
    return o

def diagonalrects(g):
    b = g[0][0]
    obs = []
    for color in set(sum(g, [])) - {b}:
        for s in objects(g, {color}):
            obs.append((bbox(s), color))
    obs.sort(key=lambda x: x[0][1])
    o = [[b] * len(g[0]) for _ in g]
    r = c = 0
    for (a, l, z, q), color in obs:
        h, w = (z - a + 1, q - l + 1)
        for y in range(r, min(len(g), r + h)):
            for x in range(c, min(len(g[0]), c + w)):
                o[y][x] = color
        r += h - 1
        c += w - 1
    return o

def cropnoisy(g):
    counts = collections.Counter(sum(g, []))
    color = max((c for c in counts if c != 0), key=counts.get)
    s = max(objects(g, {color}, True), key=len)
    a, l, z, q = bbox(s)
    return [row[max(0, l - 1):min(len(g[0]), q + 1)] for row in g[a:min(len(g), z + 2)]]

def glyph(g, lookup):
    counts = collections.Counter(sum(g, []))
    b = max(counts, key=counts.get)
    co = min((c for c in counts if c != b), key=counts.get)
    key = min(symmetries(points(g, co)), key=lambda x: sorted(x))
    out = lookup[key]
    return [[b if v in (b, co) else out for v in row] for row in g]

def crosscorners(g):
    o = copy.deepcopy(g)
    for color in set(sum(g, [])) - {0}:
        a, l, z, q = bbox(points(g, color))
        if color == 1:
            for k in range(1, q - l):
                for c in (l + k, q - k):
                    if a + k < len(g):
                        o[a + k][c] = 7
        elif color == 3:
            for r in range(a + 1, z):
                for c in range(l + 1, q):
                    o[r][c] = 9 if r in (a + 1, z - 1) or c in (l + 1, q - 1) else 4
        elif color == 2:
            for r in range(a + 1, z):
                o[r][(l + q) // 2] = 5
            for c in range(l + 1, q):
                o[(a + z) // 2][c] = 5
    return o

def panelbeams(g):
    o = [[7 if v == 7 else 9 for v in row] for row in g]
    for s in objects(g, {3, 6}):
        a, l, z, q = bbox(s)
        cols = {c for r, c in s if g[r][c] == 3}
        for r in range(a, z + 1):
            for c in cols:
                o[r][c] = 2
    for r, c in points(g, 1):
        o[r] = [2] * len(g[0])
    return o

def rectpalette(g, unknown=5):
    o = copy.deepcopy(g)
    co = next((v for row in g for v in row if v != 0))
    a, l, z, q = bbox(points(g, co))
    h, w = (z - a + 1, q - l + 1)
    ring = {3: 5, 6: 9}.get(co, unknown)
    core = {3: 7, 6: 8}.get(co, 7)
    for r in range(a, z + 1):
        for c in range(l, q + 1):
            d = min(r - a, z - r, c - l, q - c)
            if d == 0:
                o[r][c] = (4 if c - l < w // 2 else 5) if r - a < h // 2 else 9 if c - l < w // 2 else co
            elif d == 1:
                o[r][c] = ring
            else:
                o[r][c] = core
    return o

def holeslongest(g):
    o = [[1] * len(g[0]) for _ in g]
    holes = []
    for s in objects(g, {5}):
        a, l, z, q = bbox(s)
        cells = {(r, c) for r in range(a + 1, z) for c in range(l + 1, q) if g[r][c] == 1}
        if cells:
            holes.append(cells)
    for s in holes:
        for r, c in s:
            o[r][c] = 7 if len(s) == max(map(len, holes)) else 6
    return o

def symboloverlay(g):
    h, w = ((len(g) - 1) // 2, (len(g[0]) - 1) // 2)
    panels = [[row[c:c + w] for row in g[r:r + h]] for r, c in [(0, 0), (0, w + 1), (h + 1, 0), (h + 1, w + 1)]]
    uniform = [p[0][0] for p in panels if len(set(sum(p, []))) == 1]
    a = next((p for p in panels if 0 in sum(p, [])))
    b = next((p for p in panels if 9 in sum(p, [])))
    o = []
    for r in range(h):
        row = []
        for c in range(w):
            row.append(uniform[0] if b[r][c] == 9 else uniform[1] if a[r][c] == 0 else 7 if c < 2 else 0 if c >= w - 2 else 9 if r < 2 else 8)
        o.append(row)
    return o

def rot(g):
    return [list(r) for r in zip(*g[::-1])]

def projected(g):
    original = g
    b = bg(g)
    for k in range(4):
        if k:
            g = rot(g)
        for col in range(1, len(g[0]) - 1):
            wall = g[0][col]
            if wall == b or not all((row[col] == wall for row in g)):
                continue
            left = set((v for row in g for v in row[:col])) - {b}
            right = set((v for row in g for v in row[col + 1:])) - {b}
            if len(left) != 1 or len(right) != 1 or wall in left | right:
                continue
            obj = next(iter(left))
            target = next(iter(right))
            o = copy.deepcopy(g)
            if not any((all((row[c] == target for row in g)) for c in range(col + 1, len(g[0])))):
                continue
            for r, row in enumerate(g):
                ps = [c for c in range(col) if row[c] == obj]
                if not ps:
                    continue
                for c in ps:
                    o[r][c] = 3
                for c in range(max(ps) + 1, col):
                    o[r][c] = obj
                n = sum((v == target for v in row[col + 1:]))
                for c in range(col, len(row)):
                    o[r][c] = target if c >= len(row) - n else wall
            for s in objects(o, {b}):
                boundary = {(r + dr, c + dc) for r, c in s for dr, dc in ((1, 0), (-1, 0), (0, 1), (0, -1)) if (r + dr, c + dc) not in s}
                if all((0 <= r < len(o) and 0 <= c < len(o[0]) and (o[r][c] in (3, obj)) for r, c in boundary)):
                    for r, c in s:
                        o[r][c] = obj
            for _ in range((4 - k) % 4):
                o = rot(o)
            return o
    raise ValueError('no separating wall')

def framedirections(g):
    o = copy.deepcopy(g)
    a, l, z, q = bbox(points(g, 5))
    for r in range(a + 1, z):
        for c in range(l + 1, q):
            if g[r][c] == 0:
                o[r][c] = 2
    for r, c in points(g, 8):
        choices = [(r, -1, 0, 3), (len(g) - 1 - r, 1, 0, 9), (c, 0, -1, 7), (len(g[0]) - 1 - c, 0, 1, 4)]
        d = min((x[0] for x in choices))
        best = [x for x in choices if x[0] == d]
        if len(best) == 1:
            _, dr, dc, color = best[0]
            rr, cc = (r + dr, c + dc)
            if a < rr < z and l < cc < q and (g[rr][cc] == 0):
                o[rr][cc] = color
    return o
S = {0: periodic, 1: lambda g: [list(r) for r in zip(*g[::-1])], 2: lambda g: centers(g, 9, 3), 3: lambda g: paths(g, [6, 4, 3], 7), 4: lambda g: paths(g, [4], 8, True), 5: lambda g: recolor(g, 3), 6: lambda g: downsample(g, 3), 7: lambda g: [r[::-1] for r in g], 8: lambda g: cropmarkers(g, 7), 9: lambda g: [list(r) for r in zip(*g)]}
S.update({10: lambda g: cropfg(aligned(g, 4)), 11: lambda g: gravity(paths(g, [2], 5, True), 'down'), 12: lambda g: origin(recolor(g, 5), 8), 13: lambda g: [list(row)[::-1] for row in zip(*gravity(g, 'up')[::-1])], 14: lambda g: rowparity(mirror(g, 8, 1, 8), 9, 3), 15: lambda g: gravity(gravity(g, 'up'), 'right', 4), 16: lambda g: rowparity(mirror(g, 4, 8), 5, 2), 17: lambda g: gravity(mirror(g, 7, 0), 'up', 2), 18: lambda g: [list(row) for row in zip(*gravity(g, 'up'))], 19: lambda g: origin(paths(g, [8], 6, True), 9)})
S[0] = repairmasked
S[13] = lambda g: anti(gravity(g, 'up'))
S.update({20: lambda g: conditional(g, {5: (0, lambda a: cuedpath(a, 1, 6)), 4: (1, lambda a: mirror(a, 6, 1))}), 21: lambda g: conditional(g, {1: (1, lambda a: rects(a, 6, 3, 'hollow')), 7: (0, lambda a: mirror(a, 5, 6))}), 22: lambda g: conditional(g, {3: (0, lambda a: orbit(a, 7, 0)), 1: (1, lambda a: mirror(a, 7, 0))}), 23: lambda g: conditional(g, {6: (0, lambda a: nested(a, 2, 1)), 7: (1, lambda a: rects(a, 2, 2, 'frame'))}), 24: lambda g: conditional(g, {9: (1, lambda a: smallest(a, 8, 1)), 4: (0, lambda a: rects(a, 8, 1, 'fill'))}), 25: lambda g: conditional(g, {5: (1, lambda a: hist(a, 9)), 0: (0, checker)}), 26: lambda g: conditional(g, {5: (0, lambda a: rects(a, 2, 9, 'bbox')), 3: (1, lambda a: smallest(a, 2, 9))}), 27: lambda g: conditional(g, {5: (1, lambda a: rects(a, 4, 6, 'fill')), 1: (0, lambda a: mirror(a, 6, 4))}), 28: lambda g: conditional(g, {3: (1, lambda a: aligned(a, 6)), 1: (0, lambda a: markedreflect(a, 9, 6))}), 29: lambda g: conditional(g, {3: (0, lambda a: keepunique(a, 1)), 9: (1, checker)}), 30: lambda g: parallel(g, lambda a: mirror(a, 6, 1), lambda a: markedreflect(a, 9, 0)), 31: lambda g: parallel(g, lambda a: translate(a, 0, 4), checker), 32: lambda g: parallel(g, lambda a: centers(a, 9, 8), lambda a: rects(a, 4, 3, 'fill')), 33: lambda g: parallel(g, lambda a: rects(a, 7, 0, 'fill'), lambda a: recolor(a, 3)), 34: lambda g: parallel(g, lambda a: markedreflect(a, 6, 2), lambda a: aligned_all(a, 8, 0)), 35: lambda g: parallel(g, lambda a: nested(a, 3, 8), lambda a: rays(a, 7, 6)), 36: lambda g: parallel(g, lambda a: nested(a, 1, 7), lambda a: paths(a, [5], 4, True)), 37: lambda g: parallel(g, lambda a: rects(a, 3, 3, 'hollow'), lambda a: rects(a, 9, 1, 'bbox')), 38: lambda g: parallel(g, lambda a: paths(a, [1], 3, True), lambda a: cuedpath(a, 4, 7)), 39: lambda g: parallel(g, lambda a: paths(a, [2], 5, True), lambda a: rects(a, 3, 3, 'hollow'))})
S[23] = lambda g: conditional(g, {6: (0, lambda a: nested(a, 2, 1)), 7: (1, lambda a: repairedframe(a, 2))})

def stratum(task_id):
    family = task_id[4:].rsplit('_', 1)[0]
    if family.startswith('conditional_'):
        return 'conditional'
    if family.startswith('parallel_'):
        return 'parallel'
    if '_then_' in family:
        return 'sequential'
    if family.startswith(('analogy_', 'overlay_', 'interactive_')):
        return 'other'
    return 'single'

def ranked(ids):
    return sorted(ids, key=lambda k: hashlib.sha256((SEED + k).encode()).digest())

def read_sources():
    data = {}
    for source, (challenges, _) in FILES.items():
        with challenges.open() as handle:
            data[source] = json.load(handle)
    with (REPO / 'flashnext_vllm/jobs/fnx_acc/_job_screen/nvarc245_challenges.json').open() as handle:
        allowed = json.load(handle)
    assert len(allowed) == 245
    selected_forge = []
    for group in ('single', 'sequential', 'conditional', 'parallel'):
        selected_forge += ranked((k for k in data['forge'] if stratum(k) == group))[:10]
    assert selected_forge == MANIFEST['forge']
    assert ranked(data['arc2'])[:20] == MANIFEST['arc2']
    assert ranked(allowed)[:20] == MANIFEST['nvarc']
    return {s: {k: {'train': data[s][k]['train'], 'test': [{'input': p['input']} for p in data[s][k]['test']]} for k in MANIFEST[s]} for s in MANIFEST}

def build_solvers(data):
    a = {0: selftiles, 1: surround, 2: legendexpand, 3: vessel, 4: trunk, 5: shapelegend, 6: nestrect, 7: templatematch, 8: removelegend, 9: aligncyan, 10: neareststripe, 11: outwardbars, 12: broadcast, 14: shrink, 15: cornerreflect, 16: framecounts, 17: stretch, 18: rings, 19: dotchecker}
    n = {i: componentbars for i in (3, 4, 6, 11, 17)}
    n.update({1: projected, 2: cropnoisy, 5: diagonalrects, 7: symboloverlay, 10: crosscorners, 12: panelbeams, 13: rectpalette, 14: projected, 18: framedirections, 19: holeslongest})
    for idx in (8, 15):
        lookup = {}
        for p in data['nvarc'][MANIFEST['nvarc'][idx]]['train']:
            g = p['input']
            counts = collections.Counter(sum(g, []))
            b = max(counts, key=counts.get)
            color = min((c for c in counts if c != b), key=counts.get)
            key = min(symmetries(points(g, color)), key=lambda x: sorted(x))
            lookup[key] = next((v for row in p['output'] for v in row if v != b))
        n[idx] = lambda g, lookup=lookup: glyph(g, lookup)
    width_lookup = {}
    for p in data['nvarc'][MANIFEST['nvarc'][9]]['train']:
        top, left, bottom, right = bbox(points(p['input'], 8))
        width_lookup[right - left + 1] = p['output']

    def widthcode(g):
        top, left, bottom, right = bbox(points(g, 8))
        return copy.deepcopy(width_lookup[right - left + 1])
    n[9] = widthcode
    return {'forge': S, 'arc2': a, 'nvarc': n}

def alternative_checks(data, solvers):
    alternatives = [('forge', 5, lambda g: recolor(g, 3, size=7)), ('forge', 22, lambda g: conditional(g, {3: (0, lambda a: orbit(a, 7, 0, True)), 1: (1, lambda a: mirror(a, 7, 0))})), ('forge', 35, lambda g: parallel(g, lambda a: nested(a, 3, 8, fixed=2), lambda a: rays(a, 7, 6))), ('nvarc', 13, lambda g: rectpalette(g, unknown=4))]
    out = []
    for source, idx, f in alternatives:
        task_id = MANIFEST[source][idx]
        task = data[source][task_id]
        fits = [f(copy.deepcopy(p['input'])) == p['output'] for p in task['train']]
        differs = [f(copy.deepcopy(p['input'])) != solvers[source][idx](copy.deepcopy(p['input'])) for p in task['test']]
        assert all(fits) and any(differs), (task_id, fits, differs)
        out.append({'id': task_id, 'alternative_train_exact': fits, 'test_disagrees': differs})
    return out

def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()

def metadata_records():
    selected = set(MANIFEST['forge'])
    found = {}
    path = BASE / 'arc-concept-forge/train_safe/metadata.jsonl'
    import re
    pattern = re.compile(b'"task_id"\\s*:\\s*"([^"]+)"')
    with path.open('rb') as handle:
        for line in handle:
            match = pattern.search(line)
            if match and match.group(1).decode() in selected:
                item = json.loads(line)
                task_id = item['task_id']
                found[task_id] = {k: item.get(k) for k in ('task_id', 'family', 'description', 'concepts')}
                if len(found) == len(selected):
                    break
    assert set(found) == selected
    return found

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', action='store_true')
    parser.add_argument('--metadata', action='store_true', help='Stream selected metadata; potentially slow.')
    args = parser.parse_args()
    if args.manifest:
        print(json.dumps({'sample': MANIFEST, 'population': POPULATION, 'review': LEDGER}, indent=2))
        return
    if args.metadata:
        print(json.dumps(metadata_records(), indent=2))
        return
    data = read_sources()
    solvers = build_solvers(data)
    report = {}
    predictions = {}
    for source, tasks in data.items():
        report[source] = {}
        predictions[source] = {}
        for idx, (task_id, task) in enumerate(tasks.items()):
            row = copy.deepcopy(LEDGER[source][task_id])
            f = solvers[source].get(idx)
            row['task_sha256'] = digest(task)
            row['initial_frozen'] = INITIAL_FROZEN.get(source, {}).get(task_id)
            row['train_exact'] = None
            row['test_exact'] = None
            if f:
                fits = []
                for p in task['train']:
                    try:
                        fits.append(f(copy.deepcopy(p['input'])) == p['output'])
                    except Exception as e:
                        fits.append(type(e).__name__ + ': ' + str(e))
                row['train_exact'] = fits
                try:
                    predictions[source][task_id] = [f(copy.deepcopy(p['input'])) for p in task['test']]
                    row['prediction_sha256'] = digest(predictions[source][task_id])
                except Exception as e:
                    row['prediction_error'] = type(e).__name__ + ': ' + str(e)
            report[source][task_id] = row
    alternatives = alternative_checks(data, solvers)
    for source, (_, solutions_file) in FILES.items():
        with solutions_file.open() as handle:
            solutions = json.load(handle)
        for task_id, guesses in predictions[source].items():
            ys = solutions[task_id]
            report[source][task_id]['test_exact'] = [x == y for x, y in zip(guesses, ys)]
            assert len(guesses) == len(ys)
    for source, rows in report.items():
        for task_id, row in rows.items():
            if row['status'] == 'clear':
                assert row['train_exact'] and all((x is True for x in row['train_exact'])), task_id
                assert row['test_exact'] and all(row['test_exact']), task_id
    with (REPO / 'data/arc-agi-2_evaluation_challenges.json').open() as handle:
        ev = json.load(handle)
    semantic = {k: digest(ev[k]) for k in EVALUATION_DIRECTLY_INSPECTED}
    counts = {s: dict(collections.Counter((r['status'] for r in rows.values()))) for s, rows in report.items()}
    print(json.dumps({'counts': counts, 'review': report, 'alternatives': alternatives, 'evaluation_directly_inspected_sha256': semantic, 'semantic_scope': '116 local model descriptions used only to triage; 17 evaluation challenge sets inspected directly. No full-rule near-copy confirmed. Unresolved tasks remain uncleared.'}, indent=2))
if __name__ == '__main__':
    main()
