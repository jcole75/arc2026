"""Implicit Grid Search Reporting Module.

Generates HTML + JSON reports for the implicit (list-based) grid search
combinations produced by expand_model_configurations in config.

Minimal, dependency-light implementation: pure string templates.
"""
from __future__ import annotations
import os, json, datetime, statistics
from typing import List, Dict, Any, Optional

REPORT_DIR = "test_reports"

# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------

def ensure_report_dir(path: str = REPORT_DIR) -> str:
    os.makedirs(path, exist_ok=True)
    return path

# ---------------------------------------------------------------------------
# Core reporting
# ---------------------------------------------------------------------------

def build_html_report(title: str, run_id: str, combinations: List[Dict[str, Any]], output_basename: str) -> str:
    """Build HTML string for grid search results.

    Each element of combinations should contain:
        combination_id, parameters_used (dict), status, duration_sec, score (dict|None), submission_path
    """
    timestamp = datetime.datetime.utcnow().strftime("%Y-%m-%d %H:%M:%S UTC")

    # Filter successful scores
    top1_scores = [c.get('score', {}).get('top1_score') for c in combinations if isinstance(c.get('score'), dict) and c.get('score', {}).get('top1_score') is not None]
    top_max_scores = [c.get('score', {}).get('top_max_score') for c in combinations if isinstance(c.get('score'), dict) and c.get('score', {}).get('top_max_score') is not None]
    
    best_top1 = f"{max(top1_scores):.4f}" if top1_scores else "N/A"
    worst_top1 = f"{min(top1_scores):.4f}" if top1_scores else "N/A"
    avg_top1 = f"{statistics.mean(top1_scores):.4f}" if top1_scores else "N/A"
    
    best_top_max = f"{max(top_max_scores):.4f}" if top_max_scores else "N/A"
    worst_top_max = f"{min(top_max_scores):.4f}" if top_max_scores else "N/A"
    avg_top_max = f"{statistics.mean(top_max_scores):.4f}" if top_max_scores else "N/A"
    
    total = len(combinations)
    successes = sum(1 for c in combinations if c.get('status') == 'success')
    failures = sum(1 for c in combinations if c.get('status') == 'failed')

    # Sort combos (successful by descending top1_score first, then failures)
    def sort_key(c):
        score_dict = c.get('score')
        if not isinstance(score_dict, dict) or score_dict.get('top1_score') is None:
            return (1, 0)  # failures last
        return (0, -score_dict.get('top1_score', 0))
    sorted_combos = sorted(combinations, key=sort_key)

    rows_html = []
    for c in sorted_combos:
        params_html = "".join(
            f"<div class='param-item'><strong>{k.split('.')[-1]}</strong>=<code>{v}</code></div>" for k, v in c.get('parameters_used', {}).items()
        ) or "<em>None</em>"
        
        score_dict = c.get('score')
        if isinstance(score_dict, dict):
            top1 = score_dict.get('top1_score')
            top2 = score_dict.get('top2_score')
            top_max = score_dict.get('top_max_score')
            pixel1 = score_dict.get('pixel_acc_top1')
            pixel2 = score_dict.get('pixel_acc_top2')
            num_cases = score_dict.get('num_test_cases')
            
            score_str = f"""
            <div class='score-details'>
                <div>Top1: {top1:.3f}</div>
                <div>Top2: {top2:.3f}</div>
                <div>TopMax: {top_max:.3f}</div>
                <div>Pixel1: {pixel1:.3f}</div>
                <div>Pixel2: {pixel2:.3f}</div>
                <div>Cases: {num_cases}</div>
            </div>
            """ if top1 is not None else "—"
        else:
            score_str = "—"
            
        status = c.get('status', 'unknown')
        status_class = 'status-success' if status == 'success' else 'status-failed'
        duration = c.get('duration_sec')
        duration_str = f"{duration:.1f}s" if isinstance(duration, (int, float)) else "—"
        rows_html.append(f"""
        <tr class='{status_class}'>
            <td>{c.get('combination_id')}</td>
            <td>{score_str}</td>
            <td>{duration_str}</td>
            <td>{status}</td>
            <td><div class='parameters-cell'>{params_html}</div></td>
            <td><code>{os.path.basename(str(c.get('submission_path') or ''))}</code></td>
        </tr>
        """)

    html = f"""<!DOCTYPE html>
<html lang='en'>
<head>
<meta charset='UTF-8'/>
<title>Grid Search Results - {title}</title>
<style>
body {{ font-family: 'Segoe UI', Arial, sans-serif; background:#f5f5f7; margin:0; padding:20px; }}
.container {{ max-width:1400px; margin:0 auto; background:#fff; padding:30px; border-radius:12px; box-shadow:0 4px 12px rgba(0,0,0,0.07); }}
h1 {{ margin:0 0 10px; }}
.subtitle {{ color:#666; margin:4px 0 12px; }}
.stats-grid {{ display:grid; grid-template-columns:repeat(auto-fit,minmax(220px,1fr)); gap:16px; margin:25px 0; }}
.card {{ background:linear-gradient(135deg,#667eea,#764ba2); color:#fff; padding:16px 18px; border-radius:10px; }}
.card h3 {{ margin:0 0 10px; font-size:1.05em; letter-spacing:0.5px; }}
.metric {{ display:flex; justify-content:space-between; font-size:0.9em; margin:4px 0; }}
.table-wrapper {{ overflow-x:auto; }}
.table-wrapper table {{ width:100%; border-collapse:collapse; }}
th, td {{ padding:8px 10px; font-size:0.8em; }}
th {{ background:#222; color:#fff; position:sticky; top:0; }}
tr:nth-child(even) {{ background:#fafafa; }}
.status-success td {{ border-left:4px solid #2ecc71; }}
.status-failed td {{ border-left:4px solid #e74c3c; }}
.parameters-cell {{ display:flex; flex-wrap:wrap; gap:4px; }}
.param-item {{ background:#eef1f7; padding:2px 6px; border-radius:4px; }}
.score-details {{ font-size:0.75em; line-height:1.2; }}
.score-details div {{ margin:1px 0; }}
footer {{ margin-top:40px; text-align:center; font-size:0.75em; color:#777; }}
</style>
</head>
<body>
<div class='container'>
  <h1>🔍 Grid Search Results</h1>
  <div class='subtitle'>Report ID: {run_id}</div>
  <div class='subtitle'>Generated: {timestamp}</div>
  <div class='stats-grid'>
    <div class='card'>
      <h3>Overview</h3>
      <div class='metric'><span>Total Combinations</span><span>{total}</span></div>
      <div class='metric'><span>Successes</span><span>{successes}</span></div>
      <div class='metric'><span>Failures</span><span>{failures}</span></div>
      <div class='metric'><span>Success Rate</span><span>{(successes/total*100 if total else 0):.1f}%</span></div>
    </div>
    <div class='card'>
      <h3>Top-1 Scores</h3>
      <div class='metric'><span>Best</span><span>{best_top1}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_top1}</span></div>
      <div class='metric'><span>Average</span><span>{avg_top1}</span></div>
    </div>
    <div class='card'>
      <h3>Top-Max Scores</h3>
      <div class='metric'><span>Best</span><span>{best_top_max}</span></div>
      <div class='metric'><span>Worst</span><span>{worst_top_max}</span></div>
      <div class='metric'><span>Average</span><span>{avg_top_max}</span></div>
    </div>
  </div>
  <div class='table-wrapper'>
    <table>
      <thead>
        <tr>
          <th>ID</th><th>Score</th><th>Duration</th><th>Status</th><th>Parameters</th><th>Submission</th>
        </tr>
      </thead>
      <tbody>
        {''.join(rows_html)}
      </tbody>
    </table>
  </div>
  <footer>Implicit Grid Search Report · {timestamp}</footer>
</div>
</body></html>"""
    return html


def write_reports(title: str, run_id: str, combinations: List[Dict[str, Any]], output_prefix: str) -> Dict[str, str]:
    ensure_report_dir()
    html = build_html_report(title, run_id, combinations, output_prefix)
    html_path = os.path.join(REPORT_DIR, f"{output_prefix}.html")
    json_path = os.path.join(REPORT_DIR, f"{output_prefix}.json")
    with open(html_path, 'w', encoding='utf-8') as f:
        f.write(html)
    with open(json_path, 'w', encoding='utf-8') as f:
        json.dump({
            'title': title,
            'run_id': run_id,
            'generated': datetime.datetime.utcnow().isoformat(),
            'combinations': combinations
        }, f, indent=2)
    return {'html': html_path, 'json': json_path}

# ---------------------------------------------------------------------------
# Simple metric extraction from run logs
# ---------------------------------------------------------------------------

def find_latest_run_log(within_seconds: float = 3600) -> Optional[str]:
    from .config import get_run_logs_dir  # local import to avoid cycles
    logs_dir = get_run_logs_dir()
    if not os.path.isdir(logs_dir):
        return None
    now = datetime.datetime.utcnow().timestamp()
    candidates = []
    for fn in os.listdir(logs_dir):
        if not fn.endswith('.json'): continue
        full = os.path.join(logs_dir, fn)
        try:
            mtime = os.path.getmtime(full)
        except OSError:
            continue
        if now - mtime <= within_seconds:
            candidates.append((mtime, full))
    if not candidates:
        return None
    candidates.sort(reverse=True)
    return candidates[0][1]

def extract_score_from_latest_run() -> Optional[float]:
    path = find_latest_run_log()
    if not path:
        return None
    try:
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        # Heuristic fields to try
        for key in ('final_score', 'best_score', 'overall_score'):
            if key in data and isinstance(data[key], (int, float)):
                return float(data[key])
        # Nested possibilities
        overall = data.get('overall_stats') or data.get('overall') or {}
        for k in ('validation_success_rate', 'parsing_success_rate'):
            if k in overall and isinstance(overall[k], (int, float)):
                return float(overall[k])
    except Exception:
        return None
    return None

def calculate_arc_scores(submission_path: str, solution_path: str = None) -> Dict[str, Any]:
    """Calculate ARC evaluation scores from submission file.
    
    Returns:
        Dict with keys: top1_score, top2_score, pixel_acc_top1, pixel_acc_top2, num_test_cases
    """
    if not os.path.exists(submission_path):
        return {"error": "Submission file not found"}
    
    # Default solution paths
    if solution_path is None:
        base_dir = os.path.dirname(os.path.dirname(os.path.dirname(__file__)))
        solution_path = os.path.join(base_dir, "data", "arc-agi-1_evaluation_solutions.json")
    
    if not os.path.exists(solution_path):
        return {"error": "Solution file not found"}
    
    try:
        # Load submission and solutions
        with open(submission_path, 'r') as f:
            submission = json.load(f)
        with open(solution_path, 'r') as f:
            solutions = json.load(f)
        
        # Create mapping from task_N format to hex IDs if needed
        task_id_mapping = {}
        if any(key.startswith('task_') for key in submission.keys()):
            # Load challenges file to get ordered hex IDs
            challenges_path = solution_path.replace('_solutions.json', '_challenges.json')
            if os.path.exists(challenges_path):
                with open(challenges_path, 'r') as f:
                    challenges = json.load(f)
                sorted_hex_ids = sorted(challenges.keys())
                
                for i, hex_id in enumerate(sorted_hex_ids, 1):
                    task_key = f"task_{i}"
                    task_id_mapping[task_key] = hex_id
        
        # Initialize counters
        top1_correct = 0
        top2_correct = 0 
        pixel_acc_top1_total = 0
        pixel_acc_top2_total = 0
        total_pixels = 0
        num_test_cases = 0
        
        for task_id, task_predictions in submission.items():
            # Map task_N format to hex ID if needed
            actual_task_id = task_id_mapping.get(task_id, task_id)
            
            if actual_task_id not in solutions:
                continue
                
            expected_outputs = solutions[actual_task_id]
            
            for test_idx, test_predictions in enumerate(task_predictions):
                if test_idx >= len(expected_outputs):
                    continue
                    
                expected = expected_outputs[test_idx]
                num_test_cases += 1
                
                # Get top 2 attempts
                attempt1 = test_predictions.get('attempt_1', [])
                attempt2 = test_predictions.get('attempt_2', [])
                
                # Check exact matches
                top1_match = (attempt1 == expected)
                top2_match = (attempt1 == expected) or (attempt2 == expected)
                
                if top1_match:
                    top1_correct += 1
                if top2_match:
                    top2_correct += 1
                
                # Calculate pixel accuracy
                if attempt1 and expected:
                    pixels_correct_1 = calculate_pixel_accuracy(attempt1, expected)
                    pixel_acc_top1_total += pixels_correct_1
                    
                if attempt2 and expected:
                    pixels_correct_2 = max(
                        calculate_pixel_accuracy(attempt1, expected),
                        calculate_pixel_accuracy(attempt2, expected)
                    )
                    pixel_acc_top2_total += pixels_correct_2
                
                if expected:
                    total_pixels += count_pixels(expected)
        
        # Calculate final scores
        top1_score = top1_correct / num_test_cases if num_test_cases > 0 else 0
        top2_score = top2_correct / num_test_cases if num_test_cases > 0 else 0
        pixel_acc_top1 = pixel_acc_top1_total / total_pixels if total_pixels > 0 else 0
        pixel_acc_top2 = pixel_acc_top2_total / total_pixels if total_pixels > 0 else 0
        
        return {
            "top1_score": top1_score,
            "top2_score": top2_score, 
            "pixel_acc_top1": pixel_acc_top1,
            "pixel_acc_top2": pixel_acc_top2,
            "num_test_cases": num_test_cases
        }
        
    except Exception as e:
        return {"error": f"Failed to calculate scores: {str(e)}"}

def calculate_pixel_accuracy(predicted, expected):
    """Calculate number of pixels that match between predicted and expected grids."""
    if not predicted or not expected:
        return 0
    
    correct_pixels = 0
    
    for i in range(min(len(predicted), len(expected))):
        pred_row = predicted[i] if i < len(predicted) else []
        exp_row = expected[i] if i < len(expected) else []
        
        for j in range(min(len(pred_row), len(exp_row))):
            if pred_row[j] == exp_row[j]:
                correct_pixels += 1
                
    return correct_pixels

def count_pixels(grid):
    """Count total pixels in a grid."""
    if not grid:
        return 0
    return sum(len(row) for row in grid)

__all__ = [
    'write_reports', 'extract_score_from_latest_run'
]
