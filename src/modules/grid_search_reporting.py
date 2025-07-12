"""
Grid Search Reporting module for ARC Prize 2025 solution.
Creates HTML reports for grid search results with overview and detailed views.
"""

import json
import os
from typing import List, Dict, Optional, Any
from pathlib import Path
from datetime import datetime
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from . import config


def generate_grid_search_html_report(
    grid_search_results: List[Dict],
    output_dir: str = "grid_search_reports",
    report_name: str = None
) -> str:
    """
    Generate HTML report for grid search results.
    
    Args:
        grid_search_results: List of grid search result dictionaries
        output_dir: Directory to save the HTML report
        report_name: Optional name for the report
        
    Returns:
        Path to the generated HTML file
    """
    # Create output directory
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate report name if not provided
    if not report_name:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"grid_search_report_{timestamp}"
    
    # Sort results by score (descending)
    sorted_results = sorted(
        grid_search_results,
        key=lambda x: x.get('metrics', {}).get('score', 0),
        reverse=True
    )
    
    # Calculate summary statistics
    total_combinations = len(sorted_results)
    successful_runs = len([r for r in sorted_results if not r.get('metadata', {}).get('failed', False)])
    failed_runs = total_combinations - successful_runs
    
    if successful_runs > 0:
        best_score = sorted_results[0].get('metrics', {}).get('score', 0)
        worst_score = sorted_results[-1].get('metrics', {}).get('score', 0)
        avg_score = sum(r.get('metrics', {}).get('score', 0) for r in sorted_results) / successful_runs
        
        # Get unique grids tested
        unique_grids = set(r.get('grid_name', 'unknown') for r in sorted_results)
        
        # Calculate total duration
        total_duration = sum(r.get('metadata', {}).get('duration', 0) for r in sorted_results)
        avg_duration = total_duration / total_combinations if total_combinations > 0 else 0
    else:
        best_score = worst_score = avg_score = 0
        unique_grids = set()
        total_duration = avg_duration = 0
    
    # Generate HTML content
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Grid Search Results - {report_name}</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1400px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            border-bottom: 3px solid #FF6B6B;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: #E55353;
            margin: 0;
            font-size: 2.5em;
        }}
        .header .subtitle {{
            color: #666;
            font-size: 1.2em;
            margin: 10px 0 5px 0;
            font-style: italic;
        }}
        .stats-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(300px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .stats-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .stats-card h3 {{
            margin: 0 0 15px 0;
            font-size: 1.3em;
            border-bottom: 2px solid rgba(255, 255, 255, 0.3);
            padding-bottom: 10px;
        }}
        .stats-card .metric {{
            display: flex;
            justify-content: space-between;
            margin: 8px 0;
            font-size: 1.1em;
        }}
        .stats-card .metric .value {{
            font-weight: bold;
        }}
        .performance-stats {{
            background: linear-gradient(135deg, #f093fb 0%, #f5576c 100%);
        }}
        .timing-stats {{
            background: linear-gradient(135deg, #4facfe 0%, #00f2fe 100%);
        }}
        .grid-stats {{
            background: linear-gradient(135deg, #43e97b 0%, #38f9d7 100%);
        }}
        .navigation {{
            position: sticky;
            top: 20px;
            background: white;
            padding: 15px;
            border: 2px solid #FF6B6B;
            border-radius: 10px;
            margin-bottom: 20px;
            box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
        }}
        .navigation a {{
            color: #FF6B6B;
            text-decoration: none;
            margin-right: 15px;
            font-weight: bold;
        }}
        .navigation a:hover {{
            text-decoration: underline;
        }}
        .results-table {{
            width: 100%;
            border-collapse: collapse;
            margin: 20px 0;
            background: white;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .results-table th {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 12px 8px;
            text-align: center;
            font-weight: bold;
            font-size: 0.9em;
        }}
        .results-table td {{
            padding: 10px 6px;
            text-align: center;
            border-bottom: 1px solid #eee;
            font-size: 0.9em;
        }}
        .results-table tr:hover {{
            background-color: #f8f9fa;
        }}
        .results-table .rank-1 {{
            background: linear-gradient(135deg, #FFD700 0%, #FFA500 100%);
            color: #333;
            font-weight: bold;
        }}
        .results-table .rank-2 {{
            background: linear-gradient(135deg, #C0C0C0 0%, #A0A0A0 100%);
            color: #333;
            font-weight: bold;
        }}
        .results-table .rank-3 {{
            background: linear-gradient(135deg, #CD7F32 0%, #B8860B 100%);
            color: white;
            font-weight: bold;
        }}
        .parameters-cell {{
            text-align: left;
            max-width: 300px;
            font-size: 0.8em;
        }}
        .parameters-cell .param-item {{
            margin: 2px 0;
            padding: 2px 4px;
            background: #f0f0f0;
            border-radius: 3px;
            display: inline-block;
            margin-right: 4px;
        }}
        .score-high {{ color: #00b894; font-weight: bold; }}
        .score-medium {{ color: #f39c12; font-weight: bold; }}
        .score-low {{ color: #e74c3c; font-weight: bold; }}
        .status-success {{ color: #00b894; }}
        .status-failed {{ color: #e74c3c; }}
        .grid-badge {{
            display: inline-block;
            padding: 4px 8px;
            background: #4CAF50;
            color: white;
            border-radius: 12px;
            font-size: 0.8em;
            margin: 2px;
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding: 20px;
            border-top: 2px solid #ddd;
            color: #666;
            font-size: 0.9em;
        }}
        .summary-section {{
            margin: 30px 0;
            padding: 20px;
            background: #f8f9fa;
            border-left: 5px solid #FF6B6B;
            border-radius: 0 10px 10px 0;
        }}
        .chart-container {{
            margin: 20px 0;
            text-align: center;
        }}
        .expandable-params {{
            cursor: pointer;
            color: #007bff;
            text-decoration: underline;
        }}
        .expandable-params:hover {{
            color: #0056b3;
        }}
        .param-details {{
            display: none;
            margin-top: 10px;
            padding: 10px;
            background: #f8f9fa;
            border-radius: 5px;
            border: 1px solid #dee2e6;
        }}
        .param-details.show {{
            display: block;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>🔍 Grid Search Results</h1>
            <div class="subtitle">ARC Prize 2025 Solution - Parameter Optimization</div>
            <div class="subtitle">Report: {report_name}</div>
            <div class="subtitle">Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
        </div>
        
        <div class="navigation">
            <a href="#overview">📊 Overview</a>
            <a href="#performance">🏆 Performance</a>
            <a href="#detailed-results">📋 Detailed Results</a>
            <a href="#parameter-analysis">🔬 Parameter Analysis</a>
        </div>
        
        <div id="overview" class="stats-grid">
            <div class="stats-card">
                <h3>📊 Overview</h3>
                <div class="metric">
                    <span>Total Combinations:</span>
                    <span class="value">{total_combinations}</span>
                </div>
                <div class="metric">
                    <span>Successful Runs:</span>
                    <span class="value status-success">{successful_runs}</span>
                </div>
                <div class="metric">
                    <span>Failed Runs:</span>
                    <span class="value status-failed">{failed_runs}</span>
                </div>
                <div class="metric">
                    <span>Success Rate:</span>
                    <span class="value">{(successful_runs/total_combinations*100):.1f}%</span>
                </div>
            </div>
            
            <div class="stats-card performance-stats">
                <h3>🏆 Performance</h3>
                <div class="metric">
                    <span>Best Score:</span>
                    <span class="value">{best_score:.4f}</span>
                </div>
                <div class="metric">
                    <span>Worst Score:</span>
                    <span class="value">{worst_score:.4f}</span>
                </div>
                <div class="metric">
                    <span>Average Score:</span>
                    <span class="value">{avg_score:.4f}</span>
                </div>
                <div class="metric">
                    <span>Score Range:</span>
                    <span class="value">{(best_score - worst_score):.4f}</span>
                </div>
            </div>
            
            <div class="stats-card timing-stats">
                <h3>⏱️ Timing</h3>
                <div class="metric">
                    <span>Total Duration:</span>
                    <span class="value">{total_duration/3600:.2f}h</span>
                </div>
                <div class="metric">
                    <span>Average Duration:</span>
                    <span class="value">{avg_duration/60:.1f}m</span>
                </div>
                <div class="metric">
                    <span>Fastest Run:</span>
                    <span class="value">{min(r.get('metadata', {}).get('duration', 0) for r in sorted_results)/60:.1f}m</span>
                </div>
                <div class="metric">
                    <span>Slowest Run:</span>
                    <span class="value">{max(r.get('metadata', {}).get('duration', 0) for r in sorted_results)/60:.1f}m</span>
                </div>
            </div>
            
            <div class="stats-card grid-stats">
                <h3>🔬 Grid Analysis</h3>
                <div class="metric">
                    <span>Unique Grids:</span>
                    <span class="value">{len(unique_grids)}</span>
                </div>
                <div style="margin-top: 10px;">
                    {"".join([f'<span class="grid-badge">{grid}</span>' for grid in unique_grids])}
                </div>
            </div>
        </div>
        
        <div id="detailed-results" class="summary-section">
            <h2>📋 Detailed Results</h2>
            <table class="results-table">
                <thead>
                    <tr>
                        <th>Rank</th>
                        <th>Grid Name</th>
                        <th>Score</th>
                        <th>Accuracy</th>
                        <th>Duration</th>
                        <th>Parameters</th>
                        <th>Status</th>
                    </tr>
                </thead>
                <tbody>
    """
    
    # Add table rows
    for i, result in enumerate(sorted_results):
        rank = i + 1
        grid_name = result.get('grid_name', 'unknown')
        metrics = result.get('metrics', {})
        metadata = result.get('metadata', {})
        parameters = result.get('parameters', {})
        
        score = metrics.get('score', 0)
        accuracy = metrics.get('accuracy', 0)
        duration = metadata.get('duration', 0)
        failed = metadata.get('failed', False)
        
        # Score styling
        if score >= 0.8:
            score_class = "score-high"
        elif score >= 0.5:
            score_class = "score-medium"
        else:
            score_class = "score-low"
        
        # Rank styling
        rank_class = ""
        if rank == 1:
            rank_class = "rank-1"
        elif rank == 2:
            rank_class = "rank-2"
        elif rank == 3:
            rank_class = "rank-3"
        
        # Status
        status = "✅ Success" if not failed else "❌ Failed"
        status_class = "status-success" if not failed else "status-failed"
        
        # Parameters summary
        param_summary = []
        for key, value in parameters.items():
            if len(str(value)) > 20:
                param_summary.append(f"{key}: {str(value)[:20]}...")
            else:
                param_summary.append(f"{key}: {value}")
        
        param_id = f"params_{i}"
        
        html_content += f"""
                    <tr class="{rank_class}">
                        <td><strong>{rank}</strong></td>
                        <td>{grid_name}</td>
                        <td class="{score_class}">{score:.4f}</td>
                        <td>{accuracy:.4f}</td>
                        <td>{duration/60:.1f}m</td>
                        <td class="parameters-cell">
                            <div class="expandable-params" onclick="toggleParams('{param_id}')">
                                {len(parameters)} parameters ▼
                            </div>
                            <div id="{param_id}" class="param-details">
                                {"<br>".join(param_summary)}
                            </div>
                        </td>
                        <td class="{status_class}">{status}</td>
                    </tr>
        """
    
    html_content += """
                </tbody>
            </table>
        </div>
        
        <div class="footer">
            <p>
                <strong>Grid Search Report</strong><br>
                <em>ARC Prize 2025 Solution</em><br>
                Generated by Grid Search Reporting System
            </p>
        </div>
    </div>
    
    <script>
        function toggleParams(paramId) {
            const element = document.getElementById(paramId);
            element.classList.toggle('show');
            
            const toggle = element.previousElementSibling;
            if (element.classList.contains('show')) {
                toggle.innerHTML = toggle.innerHTML.replace('▼', '▲');
            } else {
                toggle.innerHTML = toggle.innerHTML.replace('▲', '▼');
            }
        }
    </script>
</body>
</html>
    """
    
    # Save HTML file
    html_filename = f"{report_name}.html"
    html_path = os.path.join(output_dir, html_filename)
    
    try:
        with open(html_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"🔍 Grid search report generated: {os.path.abspath(html_path)}")
        return html_path
    except Exception as e:
        print(f"⚠️ Failed to generate grid search report: {e}")
        return None


def generate_grid_search_overview(
    reports_dir: str = "grid_search_reports",
    output_dir: str = "grid_search_reports"
) -> str:
    """
    Generate overview page showing all past grid search reports.
    
    Args:
        reports_dir: Directory containing grid search reports
        output_dir: Directory to save the overview page
        
    Returns:
        Path to the generated overview HTML file
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Find all grid search reports
    reports = []
    if os.path.exists(reports_dir):
        for filename in os.listdir(reports_dir):
            if filename.endswith('.html') and filename.startswith('grid_search_report_'):
                filepath = os.path.join(reports_dir, filename)
                try:
                    # Extract timestamp from filename
                    timestamp_str = filename.replace('grid_search_report_', '').replace('.html', '')
                    timestamp = datetime.strptime(timestamp_str, "%Y%m%d_%H%M%S")
                    
                    # Get file stats
                    stat = os.stat(filepath)
                    file_size = stat.st_size
                    
                    reports.append({
                        'filename': filename,
                        'filepath': filepath,
                        'timestamp': timestamp,
                        'timestamp_str': timestamp.strftime("%Y-%m-%d %H:%M:%S"),
                        'file_size': file_size,
                        'file_size_str': f"{file_size/1024:.1f} KB"
                    })
                except Exception as e:
                    print(f"⚠️ Error parsing report {filename}: {e}")
    
    # Sort reports by timestamp (newest first)
    reports.sort(key=lambda x: x['timestamp'], reverse=True)
    
    # Generate overview HTML
    html_content = f"""
<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Grid Search Reports - Overview</title>
    <style>
        body {{
            font-family: 'Segoe UI', Tahoma, Geneva, Verdana, sans-serif;
            margin: 0;
            padding: 20px;
            background-color: #f5f5f5;
            color: #333;
        }}
        .container {{
            max-width: 1200px;
            margin: 0 auto;
            background-color: white;
            padding: 30px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        }}
        .header {{
            text-align: center;
            border-bottom: 3px solid #4CAF50;
            padding-bottom: 20px;
            margin-bottom: 30px;
        }}
        .header h1 {{
            color: #2E7D32;
            margin: 0;
            font-size: 2.5em;
        }}
        .header .subtitle {{
            color: #666;
            font-size: 1.2em;
            margin: 10px 0 5px 0;
            font-style: italic;
        }}
        .stats-summary {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(250px, 1fr));
            gap: 20px;
            margin-bottom: 30px;
        }}
        .stats-card {{
            background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
            color: white;
            padding: 20px;
            border-radius: 10px;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            text-align: center;
        }}
        .stats-card .number {{
            font-size: 2.5em;
            font-weight: bold;
            margin: 10px 0;
        }}
        .stats-card .label {{
            font-size: 1.1em;
            opacity: 0.9;
        }}
        .reports-grid {{
            display: grid;
            grid-template-columns: repeat(auto-fit, minmax(350px, 1fr));
            gap: 20px;
            margin-top: 30px;
        }}
        .report-card {{
            background: white;
            border: 2px solid #ddd;
            border-radius: 10px;
            overflow: hidden;
            box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
            transition: transform 0.2s ease;
        }}
        .report-card:hover {{
            transform: translateY(-5px);
            box-shadow: 0 8px 15px rgba(0, 0, 0, 0.2);
        }}
        .report-header {{
            background: linear-gradient(135deg, #74b9ff, #0984e3);
            color: white;
            padding: 15px;
            cursor: pointer;
        }}
        .report-header h3 {{
            margin: 0;
            font-size: 1.2em;
        }}
        .report-header .timestamp {{
            font-size: 0.9em;
            opacity: 0.9;
            margin-top: 5px;
        }}
        .report-stats {{
            padding: 15px;
            background: #f8f9fa;
        }}
        .report-stats .stat {{
            display: flex;
            justify-content: space-between;
            margin: 8px 0;
        }}
        .report-stats .stat .label {{
            font-weight: bold;
            color: #666;
        }}
        .recent {{
            border-color: #4CAF50;
        }}
        .recent .report-header {{
            background: linear-gradient(135deg, #4CAF50, #45a049);
        }}
        .footer {{
            text-align: center;
            margin-top: 40px;
            padding: 20px;
            border-top: 2px solid #ddd;
            color: #666;
            font-size: 0.9em;
        }}
        .empty-state {{
            text-align: center;
            padding: 60px 20px;
            color: #666;
        }}
        .empty-state h2 {{
            color: #999;
            margin-bottom: 20px;
        }}
        .empty-state p {{
            font-size: 1.1em;
            line-height: 1.6;
        }}
    </style>
</head>
<body>
    <div class="container">
        <div class="header">
            <h1>📊 Grid Search Reports</h1>
            <div class="subtitle">ARC Prize 2025 Solution - Overview</div>
            <div class="subtitle">Generated: {datetime.now().strftime("%Y-%m-%d %H:%M:%S")}</div>
        </div>
        
        <div class="stats-summary">
            <div class="stats-card">
                <div class="number">{len(reports)}</div>
                <div class="label">Total Reports</div>
            </div>
            <div class="stats-card">
                <div class="number">{len([r for r in reports if (datetime.now() - r['timestamp']).days < 7])}</div>
                <div class="label">Recent Reports</div>
            </div>
            <div class="stats-card">
                <div class="number">{sum(r['file_size'] for r in reports)/1024/1024:.1f} MB</div>
                <div class="label">Total Storage</div>
            </div>
        </div>
    """
    
    if reports:
        html_content += '<div class="reports-grid">'
        for i, report in enumerate(reports):
            # Mark recent reports (within last 24 hours)
            is_recent = (datetime.now() - report['timestamp']).days < 1
            recent_class = "recent" if is_recent else ""
            
            html_content += f"""
            <div class="report-card {recent_class}">
                <div class="report-header" onclick="window.open('{report['filename']}', '_blank')">
                    <h3>Report #{len(reports) - i}</h3>
                    <div class="timestamp">{report['timestamp_str']}</div>
                </div>
                <div class="report-stats">
                    <div class="stat">
                        <span class="label">File Size:</span>
                        <span>{report['file_size_str']}</span>
                    </div>
                    <div class="stat">
                        <span class="label">Age:</span>
                        <span>{(datetime.now() - report['timestamp']).days} days</span>
                    </div>
                    <div class="stat">
                        <span class="label">Status:</span>
                        <span>{'🟢 Recent' if is_recent else '⚪ Archived'}</span>
                    </div>
                </div>
            </div>
            """
        html_content += '</div>'
    else:
        html_content += """
        <div class="empty-state">
            <h2>No Grid Search Reports Found</h2>
            <p>
                No grid search reports have been generated yet.<br>
                Run a grid search experiment to generate your first report.
            </p>
        </div>
        """
    
    html_content += """
        <div class="footer">
            <p>
                <strong>Grid Search Overview</strong><br>
                <em>ARC Prize 2025 Solution</em><br>
                Auto-refreshes every 60 seconds
            </p>
        </div>
    </div>
    
    <script>
        // Auto-refresh every 60 seconds
        setTimeout(function() {
            location.reload();
        }, 60000);
    </script>
</body>
</html>
    """
    
    # Save overview HTML file
    overview_path = os.path.join(output_dir, "grid_search_overview.html")
    
    try:
        with open(overview_path, 'w', encoding='utf-8') as f:
            f.write(html_content)
        print(f"📊 Grid search overview generated: {os.path.abspath(overview_path)}")
        return overview_path
    except Exception as e:
        print(f"⚠️ Failed to generate grid search overview: {e}")
        return None


def save_grid_search_results(
    grid_search_instance,
    output_dir: str = "grid_search_reports",
    report_name: str = None
) -> tuple:
    """
    Save grid search results and generate HTML report.
    
    Args:
        grid_search_instance: GridSearch instance with results
        output_dir: Directory to save results
        report_name: Optional name for the report
        
    Returns:
        Tuple of (json_path, html_path, overview_path)
    """
    os.makedirs(output_dir, exist_ok=True)
    
    # Generate report name if not provided
    if not report_name:
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        report_name = f"grid_search_report_{timestamp}"
    
    # Save JSON results
    json_path = os.path.join(output_dir, f"{report_name}.json")
    try:
        with open(json_path, 'w', encoding='utf-8') as f:
            json.dump(grid_search_instance.results, f, indent=2, default=str)
        print(f"💾 Grid search results saved: {os.path.abspath(json_path)}")
    except Exception as e:
        print(f"⚠️ Failed to save grid search results: {e}")
        json_path = None
    
    # Generate HTML report
    html_path = generate_grid_search_html_report(
        grid_search_instance.results,
        output_dir,
        report_name
    )
    
    # Generate overview page
    overview_path = generate_grid_search_overview(output_dir, output_dir)
    
    return json_path, html_path, overview_path