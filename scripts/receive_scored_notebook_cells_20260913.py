#!/usr/bin/env python3
"""Local-only receiver for the authenticated, rendered Kaggle v2 code cells."""
from __future__ import annotations

from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from pathlib import Path


DEST = Path('/media/jcole75/8T/arc2026-runs/kaggle_best32_baseline_recovery_20260913/rendered_v2_cells')
ALLOWED = {0, 2, 4, 6, 8, 10, 12, 14}


class Handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path != '/':
            self.send_error(404)
            return
        body = b'<!doctype html><title>Local notebook recovery</title><form method="post" action="/ingest"><label>Cell index <input name="index"></label><textarea name="text"></textarea><button type="submit">Save cell</button></form>'
        self.send_response(200)
        self.send_header('Content-Type', 'text/html; charset=utf-8')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_POST(self):
        if self.path != '/ingest':
            self.send_error(404)
            return
        length = int(self.headers.get('Content-Length', '0'))
        if length <= 0 or length > 500000:
            self.send_error(413)
            return
        from urllib.parse import parse_qs
        fields = parse_qs(self.rfile.read(length).decode('utf-8'), keep_blank_values=True)
        try:
            index = int(fields['index'][0])
            content = fields['text'][0]
        except (KeyError, ValueError, IndexError):
            self.send_error(400)
            return
        if index not in ALLOWED or not content.strip() or len(content) > 100000:
            self.send_error(400)
            return
        if index != 14 and not content.startswith('%%writefile '):
            self.send_error(400)
            return
        DEST.mkdir(parents=True, exist_ok=True)
        target = DEST / f'cell_{index:02d}.txt'
        try:
            with target.open('x', encoding='utf-8') as handle:
                handle.write(content)
        except FileExistsError:
            self.send_error(409)
            return
        import hashlib
        receipt = {'index': index, 'characters': len(content),
                   'sha256': hashlib.sha256(content.encode()).hexdigest(),
                   'source': 'rendered authenticated Kaggle version-2 notebook code cell'}
        (DEST / f'cell_{index:02d}.receipt.json').write_text(json.dumps(receipt, indent=2) + '\n')
        body = json.dumps(receipt).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


if __name__ == '__main__':
    HTTPServer(('127.0.0.1', 8812), Handler).serve_forever()
