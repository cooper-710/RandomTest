"""
webapp.py
==========

A minimal web server implementing a live MLB pitch predictor without
external web frameworks.  The server uses Python’s built‑in
``http.server`` module to handle requests and responds with either
HTML or JSON.  At startup it trains a pitch prediction model on a
small historical dataset; for demonstration purposes it uses August
1st and 2nd, 2023 games.

Usage
-----

Run the server locally with:

```
python webapp.py
```

Then open a browser to ``http://localhost:8000`` to view a simple
dashboard listing current games and the predicted next pitch for each.
Selecting ``?date=YYYY-MM-DD`` in the query string allows you to
request predictions for a specific date.  To obtain a JSON prediction
for a single game, call ``/predict?game_pk=<gamePk>``.

Notes
-----

* The predictions rely on features from the last pitch of the current
  at‑bat and use the last pitch’s zone and speed as proxies for the
  upcoming pitch’s unknown zone and speed.  Consequently the model
  reflects historical tendencies but cannot foresee new sequences.
* This implementation avoids external dependencies such as Flask by
  using the standard library only.
"""

from __future__ import annotations

import json
from datetime import datetime
from urllib.parse import urlparse, parse_qs
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Dict, Any, Optional, List

from mlb_pitch_predictor import (
    fetch_data_for_dates,
    train_pitch_model,
    get_game_pks,
    parse_game,
    predict_next_pitch,
)

# Train model at startup
TRAIN_DATES = ['2023-08-01', '2023-08-02']
print("Training pitch prediction model ...")
data_df = fetch_data_for_dates(TRAIN_DATES)
model_pipeline, model_report = train_pitch_model(data_df, top_n=6, include_future_features=True)
print(f"Model ready. Training accuracy: {model_report.accuracy:.3f}")

def build_context_from_last_pitch(game_pk: int) -> Optional[Dict[str, Any]]:
    """Construct feature context for the next pitch based on the last pitch of the current at‑bat."""
    try:
        game_data = parse_game(game_pk)
    except Exception as exc:
        print(f"Error parsing game {game_pk}: {exc}")
        return None
    if not game_data:
        return None
    last = game_data[-1]
    next_pitch_no = last['pitch_no'] + 1
    context = {
        'balls': last['balls'],
        'strikes': last['strikes'],
        'outs': last['outs'],
        'inning': last['inning'],
        'half_inning': last['half_inning'],
        'pitch_no': next_pitch_no,
        'start_speed': last['start_speed'],
        'pitcher_hand': last['pitcher_hand'],
        'batter_hand': last['batter_hand'],
        'last_type': last['pitch_type'],
        'last_zone': last['zone'],
        'last_speed': last['start_speed'],
        'zone': last['zone'],
    }
    return context

def predict_for_game(game_pk: int) -> Dict[str, Any]:
    """Return prediction dictionary for a given game."""
    ctx = build_context_from_last_pitch(game_pk)
    if ctx is None:
        return {'game_pk': game_pk, 'prediction': None, 'error': 'no pitch data'}
    try:
        pred = predict_next_pitch(model_pipeline, ctx)
        return {'game_pk': game_pk, 'prediction': pred}
    except Exception as exc:
        return {'game_pk': game_pk, 'prediction': None, 'error': str(exc)}

class PitchPredictorHandler(BaseHTTPRequestHandler):
    """HTTP request handler for the pitch predictor webapp."""
    def do_GET(self) -> None:  # noqa: N802 (method name inherited)
        parsed = urlparse(self.path)
        if parsed.path == '/predict':
            params = parse_qs(parsed.query)
            game_pk_vals = params.get('game_pk')
            if not game_pk_vals:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': 'missing game_pk'}).encode())
                return
            try:
                game_pk = int(game_pk_vals[0])
            except ValueError:
                self.send_response(400)
                self.send_header('Content-Type', 'application/json')
                self.end_headers()
                self.wfile.write(json.dumps({'error': 'invalid game_pk'}).encode())
                return
            result = predict_for_game(game_pk)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())
            return
        # Otherwise, render HTML listing games
        params = parse_qs(parsed.query)
        date = params.get('date', [datetime.utcnow().strftime('%Y-%m-%d')])[0]
        try:
            games = get_game_pks(date)
        except Exception:
            games = []
        rows: List[str] = []
        for pk in games:
            result = predict_for_game(pk)
            pred = result.get('prediction')
            pred_display = result.get('error', 'N/A') if pred is None else pred
            row_html = (
                f"<tr><td><a href='/predict?game_pk={pk}'>{pk}</a></td>"
                f"<td>{pred_display}</td></tr>"
            )
            rows.append(row_html)
        html = (
            "<html><head><title>MLB Live Pitch Predictor</title></head><body>"
            f"<h1>MLB Live Pitch Predictions for {date}</h1>"
            "<form method='get'>"
            "Date (YYYY-MM-DD): <input name='date' value='" + date + "'/>"
            "<button type='submit'>Refresh</button></form>"
            "<table border='1' cellpadding='6' cellspacing='0'>"
            "<tr><th>GamePk</th><th>Predicted Next Pitch</th></tr>"
            + "".join(rows) + "</table>"
            "<p>Click a GamePk to obtain a JSON prediction for that game.</p>"
            "</body></html>"
        )
        self.send_response(200)
        self.send_header('Content-Type', 'text/html')
        self.end_headers()
        self.wfile.write(html.encode())

def run_server(port: int = 8000) -> None:
    server_address = ('', port)
    httpd = HTTPServer(server_address, PitchPredictorHandler)
    print(f"Serving on http://localhost:{port}")
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nShutting down server.")
        httpd.server_close()

if __name__ == '__main__':
    run_server(8000)