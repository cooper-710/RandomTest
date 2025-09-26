"""
mlb_pitch_predictor.py
=======================

This module implements a simple machine‑learning based pitch predictor for
Major League Baseball (MLB) games.  It relies solely on the public MLB
Stats API (``https://statsapi.mlb.com``) and does not require any third
party libraries beyond the Python standard library, ``requests`` for HTTP
access and ``scikit‑learn`` and ``pandas`` for data handling and
modelling.

Overview
--------

The predictor works by downloading play‑by‑play data for a set of games,
extracting useful features from each pitch event, and training a
classification model to predict the next pitch type.  The model used
here is a random forest classifier which balances interpretability and
accuracy; it does not require heavy tuning to achieve reasonable
performance.

The core steps are:

1. **Fetch Data** – Retrieve game IDs (``gamePk``) for one or more dates
   using the schedule endpoint.  Then download the live game feed for
   each game and iterate through all play events to extract pitch
   features.
2. **Pre‑process** – Convert categorical fields to numeric via one‑hot
   encoding, group rare pitch types into an ``OTHER`` category and
   separate features from the target variable.
3. **Train Model** – Split the data into training and validation sets,
   build a ``scikit‑learn`` pipeline to one‑hot encode features and fit
   a random forest classifier, then evaluate performance.
4. **Predict** – Use the trained model to predict the next pitch type
   from a dictionary of feature values.

The module is designed to be used either programmatically by importing
the functions below or from the command line via the ``__main__`` block
to perform a quick training run on a single day’s worth of games.

Example usage:

>>> from mlb_pitch_predictor import fetch_data_for_dates, train_pitch_model
>>> df = fetch_data_for_dates(['2023-08-01'])
>>> pipeline, report = train_pitch_model(df)
>>> print(report['accuracy'])

"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import List, Dict, Tuple, Optional

import requests
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score


logger = logging.getLogger(__name__)


def get_game_pks(date_str: str) -> List[int]:
    """Return a list of ``gamePk`` identifiers for MLB games on a given date.

    Parameters
    ----------
    date_str : str
        A date string in ``YYYY-MM-DD`` format.

    Returns
    -------
    List[int]
        List of game primary keys for the specified date.
    """
    url = f"https://statsapi.mlb.com/api/v1/schedule?date={date_str}&sportId=1"
    data = requests.get(url).json()
    return [game['gamePk'] for date_info in data.get('dates', []) for game in date_info.get('games', [])]


def parse_game(game_pk: int) -> List[Dict[str, object]]:
    """Extract pitch events and context from a single MLB game.

    Each returned dictionary represents one pitch and includes
    contextual information such as the count, inning, pitcher/batter
    handedness, previous pitch type, previous zone and speed.

    Parameters
    ----------
    game_pk : int
        MLB ``gamePk`` identifier.

    Returns
    -------
    List[Dict[str, object]]
        A list of pitch event records.
    """
    url = f"https://statsapi.mlb.com/api/v1.1/game/{game_pk}/feed/live"
    data = requests.get(url).json()
    events: List[Dict[str, object]] = []
    plays = data.get('liveData', {}).get('plays', {}).get('allPlays', [])
    for play in plays:
        about = play.get('about', {})
        inning = about.get('inning', 0)
        half_inning = 0 if about.get('halfInning') == 'top' else 1
        matchup = play.get('matchup', {})
        pitcher_hand = 0 if matchup.get('pitchHand', {}).get('code') == 'R' else 1
        batter_hand = 0 if matchup.get('batSide', {}).get('code') == 'R' else 1
        prev_type: str = 'None'
        prev_zone: int = 0
        prev_speed: float = 0.0
        for ev in play.get('playEvents', []):
            # Only consider pitches; non‑pitch events (e.g. pickoffs) are ignored
            if not ev.get('isPitch'):
                continue
            details = ev.get('details', {})
            pitch_data = ev.get('pitchData', {})
            count_info = ev.get('count', {})
            # Extract current pitch type; some events may lack a type
            pitch_type = 'UNK'
            if 'type' in details and details['type']:
                pitch_type = details['type'].get('code', 'UNK')
            # Zone information: 0 indicates unknown or outside typical zones (1–14)
            zone = int(pitch_data.get('zone', 0) or 0)
            start_speed = float(pitch_data.get('startSpeed') or 0.0)
            balls = int(count_info.get('balls', 0) or 0)
            strikes = int(count_info.get('strikes', 0) or 0)
            outs = int(count_info.get('outs', 0) or 0)
            pitch_no = int(ev.get('pitchNumber', 0) or 0)
            events.append({
                'pitch_type': pitch_type,
                'balls': balls,
                'strikes': strikes,
                'outs': outs,
                'inning': inning,
                'half_inning': half_inning,
                'pitch_no': pitch_no,
                'start_speed': start_speed,
                'pitcher_hand': pitcher_hand,
                'batter_hand': batter_hand,
                'last_type': prev_type,
                'last_zone': prev_zone,
                'last_speed': prev_speed,
                'zone': zone,
            })
            # Update previous pitch context for this at‑bat
            prev_type = pitch_type
            prev_zone = zone
            prev_speed = start_speed
    return events


def fetch_data_for_dates(dates: List[str]) -> pd.DataFrame:
    """Fetch pitch events for a list of dates and return as a DataFrame.

    Parameters
    ----------
    dates : List[str]
        List of date strings in ``YYYY-MM-DD`` format.

    Returns
    -------
    pandas.DataFrame
        DataFrame containing one row per pitch with features and the
        original ``pitch_type``.  Rare pitch types will later be
        consolidated in the training function.
    """
    all_events: List[Dict[str, object]] = []
    for date_str in dates:
        logger.info("Fetching games for %s", date_str)
        try:
            pks = get_game_pks(date_str)
        except Exception as exc:
            logger.error("Failed to fetch schedule for %s: %s", date_str, exc)
            continue
        for pk in pks:
            try:
                events = parse_game(pk)
                all_events.extend(events)
            except Exception as exc:
                logger.warning("Failed to parse game %s: %s", pk, exc)
                continue
    df = pd.DataFrame(all_events)
    return df


@dataclass
class ModelReport:
    """Simple container for model evaluation metrics."""
    accuracy: float
    classification_report: str


def train_pitch_model(
    df: pd.DataFrame,
    top_n: int = 6,
    include_future_features: bool = True,
) -> Tuple[Pipeline, ModelReport]:
    """Train a random forest pitch predictor from the provided DataFrame.

    By default the model includes pitch features that are only known
    *after* the pitch is thrown (current zone and start speed).  When
    building a predictor intended for real‑time use, set
    ``include_future_features=False`` to exclude those fields.

    The model groups all pitch types outside of the ``top_n`` most
    frequent into an ``OTHER`` class.  It uses features such as the
    current count, inning context, pitch number, pitcher/batter
    handedness, and the last pitch’s type and zone.  Optionally,
    ``zone`` and ``start_speed`` of the current pitch can be included,
    but these are not available ahead of time when predicting live.

    Parameters
    ----------
    df : pandas.DataFrame
        DataFrame returned by ``fetch_data_for_dates``.  Must contain
        columns described in ``parse_game``.
    top_n : int, optional
        Number of most common pitch types to model explicitly.  Any
        remaining pitch types are assigned the label ``'OTHER'``.
    include_future_features : bool, optional
        Whether to include ``start_speed`` and ``zone`` (features only
        known after the pitch) when training.  Set to ``False`` for
        real‑time models.

    Returns
    -------
    Tuple[Pipeline, ModelReport]
        The fitted ``scikit‑learn`` pipeline and a report with
        accuracy and full classification metrics.
    """
    if df.empty:
        raise ValueError("Training data is empty; cannot build model.")

    df = df.copy()
    # Identify top N pitch types by frequency and group others
    top_types = df['pitch_type'].value_counts().nlargest(top_n).index.tolist()
    df['target'] = df['pitch_type'].apply(lambda x: x if x in top_types else 'OTHER')
    # Choose feature columns
    feature_cols = [
        'balls', 'strikes', 'outs', 'inning', 'half_inning', 'pitch_no',
        'pitcher_hand', 'batter_hand', 'last_type', 'last_zone', 'last_speed',
    ]
    # Optionally include features that are only known after the pitch
    if include_future_features:
        feature_cols.extend(['start_speed', 'zone'])
    X = df[feature_cols]
    y = df['target']
    # One-hot encode last_type (categorical) and pass through numeric columns
    categorical_cols = ['last_type']
    preprocessor = ColumnTransformer(
        transformers=[('cat', OneHotEncoder(handle_unknown='ignore'), categorical_cols)],
        remainder='passthrough',
    )
    model = RandomForestClassifier(n_estimators=75, max_depth=12, random_state=42)
    pipeline = Pipeline([
        ('preprocessor', preprocessor),
        ('model', model),
    ])
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    pipeline.fit(X_train, y_train)
    y_pred = pipeline.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    rep = classification_report(y_test, y_pred)
    return pipeline, ModelReport(accuracy=acc, classification_report=rep)


def predict_next_pitch(pipeline: Pipeline, context: Dict[str, object]) -> str:
    """Predict the next pitch type given the current context.

    Parameters
    ----------
    pipeline : sklearn.pipeline.Pipeline
        A trained pipeline returned from ``train_pitch_model``.
    context : Dict[str, object]
        A dictionary of feature values for a single pitch.  It must
        include the same keys used during training (see ``feature_cols``
        in ``train_pitch_model``) except for ``last_type`` which should
        be a string and ``last_zone`` which should be an integer.

    Returns
    -------
    str
        Predicted pitch type label.
    """
    # Put context into DataFrame with one row
    df_context = pd.DataFrame([context])
    # Predict returns an array; take first element
    return pipeline.predict(df_context)[0]


def _demo(date: str = '2023-08-01') -> None:
    """Run a quick demonstration by training on a single date and reporting metrics.

    This function is executed when running the module directly.  It
    downloads the specified date’s games, trains the model and prints
    summary information.  Users can customise the date by passing a
    ``--date`` argument on the command line.

    Parameters
    ----------
    date : str, optional
        Date string (``YYYY-MM-DD``) to fetch games from.  Defaults to
        ``2023-08-01``.
    """
    logger.info("Starting demo training for %s", date)
    df = fetch_data_for_dates([date])
    if df.empty:
        logger.error("No data found for %s", date)
        return
    pipeline, report = train_pitch_model(df)
    print(f"Trained on {len(df)} pitch events from {date}")
    print(f"Accuracy: {report.accuracy:.3f}")
    print("Classification report:\n", report.classification_report)


if __name__ == '__main__':
    import argparse
    logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')
    parser = argparse.ArgumentParser(description="MLB Live Pitch Predictor demo")
    parser.add_argument('--date', type=str, default='2023-08-01', help='Date (YYYY-MM-DD) to train on')
    args = parser.parse_args()
    _demo(args.date)