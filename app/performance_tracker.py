"""Local event log for inspection experiments. No images, prompts or API keys are stored."""
import sqlite3
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
DATABASE = Path(__file__).resolve().parent / 'inspection_performance.sqlite3'
FIELDS = {
    'event_id': 'TEXT PRIMARY KEY', 'recorded_at_utc': 'TEXT NOT NULL',
    'stage': 'TEXT NOT NULL', 'user_id': 'INTEGER', 'image_sha256': 'TEXT',
    'image_identifier': 'TEXT', 'assessment_id': 'TEXT', 'inspection_run_id': 'TEXT',
    'is_simulated': 'INTEGER', 'status': 'TEXT', 'priority': 'TEXT',
    'decision': 'TEXT', 'human_review_required': 'INTEGER', 'llm_requested': 'INTEGER',
    'llm_status': 'TEXT', 'api_attempted': 'INTEGER', 'api_status': 'TEXT',
    'model': 'TEXT', 'error_code': 'TEXT', 'error_type': 'TEXT',
    'segmentation_seconds': 'REAL', 'uncertainty_seconds': 'REAL',
    'assessment_seconds': 'REAL', 'graph_seconds': 'REAL', 'llm_latency_seconds': 'REAL',
    'input_tokens': 'INTEGER', 'output_tokens': 'INTEGER', 'thinking_tokens': 'INTEGER',
    'total_tokens': 'INTEGER', 'model_experiment': 'TEXT', 'device': 'TEXT',
    'policy_sha256': 'TEXT',
}
def initialize(connection):
    """
    Creates the performance_events table using the fields defined in FIELDS 
    if it doesn't already exist.
    """
    columns = ', '.join(f'{name} {kind}' for name, kind in FIELDS.items())
    connection.execute(f'CREATE TABLE IF NOT EXISTS performance_events ({columns})')
def record_event(stage, *, database=DATABASE, **values):
    """
    Append one event per explicit operation and never per Streamlit rerun.
    Return the event ID of the newly saved record
    """
    row = dict(event_id=str(uuid4()), recorded_at_utc=datetime.now(timezone.utc).isoformat(),
               stage=stage, **values)
    unknown = set(row) - FIELDS.keys()
    if unknown:
        raise ValueError(f'Unknown performance fields: {sorted(unknown)}')
    with sqlite3.connect(database, timeout=10) as connection:
        initialize(connection)
        connection.execute(
            f"INSERT INTO performance_events ({', '.join(row)}) VALUES ({', '.join('?' for _ in row)})",
            tuple(row.values()),
        )
    return row['event_id']

def read_events(*, user_id=None, database=DATABASE):
    """
    Fetches performance events from the database and optionally filtering them by user ID
    and returns the matching records as a list of dictionaries ordered by their recorded time.
    """
    with sqlite3.connect(database, timeout=10) as connection:
        connection.row_factory = sqlite3.Row
        initialize(connection)
        query = 'SELECT * FROM performance_events'
        args = ()
        if user_id is not None:
            query += ' WHERE user_id = ?'
            args = (user_id,)
        return [dict(row) for row in connection.execute(query + ' ORDER BY recorded_at_utc', args)]
