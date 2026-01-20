from __future__ import annotations
import os
import json
import uuid
from typing import Any, Dict, Optional
import psycopg2

def pg_dsn() -> str:
    host = os.getenv('PGHOST', 'postgres')
    port = os.getenv('PGPORT', '5432')
    db = os.getenv('PGDATABASE', 'meta')
    user = os.getenv('PGUSER', 'student_409879')
    password = os.getenv('PGPASSWORD', '409879')
    return f'host={host} port={port} dbname={db} user={user} password={password}'

def start_run(model_name: str, params: Dict[str, Any], data_source: str, notes: str='') -> str:
    run_id = str(uuid.uuid4())
    with psycopg2.connect(pg_dsn()) as con, con.cursor() as cur:
        cur.execute('\n            INSERT INTO experiments.runs(run_id, model_name, params, data_source, notes)\n            VALUES (%s, %s, %s::jsonb, %s, %s)\n            ', (run_id, model_name, json.dumps(params, ensure_ascii=False), data_source, notes))
    return run_id

def end_run(run_id: str, status: str) -> None:
    with psycopg2.connect(pg_dsn()) as con, con.cursor() as cur:
        cur.execute('\n            UPDATE experiments.runs\n            SET finished_at = NOW(), status = %s\n            WHERE run_id = %s\n            ', (status, run_id))

def log_metrics(run_id: str, split: str, epoch: Optional[int], loss: float, accuracy: float, f1_macro: Optional[float]=None) -> None:
    with psycopg2.connect(pg_dsn()) as con, con.cursor() as cur:
        cur.execute('\n            INSERT INTO experiments.metrics(run_id, epoch, split, loss, accuracy, f1_macro)\n            VALUES (%s, %s, %s, %s, %s, %s)\n            ', (run_id, epoch, split, loss, accuracy, f1_macro))
