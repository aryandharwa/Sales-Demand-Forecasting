from sqlalchemy import create_engine
import pandas as pd
from .config import DB_URL

_engine = None

def get_engine():
    global _engine
    if _engine is None:
        _engine = create_engine(DB_URL, connect_args={"check_same_thread": False} if DB_URL.startswith("sqlite") else {})
    return _engine

def run_query(sql: str, params: dict = None):
    engine = get_engine()
    return pd.read_sql(sql, con=engine, params=params or {})
