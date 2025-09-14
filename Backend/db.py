from sqlalchemy import create_engine, MetaData, Table, Column, Integer, String, Float, Date, JSON
from sqlalchemy.sql import text
import os

DB_URL = os.getenv("DB_URL", "sqlite:///./trends.db")
engine = create_engine(DB_URL, echo=False, future=True)
meta = MetaData()

sales = Table(
    "sales", meta,
    Column("id", Integer, primary_key=True),
    Column("date", Date, nullable=False),
    Column("state", String, nullable=False),
    Column("city", String, nullable=False),
    Column("category", String, nullable=False),
    Column("units_sold", Float, nullable=False),
    Column("price", Float, nullable=True),
    Column("extra", JSON, nullable=True)
)

meta.create_all(engine)

def insert_sales_batch(df):
    """
    df: pandas.DataFrame with columns ['date','state','city','category','units_sold','price']
    """
    with engine.begin() as conn:
        rows = df.to_dict(orient='records')
        conn.execute(sales.insert(), rows)