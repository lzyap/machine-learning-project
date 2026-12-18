import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

load_dotenv()

engine = create_engine(
    URL.create(
        "mysql+pymysql",
        username=os.getenv("DB_USER"),
        password=os.getenv("DB_PASS"),
        host=os.getenv("DB_HOST"),
        port=3306,
        database=os.getenv("DB_NAME"),
        query={"charset": "utf8mb4"},
    )
)

# the company server (only read from it, never write)
company_engine = create_engine(
    URL.create(
        "mysql+pymysql",
        username=os.getenv("ADQLO_USER"),
        password=os.getenv("ADQLO_PASS"),
        host=os.getenv("ADQLO_HOST"),
        port=int(os.getenv("ADQLO_PORT", 3306)),
        database=os.getenv("ADQLO_NAME"),
        query={"charset": "utf8mb4"},
    ),
    pool_pre_ping=True,
    connect_args={"connect_timeout": 30, "read_timeout": 120},
)