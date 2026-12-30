import os
from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.engine import URL

load_dotenv()


def connect(name, **options):  # reads NAME_USER, NAME_PASS, ... from .env
    env = lambda key: os.getenv(f"{name}_{key}")
    url = URL.create("mysql+pymysql", env("USER"), env("PASS"), env("HOST"), int(env("PORT") or 3306), env("NAME"), {"charset": "utf8mb4"})
    return create_engine(url, **options)


engine = connect("DB")
# the company server (only read from it, never write)
company_engine = connect("ADQLO", pool_pre_ping=True, connect_args={"connect_timeout": 30, "read_timeout": 120})
