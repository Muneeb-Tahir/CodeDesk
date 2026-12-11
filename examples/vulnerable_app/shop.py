"""Intentionally vulnerable demo module for the CodeDesk demo. Do NOT use in production."""

import sqlite3
import subprocess

# Fake demo value (not a real credential) so the scanner has a secret to find.
API_TOKEN = "demo-token-not-real-1234567890"


def find_user(conn: sqlite3.Connection, name: str):
    return conn.execute(f"SELECT * FROM users WHERE name = '{name}'").fetchall()


def ping(host: str) -> int:
    return subprocess.run(f"ping -c 1 {host}", shell=True).returncode


def calculate(expression: str):
    return eval(expression)


def add(a: int, b: int) -> int:
    return a + b
