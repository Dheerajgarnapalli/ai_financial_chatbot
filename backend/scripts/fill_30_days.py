# backend/scripts/fill_30_days.py
import sqlite3
from datetime import datetime, timedelta
import random

DB_PATH = 'chatbot.db'
categories = ['food', 'groceries', 'shopping', 'travel']
start_date = datetime(2025, 10, 1)

conn = sqlite3.connect(DB_PATH)
cursor = conn.cursor()
cursor.execute("DELETE FROM transactions")  # clear old

for day in range(30):
    date = start_date + timedelta(days=day)
    for cat in categories:
        amount = random.randint(500, 2000)
        cursor.execute(
            "INSERT INTO transactions (user_id, date, category, amount) VALUES (1, ?, ?, ?)",
            (date.strftime("%Y-%m-%d"), cat, amount)
        )
conn.commit()
conn.close()
