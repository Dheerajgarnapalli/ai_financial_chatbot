import pandas as pd
from sklearn.linear_model import LinearRegression
import pickle
import sqlite3

DB_PATH = 'chatbot.db'

# Load transaction data
conn = sqlite3.connect(DB_PATH)
df = pd.read_sql_query("SELECT * FROM transactions", conn)
conn.close()

# Prepare dataset: sum by day per category
df['date'] = pd.to_datetime(df['date'])
df_group = df.groupby(['date','category']).sum().reset_index()

# Encode categories
df_group = pd.get_dummies(df_group, columns=['category'])

# X = day number, y = spending per category
df_group['day'] = df_group['date'].dt.day
X = df_group[['day']]
y = df_group.drop(columns=['date','day'])

# Train model
model = LinearRegression()
model.fit(X, y)

# Save model
with open('models/spending_model.pkl','wb') as f:
    pickle.dump(model, f)

print("✅ Spending prediction model trained!")
