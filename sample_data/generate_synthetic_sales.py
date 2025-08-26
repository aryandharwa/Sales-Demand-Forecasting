# Generate synthetic daily sales CSV for local testing
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os

os.makedirs("sample_data", exist_ok=True)

start = datetime(2023,1,1)
end = datetime(2024,12,31)
days = (end - start).days + 1
dates = [start + timedelta(days=i) for i in range(days)]

rows = []
np.random.seed(42)
stores = [1,2,3]
products = [101,102,103]

for d in dates:
    weekday = d.weekday()
    for s in stores:
        for p in products:
            # base demand, product/store variation, weekly seasonality, random noise, holiday bump
            base = 20 + (p%100) * 0.1 + s*2
            weekly = 1 + 0.3 * (1 if weekday >=5 else 0)  # slight weekend bump
            noise = np.random.normal(0, 3)
            # simple holiday bump for Jan 1 and Dec 25
            holiday = 1.5 if (d.month==1 and d.day==1) or (d.month==12 and d.day==25) else 1.0
            units = max(0, int((base * weekly + noise) * holiday))
            price = 10 + (p%10) + np.random.normal(0, 0.5)
            rows.append([d.date(), s, p, units, round(price,2)])
df = pd.DataFrame(rows, columns=["sale_date","store_id","product_id","units_sold","price"])
df.to_csv("sample_data/sample_sales.csv", index=False)
print("Wrote sample_data/sample_sales.csv", len(df), "rows")
