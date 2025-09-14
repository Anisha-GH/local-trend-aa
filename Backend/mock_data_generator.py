import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from db import insert_sales_batch

# Base cities
cities = [
    ("Kolkata","West Bengal"), ("Mumbai","Maharashtra"), ("Delhi","Delhi"),
    ("Bengaluru","Karnataka"), ("Chennai","Tamil Nadu"), ("Jaipur","Rajasthan")
]

# Generate many categories (e.g., 200 items)
categories = ["saree","lehenga","kurta","jacket","raincoat","sports_shoes","sneakers","tshirt","sandals","partywear"]

def gen(start="2023-01-01", days=600):
    start = datetime.fromisoformat(start)
    rows = []
    for i in range(days):
        d = start + timedelta(days=i)
        for city, state in cities:
            for cat in categories:
                base = np.random.randint(5, 20)  # random base demand
                month = d.month
                mult = 1.0
                # Apply seasonality for certain items
                if "saree" in cat or "lehenga" in cat:
                    if month in [10, 11]:  # Durga Puja + Diwali
                        mult = 2.5
                if "kurta" in cat or "sherwani" in cat:
                    if month in [8, 9, 10, 11]:  # Navratri + wedding season
                        mult = 2.0
                if "raincoat" in cat or "umbrella" in cat or "waterproof" in cat:
                    if month in [6, 7, 8]:  # monsoon
                        mult = 3.0
                if "jacket" in cat or "sweater" in cat or "hoodie" in cat:
                    if month in [12, 1]:  # winter
                        mult = 2.0
                if "tshirt" in cat or "shorts" in cat:
                    if month in [4, 5, 6]:  # summer
                        mult = 1.8
                if "sports_shoes" in cat:
                    if month in [1]:  # fitness new year resolution
                        mult = 1.5
                if "partywear" in cat or "dress" in cat:
                    if month in [12]:  # Christmas & New Year
                        mult = 2.2
                noise = np.random.poisson(base * mult)
                rows.append({
                    "date": d.date(),
                    "state": state,
                    "city": city,
                    "category": cat,
                    "units_sold": int(noise),
                    "price": float(np.random.randint(200, 2000))  # random price
                })
    df = pd.DataFrame(rows)
    insert_sales_batch(df)
    return df

if __name__ == "__main__":
    print("Generating mock data with ~2M rows ...")
    df = gen()
    print("Inserted rows:", len(df))
