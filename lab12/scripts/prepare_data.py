"""Prepare the source table for the lab from the UCI Bike Sharing dataset.

You do NOT need to run this, `data/rentals.csv` is already in the repository.
It is kept only to document how the file was created.

Data: Fanaee-T, H. (2013). Bike Sharing [Dataset]. UCI Machine Learning Repository.
https://doi.org/10.24432/C5W894 (CC BY 4.0). Download and unpack `hour.csv` first.
"""

import sys

import pandas as pd

df = pd.read_csv(sys.argv[1] if len(sys.argv) > 1 else "hour.csv")

out = pd.DataFrame(
    {
        "ts": pd.to_datetime(df["dteday"]) + pd.to_timedelta(df["hr"], unit="h"),
        "holiday": df["holiday"].astype(bool),
        "workingday": df["workingday"].astype(bool),
        # 1 = clear, 2 = mist / cloudy, 3 = light rain / snow, 4 = heavy rain / snow
        "weather": df["weathersit"],
        # undo the normalization from the original dataset, to get physical units
        "temperature": (df["temp"] * 47 - 8).round(1),
        "humidity": (df["hum"] * 100).round(0).astype(int),
        "windspeed": (df["windspeed"] * 67).round(1),
        "casual": df["casual"],
        "registered": df["registered"],
        "rentals": df["cnt"],
    }
)

# A realistic data quality problem: one day was loaded twice by the upstream system.
duplicated_day = out[out["ts"].dt.date == pd.Timestamp("2011-09-12").date()]
out = pd.concat([out, duplicated_day]).sort_values("ts", kind="stable")

out.to_csv("data/rentals.csv", index=False, date_format="%Y-%m-%d %H:%M:%S")
print(f"Saved {len(out)} rows")
