import os
import requests
import pandas as pd
from sklearn.linear_model import Ridge

LAT, LON = 21.0285, 105.8542
START_DATE, END_DATE = "20260531", "20260806"
CACHE_FILE = "nasa_power.csv"

def get_nasa_power_hourly(lat, lon, start, end, cache_file):
    if os.path.exists(cache_file):
        return pd.read_csv(cache_file, parse_dates=["Datetime"], index_col="Datetime")

    url = "https://power.larc.nasa.gov/api/temporal/hourly/point"
    params = {
        "parameters": "T2M,RH2M,ALLSKY_SFC_SW_DWN,WS2M,PRECTOTCORR",
        "community": "RE",
        "longitude": lon,
        "latitude": lat,
        "start": start,
        "end": end,
        "format": "JSON",
        "time-standard": "LST",
    }
    r = requests.get(url, params=params, timeout=60)
    r.raise_for_status()
    data = r.json()["properties"]["parameter"]

    df_nasa = pd.DataFrame(data)
    df_nasa.index = pd.to_datetime(df_nasa.index, format="%Y%m%d%H")
    df_nasa.index.name = "Datetime"

    df_nasa = df_nasa.replace(-999.0, pd.NA).astype(float)
    df_nasa.to_csv(cache_file)
    return df_nasa

df_nasa = get_nasa_power_hourly(LAT, LON, START_DATE, END_DATE, CACHE_FILE)
print(df_nasa.head())
