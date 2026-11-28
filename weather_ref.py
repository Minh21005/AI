import requests
import pandas as pd

url = "https://archive-api.open-meteo.com/v1/archive"
params = {
    "latitude": 21.013,
    "longitude": 105.527,
    "start_date": "2026-05-31",
    "end_date": "2026-08-06",
    "hourly": [
        "temperature_2m",        # Nhiệt độ (°C)
        "relative_humidity_2m",  # Độ ẩm (%)
        "wind_speed_10m",        # Tốc độ gió (m/s)
        "precipitation",         # Lượng mưa (mm)
        "shortwave_radiation"    # Bức xạ mặt trời (W/m²)
    ],
    "wind_speed_unit": "ms",
    "timezone": "Asia/Bangkok"
}

res = requests.get(url, params=params).json()
df_ref = pd.DataFrame(res["hourly"])
df_ref.to_csv("hoalac_ref_2026_0531_0806.csv", index=False)
print(df_ref.describe())
