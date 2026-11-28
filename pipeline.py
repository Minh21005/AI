import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

# ==============================================================================
# CẤU HÌNH ĐƯỜNG DẪN FILE
# ==============================================================================
RAW_PATH = "1_firebase_raw_data.csv"
REF_PATH = "hoalac_ref_2026_0531_0806.csv"
NASA_PATH = "nasa_power.csv"

OUT_CLEAN_PATH = "2_cleaned_hourly_v2.csv"
OUT_IMPUTED_PATH = "3_imputed_hourly_v2.csv"

# ==============================================================================
# BƯỚC 1: ĐỌC DỮ LIỆU GỐC & THAM CHIẾU
# ==============================================================================
raw = pd.read_csv(RAW_PATH)
ref = pd.read_csv(REF_PATH)
nasa = pd.read_csv(NASA_PATH)

raw["Datetime"] = pd.to_datetime(raw["Date"] + " " + raw["Time"])
raw = raw.sort_values("Datetime").drop_duplicates(subset=["Datetime"]).reset_index(drop=True)

ref["Datetime"] = pd.to_datetime(ref["time"])
nasa["Datetime"] = pd.to_datetime(nasa["Datetime"])

# ==============================================================================
# BƯỚC 2: LÀM SẠCH MÃ LỖI TRONG NASA POWER (PRECTOTCORR = 990.0, < 0, ...)
# ==============================================================================
nasa_cols = ["T2M", "RH2M", "ALLSKY_SFC_SW_DWN", "WS2M", "PRECTOTCORR"]
for col in nasa_cols:
    nasa.loc[nasa[col] < 0, col] = np.nan

# Lượng mưa theo giờ > 200 mm/h là mã lỗi (vd: 990.0 ngày 2026-07-02 00h-06h)
nasa.loc[nasa["PRECTOTCORR"] > 200.0, "PRECTOTCORR"] = np.nan
nasa[nasa_cols] = nasa[nasa_cols].interpolate(method="linear", limit_direction="both")

# ==============================================================================
# BƯỚC 3: PHÁT HIỆN & LOẠI BẤT THƯỜNG CẤP 1 PHÚT (RAW LEVEL)
# ==============================================================================
raw_clean = raw.copy()

# Cảm biến nhiệt-ẩm bị treo đồng thời (Nhiet_Do vọt 181.2°C và Do_Am ghim 100%)
sensor_hung = (raw["Nhiet_Do"] > 50.0) & (raw["Do_Am"] >= 99.9)

raw_clean.loc[(raw["Nhiet_Do"] < 10.0) | (raw["Nhiet_Do"] > 42.0), "Nhiet_Do"] = np.nan
raw_clean.loc[(raw["Do_Am"] < 15.0) | (raw["Do_Am"] > 100.0) | sensor_hung, "Do_Am"] = np.nan
raw_clean.loc[(raw["Buc_Xa"] < 0.0) | (raw["Buc_Xa"] > 1200.0), "Buc_Xa"] = np.nan
raw_clean.loc[(raw["Gio"] < 0.0) | (raw["Gio"] > 20.0), "Gio"] = np.nan

# Xử lý riêng Lượng mưa (dạng bộ đếm tích lũy -> lấy sai phân từng phút)
mua_valid = raw["Mua"].where((raw["Mua"] >= 0.0) & (raw["Mua"] <= 200.0))
mua_diff = mua_valid.diff()
# Nếu bộ đếm reset về 0 (diff < 0), lượng mưa phút đó là giá trị mới (nếu <= 10 mm/phút)
mua_inc = np.where(mua_diff < 0, np.where(mua_valid <= 10.0, mua_valid, np.nan), mua_diff)
mua_inc = pd.Series(mua_inc, index=raw.index)
mua_inc[mua_inc > 15.0] = np.nan  # > 15 mm trong 1 phút là nhiễu/tràn
raw_clean["Mua_inc"] = mua_inc

# Loại lỗi treo giá trị (flatline > 60 mẫu liên tiếp) cho Nhiet_Do và Do_Am
for col in ["Nhiet_Do", "Do_Am"]:
    s = raw_clean[col]
    run_id = (s != s.shift()).cumsum()
    run_len = s.groupby(run_id).transform("size")
    raw_clean.loc[s.notna() & (run_len > 60), col] = np.nan

# ==============================================================================
# BƯỚC 4: TỔNG HỢP THEO GIỜ & LỌC VẬT LÝ ĐỐI CHIẾU THAM CHIẾU
# ==============================================================================
raw_clean["Hour"] = raw_clean["Datetime"].dt.floor("h")
full_hours = pd.date_range(raw_clean["Hour"].min(), raw_clean["Hour"].max(), freq="h")

def sum_if_enough(s, min_count=20):
    return s.sum() if s.notna().sum() >= min_count else np.nan

hourly = (
    raw_clean.groupby("Hour")
    .agg(
        Nhiet_Do=("Nhiet_Do", "median"),
        Do_Am=("Do_Am", "median"),
        Buc_Xa=("Buc_Xa", "median"),
        Gio=("Gio", "median"),
        Mua=("Mua_inc", sum_if_enough),
    )
    .reindex(full_hours)
    .rename_axis("Datetime")
    .reset_index()
)

df = (
    hourly.merge(ref.drop(columns=["time"]), on="Datetime", how="left")
    .merge(nasa, on="Datetime", how="left")
    .sort_values("Datetime")
    .reset_index(drop=True)
)

df["hour"] = df["Datetime"].dt.hour
df["sin_hour"] = np.sin(2 * np.pi * df["hour"] / 24)
df["cos_hour"] = np.cos(2 * np.pi * df["hour"] / 24)

# 4A. Nhiệt độ: loại thêm điểm lệch > 8°C so với trạm tham chiếu Hòa Lạc
df.loc[(df["Nhiet_Do"] - df["temperature_2m"]).abs() > 8.0, "Nhiet_Do"] = np.nan

# 4B. Bức xạ: phát hiện lỗi "kẹt 0 ban ngày" (08h-16h, tham chiếu > 100 W/m² mà cảm biến <= 1 W/m²)
mask_rad_stuck = (
    df["hour"].between(8, 16)
    & (df["shortwave_radiation"] > 100.0)
    & (df["Buc_Xa"] <= 1.0)
)
df.loc[mask_rad_stuck, "Buc_Xa"] = np.nan

# Ban đêm (19h-05h) bức xạ vật lý = 0
mask_night = (df["hour"] >= 19) | (df["hour"] <= 5)
df.loc[mask_night, "Buc_Xa"] = 0.0

# 4C. Lượng mưa cấp giờ > 80 mm/h -> bất thường
df.loc[df["Mua"] > 80.0, "Mua"] = np.nan

sensor_cols = ["Nhiet_Do", "Do_Am", "Buc_Xa", "Gio", "Mua"]
df[["Datetime"] + sensor_cols].to_csv(OUT_CLEAN_PATH, index=False)

# ==============================================================================
# BƯỚC 5: ĐIỀN KHUYẾT (IMPUTATION) CHO TOÀN BỘ 5 BIẾN
# ==============================================================================
features = [
    "temperature_2m", "relative_humidity_2m", "wind_speed_10m",
    "precipitation", "shortwave_radiation",
    "T2M", "RH2M", "ALLSKY_SFC_SW_DWN", "WS2M", "PRECTOTCORR",
    "sin_hour", "cos_hour",
]

df_imp = df[["Datetime"] + sensor_cols].copy()

bounds = {
    "Nhiet_Do": (10.0, 42.0),
    "Do_Am": (15.0, 100.0),
    "Buc_Xa": (0.0, 1200.0),
    "Gio": (0.0, 20.0),
}

# 5A. Điền khuyết 4 biến liên tục
for col in ["Nhiet_Do", "Do_Am", "Buc_Xa", "Gio"]:
    train_m = df[col].notna()
    miss_m = df[col].isna()
    if miss_m.sum() == 0:
        continue

    # Nếu cảm biến bức xạ hỏng phần lớn ban ngày (< 100 giờ hợp lệ > 10 W/m²),
    # fallback sang bức xạ Hòa Lạc Ref cho điểm khuyết để tránh học trên nền hỏng
    if col == "Buc_Xa" and (df.loc[train_m, col] > 10.0).sum() < 100:
        df_imp.loc[miss_m, col] = df.loc[miss_m, "shortwave_radiation"]
    else:
        reg = HistGradientBoostingRegressor(
            max_depth=4, learning_rate=0.05, max_iter=200, random_state=42
        )
        reg.fit(df.loc[train_m, features], df.loc[train_m, col])
        lo, hi = bounds[col]
        df_imp.loc[miss_m, col] = reg.predict(df.loc[miss_m, features]).clip(lo, hi)

# Khóa bức xạ ban đêm = 0 sau impute
df_imp.loc[mask_night, "Buc_Xa"] = 0.0

# 5B. Điền khuyết Lượng mưa 2 giai đoạn (Phân loại Có/Không mưa -> Hồi quy log1p)
train_m = df["Mua"].notna()
miss_m = df["Mua"].isna()

X_tr = df.loc[train_m, features]
y_tr = df.loc[train_m, "Mua"]
y_bin = (y_tr >= 0.1).astype(int)

clf_rain = HistGradientBoostingClassifier(
    max_depth=4, learning_rate=0.05, max_iter=200, random_state=42
)
clf_rain.fit(X_tr, y_bin)

reg_rain = HistGradientBoostingRegressor(
    max_depth=4, learning_rate=0.05, max_iter=200, random_state=42
)
reg_rain.fit(X_tr[y_bin == 1], np.log1p(y_tr[y_bin == 1]))

X_ms = df.loc[miss_m, features]
p_rain = clf_rain.predict_proba(X_ms)[:, 1]
val_rain = np.expm1(reg_rain.predict(X_ms)).clip(min=0.0)

# Chỉ gán lượng mưa khi xác suất >= 0.5 và cường độ >= 0.1 mm/h; còn lại ép về 0.0
imp_rain = np.where((p_rain >= 0.5) & (val_rain >= 0.1), val_rain, 0.0)
df_imp.loc[miss_m, "Mua"] = imp_rain

# ==============================================================================
# BƯỚC 6: HIỆU CHỈNH BIAS (GIỮ NGUYÊN CỘT GỐC + THÊM CỘT CALIBRATED)
# ==============================================================================
temp_bias = (df["Nhiet_Do"] - df["temperature_2m"]).mean()
rh_bias = (df["Do_Am"] - df["relative_humidity_2m"]).mean()

df_imp["Nhiet_Do_calibrated"] = df_imp["Nhiet_Do"] - temp_bias
df_imp["Do_Am_calibrated"] = (df_imp["Do_Am"] - rh_bias).clip(0, 100)

df_imp.to_csv(OUT_IMPUTED_PATH, index=False)

# ==============================================================================
# BƯỚC 7: IN BÁO CÁO ĐÁNH GIÁ SO VỚI HÒA LẠC REF
# ==============================================================================
print(f"Đã xuất: {OUT_CLEAN_PATH} và {OUT_IMPUTED_PATH}")
print(f"Bias cảm biến: Nhiet_Do = {temp_bias:+.2f}°C | Do_Am = {rh_bias:+.2f}%")
print(
    f"Lượng mưa (phần impute): {(imp_rain == 0).sum()}/{len(imp_rain)} giờ = 0.0 mm/h "
    f"({(imp_rain == 0).mean()*100:.1f}%), trung vị = {np.median(imp_rain):.2f} mm/h\n"
)

eval_map = {
    "Nhiet_Do": "temperature_2m",
    "Nhiet_Do_calibrated": "temperature_2m",
    "Do_Am": "relative_humidity_2m",
    "Do_Am_calibrated": "relative_humidity_2m",
    "Buc_Xa": "shortwave_radiation",
    "Gio": "wind_speed_10m",
    "Mua": "precipitation",
}

print(f"{'Biến':20s} | {'Min':>6s} {'Max':>7s} {'Med':>6s} | {'MAE':>6s} {'RMSE':>6s} {'Bias':>7s} {'r':>6s}")
print("-" * 76)
for col, ref_c in eval_map.items():
    yt = df[ref_c].values
    yp = df_imp[col].values
    err = yp - yt
    mae = np.mean(np.abs(err))
    rmse = np.sqrt(np.mean(err ** 2))
    bias = np.mean(err)
    r = np.corrcoef(yt, yp)[0, 1]
    print(f"{col:20s} | {yp.min():6.2f} {yp.max():7.2f} {np.median(yp):6.2f} | {mae:6.2f} {rmse:6.2f} {bias:+7.2f} {r:6.3f}")
