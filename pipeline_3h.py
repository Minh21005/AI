import warnings
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, root_mean_squared_error

warnings.filterwarnings("ignore")

# ==============================================================================
# BƯỚC 1: PHÁT HIỆN BẤT THƯỜNG & GỘP 1 GIỜ (Raw -> 2_cleaned_hourly.csv)
# ==============================================================================
df_raw = pd.read_csv("1_firebase_raw_data.csv")
df_raw["Datetime"] = pd.to_datetime(df_raw["Date"] + " " + df_raw["Time"])
df_raw = df_raw.sort_values("Datetime").set_index("Datetime")

df_nasa = pd.read_csv("nasa_power.csv")
df_nasa["Datetime"] = pd.to_datetime(df_nasa["Datetime"])
df_nasa = df_nasa.sort_values("Datetime").set_index("Datetime")

df = df_raw[["Nhiet_Do", "Do_Am", "Buc_Xa", "Mua", "Gio"]].copy()

# 1.1 Lọc lỗi cứng & biên vật lý tách riêng từng cột
err_181 = df["Nhiet_Do"] == 181.2
df.loc[err_181 | (df["Nhiet_Do"] < 0) | (df["Nhiet_Do"] > 43), "Nhiet_Do"] = np.nan
df.loc[err_181 | (df["Do_Am"] < 5) | (df["Do_Am"] > 100), "Do_Am"] = np.nan

df.loc[(df["Buc_Xa"] < 0) | (df["Buc_Xa"] > 1500), "Buc_Xa"] = np.nan
df.loc[(df.index.hour >= 19) | (df.index.hour < 5), "Buc_Xa"] = 0.0

df.loc[(df["Gio"] < 0) | (df["Gio"] > 30), "Gio"] = np.nan

# Chuyển mưa tích lũy sang sai phân từng phút & lọc xung lỗi
mua_diff = df["Mua"].diff()
mua_diff[(mua_diff < 0) | (mua_diff > 5.0)] = np.nan
df["Mua"] = mua_diff

# 1.2 Hampel Filter (Rolling Median) bắt gai cục bộ
def hampel_filter(series, window=30, n_sigmas=3.0):
    med = series.rolling(window=window, center=True, min_periods=5).median()
    mad = (series - med).abs().rolling(window=window, center=True, min_periods=5).median()
    threshold = n_sigmas * 1.4826 * mad
    s_clean = series.copy()
    s_clean[((series - med).abs() > np.maximum(threshold, 1e-6)) & (mad > 0)] = np.nan
    return s_clean

for col in ["Nhiet_Do", "Do_Am", "Gio"]:
    df[col] = hampel_filter(df[col], window=30, n_sigmas=3.0)

def agg_min_count(s, func="mean", min_count=60):
    if s.count() < min_count:
        return np.nan
    return getattr(s, func)()

full_idx = pd.date_range(df.index.min().floor("h"), df.index.max().floor("h"), freq="h")
df_hourly = pd.DataFrame(index=full_idx)
df_hourly.index.name = "Datetime"

agg_rules = {
    "Nhiet_Do": "mean",
    "Do_Am": "mean",
    "Buc_Xa": "median",
    "Gio": "median",
    "Mua": "sum",
}
for col, func in agg_rules.items():
    df_hourly[col] = df[col].resample("h").apply(lambda s: agg_min_count(s, func, 30))

# Lưu cờ đánh dấu giờ nào là dữ liệu cảm biến THẬT (để chấm điểm Test trung thực)
real_flags = df_hourly.notna().add_prefix("is_real_")
df_hourly.to_csv("2_cleaned_hourly.csv")
print("Đã lưu 2_cleaned_hourly.csv:", df_hourly.shape)

# ==============================================================================
# BƯỚC 2: IMPUTE BẰNG NỘI SUY NGẮN + NASA POWER HIỆU CHỈNH ĐỘ LỆCH
# ==============================================================================
df_imp = df_hourly.copy()

# 2.1 Thiếu ngắn (<= 3 giờ): nội suy tuyến tính cho Nhiet_Do, Do_Am, Buc_Xa
for col in ["Nhiet_Do", "Do_Am", "Buc_Xa"]:
    df_imp[col] = df_imp[col].interpolate(method="linear", limit=3)

# 2.2 Thiếu dài (> 3 giờ): Hiệu chỉnh độ lệch (Bias Correction) bằng Ridge + NASA POWER
df_merged = df_imp.join(df_nasa, how="left")
df_merged["hour_sin"] = np.sin(2 * np.pi * df_merged.index.hour / 24)
df_merged["hour_cos"] = np.cos(2 * np.pi * df_merged.index.hour / 24)

nasa_map = {
    "Nhiet_Do": ["T2M", "RH2M", "hour_sin", "hour_cos"],
    "Do_Am": ["RH2M", "T2M", "hour_sin", "hour_cos"],
    "Buc_Xa": ["ALLSKY_SFC_SW_DWN", "T2M", "hour_sin", "hour_cos"],
    "Gio": ["WS2M", "hour_sin", "hour_cos"],
    "Mua": ["PRECTOTCORR", "RH2M", "hour_sin", "hour_cos"],
}

for target, feats in nasa_map.items():
    mask_train = df_merged[target].notna() & df_merged[feats].notna().all(axis=1)
    mask_miss = df_merged[target].isna() & df_merged[feats].notna().all(axis=1)
    if mask_miss.sum() > 0:
        reg = Ridge(alpha=1.0)
        reg.fit(df_merged.loc[mask_train, feats], df_merged.loc[mask_train, target])
        preds = reg.predict(df_merged.loc[mask_miss, feats])
        # Ép biên vật lý sau khi impute
        if target in ["Buc_Xa", "Gio", "Mua"]:
            preds = np.clip(preds, 0, None)
        if target == "Do_Am":
            preds = np.clip(preds, 10, 100)
        df_imp.loc[mask_miss, target] = preds

# Đảm bảo bức xạ ban đêm = 0 sau impute
df_imp.loc[(df_imp.index.hour >= 19) | (df_imp.index.hour < 5), "Buc_Xa"] = 0.0
df_imp.to_csv("3_imputed_hourly.csv")
print("Đã lưu 3_imputed_hourly.csv | Còn NaN:", df_imp.isna().sum().sum())

# ==============================================================================
# BƯỚC 3: DỰ ĐOÁN 5 BIẾN CHO 3 GIỜ TIẾP THEO (t+1, t+2, t+3) - DIRECT STRATEGY
# ==============================================================================
TARGET_COLS = ["Nhiet_Do", "Do_Am", "Buc_Xa", "Gio", "Mua"]
HORIZONS = [1, 2, 3]  # Dự đoán 1h, 2h, 3h tới

# 3.1 Tạo tập đặc trưng (Feature Engineering) từ quá khứ
feat_df = pd.DataFrame(index=df_imp.index)
feat_df["hour_sin"] = np.sin(2 * np.pi * feat_df.index.hour / 24)
feat_df["hour_cos"] = np.cos(2 * np.pi * feat_df.index.hour / 24)

for col in TARGET_COLS:
    for lag in [0, 1, 2, 3, 6, 12, 24]:
        feat_df[f"{col}_lag{lag}"] = df_imp[col].shift(lag)
    feat_df[f"{col}_diff1"] = df_imp[col] - df_imp[col].shift(1)
    feat_df[f"{col}_roll6_mean"] = df_imp[col].rolling(6).mean()
    feat_df[f"{col}_roll24_mean"] = df_imp[col].rolling(24).mean()

# 3.2 Chia Train / Test theo thời gian (tránh đoạn cảm biến chết sau 2026-07-30)
valid_end = "2026-07-29 23:00:00"
split_date = "2026-07-17 00:00:00"  # ~78% đầu Train, ~22% kế tiếp Test (toàn dữ liệu thật)

print("\n=== KẾT QUẢ DỰ ĐOÁN 3 GIỜ TIẾP THEO (CHẤM TRÊN DỮ LIỆU CẢM BIẾN THẬT) ===")
print(f"{'Biến':<10} | {'Bước':<4} | {'Naive MAE':<10} | {'Model MAE':<10} | {'Model RMSE':<10} | {'Cải thiện'}")
print("-" * 72)

for col in TARGET_COLS:
    for h in HORIZONS:
        y = df_imp[col].shift(-h)
        y_is_real = real_flags[f"is_real_{col}"].shift(-h).fillna(False)

        # Gộp X, y và bỏ các dòng thiếu do shift
        data = feat_df.join(y.rename("target")).dropna()
        data = data.loc[:valid_end]

        train_data = data.loc[:split_date]
        test_data = data.loc[split_date:]

        X_train, y_train = train_data.drop(columns=["target"]), train_data["target"]
        X_test, y_test = test_data.drop(columns=["target"]), test_data["target"]

        # Huấn luyện mô hình Gradient Boosting (tương đương LightGBM, có sẵn trong scikit-learn)
        model = HistGradientBoostingRegressor(
            max_iter=200, learning_rate=0.05, max_depth=5, random_state=42
        )
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        if col in ["Buc_Xa", "Gio", "Mua"]:
            y_pred = np.clip(y_pred, 0, None)

        # Chỉ chấm điểm trên những giờ Test có dữ liệu cảm biến THẬT
        real_mask = y_is_real.reindex(X_test.index).astype(bool)
        if real_mask.sum() == 0:
            continue

        y_true_eval = y_test[real_mask]
        y_pred_eval = y_pred[real_mask]
        y_naive_eval = X_test.loc[real_mask, f"{col}_lag0"]  # Mốc chuẩn: y(t+h) = y(t)

        mae_naive = mean_absolute_error(y_true_eval, y_naive_eval)
        mae_model = mean_absolute_error(y_true_eval, y_pred_eval)
        rmse_model = root_mean_squared_error(y_true_eval, y_pred_eval)
        imp_pct = (mae_naive - mae_model) / (mae_naive + 1e-9) * 100

        print(f"{col:<10} | t+{h:<2} | {mae_naive:<10.3f} | {mae_model:<10.3f} | {rmse_model:<10.3f} | {imp_pct:+.1f}%")
