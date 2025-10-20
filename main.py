# main.py (Train Models Only)
# 이 스크립트는 앙상블 모델을 학습하고 ./model 폴더에 저장하는 역할만 담당합니다.

import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier # RandomForest로 최종 변경
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from tqdm import tqdm
import joblib
import warnings

# ===================================================================
# ⚙️ 설정 (Configuration)
# ===================================================================
warnings.filterwarnings('ignore')
tqdm.pandas()

BASE_DIR = "./data"
MODEL_DIR = "./model"
N_SPLITS = 5
SEED = 42

# ===================================================================
# 🛠️ ✨ 피처 엔지니어링 함수 ✨
# ===================================================================
def convert_age(val):
    if pd.isna(val): return np.nan
    try:
        base = int(str(val)[:-1])
        return base if str(val)[-1] == "a" else base + 5
    except:
        return np.nan

def split_testdate(val):
    try:
        v = int(val)
        return v // 100, v % 100
    except:
        return np.nan, np.nan

def seq_stat(series, func):
    def calculate(x):
        if not isinstance(x, str) or x == "": return np.nan
        arr = np.array([float(v) for v in x.split(',')])
        return func(arr) if len(arr) > 0 else np.nan
    return series.progress_apply(calculate)

def seq_mean(series): return seq_stat(series, np.nanmean)
def seq_std(series): return seq_stat(series, np.nanstd)

def seq_rate(series, target="1"):
    def calculate_rate(x):
        if not isinstance(x, str) or x == "": return np.nan
        parts = x.split(',')
        return parts.count(target) / len(parts) if len(parts) > 0 else 0
    return series.progress_apply(calculate_rate)

def seq_trend_stat(series, func):
    def calculate_trend(x):
        if not isinstance(x, str) or x == "" or "," not in x: return np.nan
        arr = np.array([float(v) for v in x.split(',')])
        mid_point = len(arr) // 2
        if mid_point < 1: return np.nan
        first_half = arr[:mid_point]
        second_half = arr[mid_point:]
        return func(second_half) - func(first_half)
    return series.progress_apply(calculate_trend)

def masked_mean_from_csv_series(cond_series, val_series, mask_val):
    results = []
    for cond_row, val_row in zip(cond_series.fillna(""), val_series.fillna("")):
        if not cond_row or not val_row: results.append(np.nan); continue
        conds = np.array(cond_row.split(','), dtype=float);
        vals = np.array(val_row.split(','), dtype=float)
        masked_vals = vals[conds == mask_val];
        results.append(np.nanmean(masked_vals) if len(masked_vals) > 0 else np.nan)
    return pd.Series(results, index=cond_series.index)

def _safe_div(a, b, eps=1e-6): return a / (b + eps)

def feature_engineering(df_raw: pd.DataFrame, group_label: str) -> pd.DataFrame:
    print(f"\n[{group_label} 그룹] 피처 엔지니어링 시작...")
    df = df_raw.copy()
    df["Age_num"] = df["Age"].map(convert_age)
    ym = df["TestDate"].map(split_testdate)
    df["Year"] = [y for y, m in ym];
    df["Month"] = [m for y, m in ym]
    feats = pd.DataFrame(index=df.index)
    
    if group_label == 'A':
        rt_col = "A1-4"
        feats["RT_mean"] = seq_mean(df[rt_col])
        feats["RT_std"] = seq_std(df[rt_col])
        feats["RT_trend"] = seq_trend_stat(df[rt_col], np.nanmean)
        feats["Stroop_diff"] = masked_mean_from_csv_series(df["A4-1"], df["A4-5"], 2) - masked_mean_from_csv_series(df["A4-1"], df["A4-5"], 1)
        feats["Acc_rate"] = seq_rate(df["A4-3"], "1")
        feats["Stroop_x_Accuracy"] = feats["Stroop_diff"] * (1 - feats["Acc_rate"])
    elif group_label == 'B':
        rt_col = "B1-2"
        feats["RT_mean"] = seq_mean(df[rt_col]) * 1000
        feats["RT_std"] = seq_std(df[rt_col]) * 1000
        feats["Acc_rate"] = seq_rate(df["B4-1"], "1")

    feats["RT_cv"] = _safe_div(feats["RT_std"], feats["RT_mean"])
    feats["Age_x_RT_cv"] = df["Age_num"] * feats["RT_cv"]

    print("나이-반응속도 극단값 피처 생성 중...")
    age_q1 = df["Age_num"].quantile(0.25)
    age_q3 = df["Age_num"].quantile(0.75)
    rt_q1 = feats["RT_mean"].quantile(0.25)
    rt_q3 = feats["RT_mean"].quantile(0.75)
    cond1 = (df["Age_num"] <= age_q1) & (feats["RT_mean"] >= rt_q3)
    cond2 = (df["Age_num"] >= age_q3) & (feats["RT_mean"] <= rt_q1)
    feats['Age_RT_Outlier'] = (cond1 | cond2).astype(int)

    base_cols = ["Age_num", "Year", "Month"]
    final_df = pd.concat([df[base_cols], feats], axis=1)
    final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    print(f"[{group_label} 그룹] 피처 생성 완료. 최종 피처 수: {final_df.shape[1]}")
    return final_df

# ===================================================================
# 🚀 모델 학습 로직
# ===================================================================
def train_model_group(X, y, group_label):
    """하나의 그룹에 대해 앙상블 모델을 학습하고 저장합니다."""
    
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    train_idx, val_idx = next(skf.split(X, y))
    X_tr, X_val = X.iloc[train_idx], X.iloc[val_idx]
    y_tr, y_val = y.iloc[train_idx], y.iloc[val_idx]

    X_tr_median = X_tr.median()
    joblib.dump(X_tr_median, os.path.join(MODEL_DIR, f"median_imputer_{group_label}.pkl"))
    X_tr_imputed = X_tr.fillna(X_tr_median)
    X_val_imputed = X_val.fillna(X_tr_median)

    # 1. LightGBM (NaN 처리 가능)
    print(f"\n===== [{group_label}] LightGBM 모델 학습 시작 =====")
    lgbm = lgb.LGBMClassifier(random_state=SEED, n_estimators=1000, learning_rate=0.05, num_leaves=20)
    lgbm.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], callbacks=[lgb.early_stopping(50, verbose=False)])
    joblib.dump(lgbm, os.path.join(MODEL_DIR, f"lgbm_model_{group_label}.pkl"))
    print("LightGBM 모델 저장 완료.")

    # 2. RandomForestClassifier (호환성 및 속도 개선)
    print(f"\n===== [{group_label}] RandomForest 모델 학습 시작 =====")
    rf = RandomForestClassifier(random_state=SEED, n_estimators=500, max_depth=10, n_jobs=-1)
    rf.fit(X_tr_imputed, y_tr)
    joblib.dump(rf, os.path.join(MODEL_DIR, f"rf_model_{group_label}.pkl"))
    print("RandomForest 모델 저장 완료.")

    # 3. CatBoost (NaN 처리 필요 시 imputed 데이터 사용)
    print(f"\n===== [{group_label}] CatBoost 모델 학습 시작 =====")
    cat_model = CatBoostClassifier(random_state=SEED, n_estimators=1000, learning_rate=0.05, max_depth=5, verbose=0)
    cat_model.fit(X_tr_imputed, y_tr, eval_set=(X_val_imputed, y_val), early_stopping_rounds=50)
    joblib.dump(cat_model, os.path.join(MODEL_DIR, f"cat_model_{group_label}.pkl"))
    print("CatBoost 모델 저장 완료.")

if __name__ == "__main__":
    os.makedirs(MODEL_DIR, exist_ok=True)

    print("데이터 로딩 시작...")
    train_meta = pd.read_csv(os.path.join(BASE_DIR, "train.csv"))
    train_A_raw = pd.read_csv(os.path.join(BASE_DIR, "train", "A.csv"))
    train_B_raw = pd.read_csv(os.path.join(BASE_DIR, "train", "B.csv"))

    X_A = feature_engineering(train_A_raw, 'A')
    X_B = feature_engineering(train_B_raw, 'B')
    y_A = pd.Series(train_meta.loc[train_meta["Test"] == "A", "Label"].values, index=X_A.index)
    y_B = pd.Series(train_meta.loc[train_meta["Test"] == "B", "Label"].values, index=X_B.index)

    train_model_group(X_A, y_A, "A")
    train_model_group(X_B, y_B, "B")

    print("\n\n" + "="*50)
    print("✅ 모든 모델 학습 및 저장이 완료되었습니다.")
    print(f"   - 모델 저장 경로: '{MODEL_DIR}'")
    print("\n👉 이제 validation.py로 검증 점수를 확인하고, script.py로 제출 파일을 생성하세요.")
    print("="*50)
