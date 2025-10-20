# validation.py (Self-Contained Scorer)
# 이 스크립트는 저장된 모델을 불러와, 학습 시 사용된 검증 데이터에 대한 성능(ROC AUC)을 계산합니다.

import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.ensemble import RandomForestClassifier # RandomForest로 최종 변경
from catboost import CatBoostClassifier
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score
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
# 🛠️ ✨ 피처 엔지니어링 함수 (main.py와 동일) ✨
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
    return final_df

# ===================================================================
# 🚀 메인 검증 로직
# ===================================================================
def main():
    # --- 1. 모델 및 중앙값 로더 로드 ---
    print("앙상블 모델 및 중앙값 로더 로딩 시작...")
    try:
        models_A = {
            'lgbm': joblib.load(os.path.join(MODEL_DIR, "lgbm_model_A.pkl")),
            'rf': joblib.load(os.path.join(MODEL_DIR, "rf_model_A.pkl")),
            'cat': joblib.load(os.path.join(MODEL_DIR, "cat_model_A.pkl")),
        }
        models_B = {
            'lgbm': joblib.load(os.path.join(MODEL_DIR, "lgbm_model_B.pkl")),
            'rf': joblib.load(os.path.join(MODEL_DIR, "rf_model_B.pkl")),
            'cat': joblib.load(os.path.join(MODEL_DIR, "cat_model_B.pkl")),
        }
        median_imputer_A = joblib.load(os.path.join(MODEL_DIR, "median_imputer_A.pkl"))
        median_imputer_B = joblib.load(os.path.join(MODEL_DIR, "median_imputer_B.pkl"))
        print("모든 모델 및 로더 로딩 완료.")
    except FileNotFoundError as e:
        print(f"[오류] 모델 또는 중앙값 파일을 찾을 수 없습니다: {e}")
        print("-> 먼저 main.py를 실행하여 모델과 중앙값 파일을 생성해주세요.")
        return

    # --- 2. 학습 데이터 로드 및 전처리 ---
    print("\n학습 데이터 로딩 및 전처리 시작...")
    train_meta = pd.read_csv(os.path.join(BASE_DIR, "train.csv"))
    train_A_raw = pd.read_csv(os.path.join(BASE_DIR, "train", "A.csv"))
    train_B_raw = pd.read_csv(os.path.join(BASE_DIR, "train", "B.csv"))

    X_A = feature_engineering(train_A_raw, 'A')
    X_B = feature_engineering(train_B_raw, 'B')
    y_A = pd.Series(train_meta.loc[train_meta["Test"] == "A", "Label"].values, index=X_A.index)
    y_B = pd.Series(train_meta.loc[train_meta["Test"] == "B", "Label"].values, index=X_B.index)
    
    # --- 3. 검증 데이터셋 생성 (main.py와 동일한 분할) ---
    skf_A = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    _, val_idx_A = next(skf_A.split(X_A, y_A))
    X_A_val, y_A_val = X_A.iloc[val_idx_A], y_A.iloc[val_idx_A]

    skf_B = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    _, val_idx_B = next(skf_B.split(X_B, y_B))
    X_B_val, y_B_val = X_B.iloc[val_idx_B], y_B.iloc[val_idx_B]
    
    X_A_val_imputed = X_A_val.fillna(median_imputer_A)
    X_B_val_imputed = X_B_val.fillna(median_imputer_B)

    print("검증 데이터셋 준비 완료.")

    # --- 4. 앙상블 추론 및 점수 계산 ---
    print("\n===== [A] 그룹 검증 점수 계산 =====")
    model_A_features = models_A['lgbm'].feature_name_
    preds_A_list = [
        models_A['lgbm'].predict_proba(X_A_val[model_A_features])[:, 1],
        models_A['rf'].predict_proba(X_A_val_imputed[model_A_features])[:, 1],
        models_A['cat'].predict_proba(X_A_val_imputed[model_A_features])[:, 1],
    ]
    final_preds_A = np.mean(preds_A_list, axis=0)
    score_A = roc_auc_score(y_A_val, final_preds_A)
    print(f"✅ 그룹 A의 검증 AUC 점수: {score_A:.4f}")

    print("\n===== [B] 그룹 검증 점수 계산 =====")
    model_B_features = models_B['lgbm'].feature_name_
    preds_B_list = [
        models_B['lgbm'].predict_proba(X_B_val[model_B_features])[:, 1],
        models_B['rf'].predict_proba(X_B_val_imputed[model_B_features])[:, 1],
        models_B['cat'].predict_proba(X_B_val_imputed[model_B_features])[:, 1],
    ]
    final_preds_B = np.mean(preds_B_list, axis=0)
    score_B = roc_auc_score(y_B_val, final_preds_B)
    print(f"✅ 그룹 B의 검증 AUC 점수: {score_B:.4f}")
    
    y_val_combined = pd.concat([y_A_val, y_B_val])
    preds_combined = np.concatenate([final_preds_A, final_preds_B])
    final_score = roc_auc_score(y_val_combined, preds_combined)
    print(f"\n🏁 최종 통합 검증 AUC 점수: {final_score:.4f}")

if __name__ == "__main__":
    main()
