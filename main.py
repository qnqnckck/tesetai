import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, brier_score_loss
from tqdm import tqdm
import joblib
import warnings

# 경고 메시지 무시
warnings.filterwarnings('ignore')
tqdm.pandas()

# ===================================================================
# ⚙️ 설정 (Configuration)
# ===================================================================
# 데이터 경로
BASE_DIR = "./data"

# 하이퍼파라미터 튜닝을 실행할지 여부
TUNE_HYPERPARAMS = False  # True로 바꾸면 Optuna 튜닝이 실행됩니다.

# K-Fold 교차 검증 폴드 수
N_SPLITS = 5

# 시드 고정
SEED = 42


# ===================================================================
# 🛠️ 전처리 유틸리티 함수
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


# 성능 개선된 시퀀스 처리 함수
def seq_stat(series, func):
    def calculate(x):
        if not isinstance(x, str) or x == "":
            return np.nan
        # np.fromstring 보다 빠르고 유연한 방식
        arr = np.array([float(v) for v in x.split(',')])
        return func(arr)

    return series.progress_apply(calculate)


def seq_mean(series):
    return seq_stat(series, np.nanmean)


def seq_std(series):
    return seq_stat(series, np.nanstd)


def seq_rate(series, target="1"):
    def calculate_rate(x):
        if not isinstance(x, str) or x == "":
            return np.nan
        parts = x.split(',')
        return parts.count(target) / len(parts)

    return series.progress_apply(calculate_rate)


def masked_mean_from_csv_series(cond_series, val_series, mask_val):
    results = []
    for cond_row, val_row in zip(cond_series.fillna(""), val_series.fillna("")):
        if not cond_row or not val_row:
            results.append(np.nan)
            continue
        conds = np.array(cond_row.split(','), dtype=float)
        vals = np.array(val_row.split(','), dtype=float)

        masked_vals = vals[conds == mask_val]
        results.append(np.nanmean(masked_vals) if len(masked_vals) > 0 else np.nan)
    return pd.Series(results, index=cond_series.index)


def masked_mean_in_set_series(cond_series, val_series, mask_set):
    results = []
    for cond_row, val_row in zip(cond_series.fillna(""), val_series.fillna("")):
        if not cond_row or not val_row:
            results.append(np.nan)
            continue
        conds = np.array(cond_row.split(','), dtype=float)
        vals = np.array(val_row.split(','), dtype=float)

        mask = np.isin(conds, list(mask_set))
        masked_vals = vals[mask]
        results.append(np.nanmean(masked_vals) if len(masked_vals) > 0 else np.nan)
    return pd.Series(results, index=cond_series.index)


def _has(df, cols):
    return all(c in df.columns for c in cols)


def _safe_div(a, b, eps=1e-6):
    return a / (b + eps)


# ===================================================================
# 🧬 피처 엔지니어링 함수
# ===================================================================
def feature_engineering_A(df_A: pd.DataFrame) -> pd.DataFrame:
    """A검사 데이터에 대한 전체 피처 엔지니어링 파이프라인"""
    print("A 검사 데이터 피처 엔지니어링 시작...")
    df = df_A.copy()

    # ---- 기본 정보 파생 ----
    df["Age_num"] = df["Age"].map(convert_age)
    ym = df["TestDate"].map(split_testdate)
    df["Year"] = [y for y, m in ym]
    df["Month"] = [m for y, m in ym]
    df["YearMonthIndex"] = df["Year"] * 12 + df["Month"]

    feats = pd.DataFrame(index=df.index)

    # ---- 검사별 피처 생성 ----
    # A1: 속도 예측 능력 (좌/우, 느림/빠름 조건)
    feats["A1_resp_rate"] = seq_rate(df["A1-3"], "1")  # 반응률
    feats["A1_rt_mean"] = seq_mean(df["A1-4"])  # 평균 반응시간
    feats["A1_rt_std"] = seq_std(df["A1-4"])  # 반응시간 표준편차 (일관성)
    rt_left = masked_mean_from_csv_series(df["A1-1"], df["A1-4"], 1)
    rt_right = masked_mean_from_csv_series(df["A1-1"], df["A1-4"], 2)
    feats["A1_rt_side_diff"] = rt_left - rt_right  # 좌/우 반응속도 차이 (편향성)

    rt_slow = masked_mean_from_csv_series(df["A1-2"], df["A1-4"], 1)
    rt_fast = masked_mean_from_csv_series(df["A1-2"], df["A1-4"], 3)
    feats["A1_rt_speed_diff"] = rt_slow - rt_fast  # 속도별 반응 차이

    # A2: 시각적 탐색 능력
    feats["A2_resp_rate"] = seq_rate(df["A2-3"], "1")
    feats["A2_rt_mean"] = seq_mean(df["A2-4"])
    feats["A2_rt_std"] = seq_std(df["A2-4"])
    feats["A2_rt_cond1_diff"] = masked_mean_from_csv_series(df["A2-1"], df["A2-4"], 1) - masked_mean_from_csv_series(
        df["A2-1"], df["A2-4"], 3)
    feats["A2_rt_cond2_diff"] = masked_mean_from_csv_series(df["A2-2"], df["A2-4"], 1) - masked_mean_from_csv_series(
        df["A2-2"], df["A2-4"], 3)

    # A3: 공간 기억 능력
    s = df["A3-5"].fillna("")
    total = s.apply(lambda x: len(x.split(",")) if x else 0)
    valid = s.apply(lambda x: sum(v in {"1", "2"} for v in x.split(",")) if x else 0)
    invalid = s.apply(lambda x: sum(v in {"3", "4"} for v in x.split(",")) if x else 0)
    correct = s.apply(lambda x: sum(v in {"1", "3"} for v in x.split(",")) if x else 0)
    feats["A3_valid_ratio"] = _safe_div(valid, total)  # 유효 반응 비율
    feats["A3_invalid_ratio"] = _safe_div(invalid, total)  # 무효 반응 비율
    feats["A3_correct_ratio"] = _safe_div(correct, total)  # 정답률
    feats["A3_resp2_rate"] = seq_rate(df["A3-6"], "1")
    feats["A3_rt_mean"] = seq_mean(df["A3-7"])
    feats["A3_rt_std"] = seq_std(df["A3-7"])

    # A4: 주의력 및 간섭 제어 (스트룹 검사)
    feats["A4_acc_rate"] = seq_rate(df["A4-3"], "1")  # 정확도
    feats["A4_rt_mean"] = seq_mean(df["A4-5"])
    feats["A4_rt_std"] = seq_std(df["A4-5"])
    feats["A4_stroop_diff"] = masked_mean_from_csv_series(df["A4-1"], df["A4-5"], 2) - masked_mean_from_csv_series(
        df["A4-1"], df["A4-5"], 1)  # 스트룹 효과 (간섭 제어 능력)

    # A5: 변화 탐지 능력
    feats["A5_acc_rate"] = seq_rate(df["A5-2"], "1")
    feats["A5_acc_nonchange"] = masked_mean_from_csv_series(df["A5-1"], df["A5-2"], 1)  # 불변시 정확도
    feats["A5_acc_change"] = masked_mean_in_set_series(df["A5-1"], df["A5-2"], {2, 3, 4})  # 변화시 정확도

    # ---- 2차 파생 피처 ----
    # 속도-정확도 트레이드오프: 낮을수록 빠르고 정확함
    feats["A1_speed_acc_tradeoff"] = _safe_div(feats["A1_rt_mean"], feats["A1_resp_rate"])
    feats["A2_speed_acc_tradeoff"] = _safe_div(feats["A2_rt_mean"], feats["A2_resp_rate"])
    feats["A4_speed_acc_tradeoff"] = _safe_div(feats["A4_rt_mean"], feats["A4_acc_rate"])

    # 반응시간 변동계수(CV): 평균 대비 변동성. 높을수록 반응이 불안정.
    for k in ["A1", "A2", "A3", "A4"]:
        m, s = f"{k}_rt_mean", f"{k}_rt_std"
        if _has(feats, [m, s]): feats[f"{k}_rt_cv"] = _safe_div(feats[s], feats[m])

    # 조건별 차이의 절댓값: 편향의 크기
    for name, base in [("A1_rt_side_gap_abs", "A1_rt_side_diff"), ("A1_rt_speed_gap_abs", "A1_rt_speed_diff"),
                       ("A4_stroop_gap_abs", "A4_stroop_diff")]:
        if base in feats.columns: feats[name] = feats[base].abs()

    # 정확도 패턴 심화
    feats["A5_change_nonchange_gap"] = feats["A5_acc_change"] - feats["A5_acc_nonchange"]

    # ---- 정리 ----
    # 원본 시퀀스 컬럼 및 불필요한 컬럼 제거
    drop_cols = df.filter(regex=r'A\d-\d').columns.tolist() + ["Test_id", "Test", "PrimaryKey", "Age", "TestDate"]
    final_df = pd.concat([df.drop(columns=drop_cols, errors="ignore"), feats], axis=1)
    final_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    print(f"A 검사 피처 생성 완료. 최종 피처 수: {final_df.shape[1]}")
    return final_df


def feature_engineering_B(df_B: pd.DataFrame) -> pd.DataFrame:
    """B검사 데이터에 대한 전체 피처 엔지니어링 파이프라인"""
    print("B 검사 데이터 피처 엔지니어링 시작...")
    df = df_B.copy()

    # ---- 기본 정보 파생 ----
    df["Age_num"] = df["Age"].map(convert_age)
    ym = df["TestDate"].map(split_testdate)
    df["Year"] = [y for y, m in ym]
    df["Month"] = [m for y, m in ym]
    df["YearMonthIndex"] = df["Year"] * 12 + df["Month"]

    feats = pd.DataFrame(index=df.index)

    # ---- 검사별 피처 생성 ----
    for k in ["B1", "B2", "B3", "B4", "B5"]:
        if k in ["B1", "B2"]:
            feats[f"{k}_acc_task1"] = seq_rate(df[f"{k}-1"], "1")
            feats[f"{k}_acc_task2"] = seq_rate(df[f"{k}-3"], "1")
            feats[f"{k}_rt_mean"] = seq_mean(df[f"{k}-2"]) * 1000  # 단위를 A와 맞추기 위해 ms로 변환
            feats[f"{k}_rt_std"] = seq_std(df[f"{k}-2"]) * 1000
        else:
            feats[f"{k}_acc_rate"] = seq_rate(df[f"{k}-1"], "1")
            feats[f"{k}_rt_mean"] = seq_mean(df[f"{k}-2"]) * 1000
            feats[f"{k}_rt_std"] = seq_std(df[f"{k}-2"]) * 1000

    for k in ["B6", "B7", "B8"]:
        feats[f"{k}_acc_rate"] = seq_rate(df[k], "1")

    # ---- 2차 파생 피처 ----
    # 속도-정확도 트레이드오프
    for k, acc_col, rt_col in [("B1", "B1_acc_task1", "B1_rt_mean"), ("B2", "B2_acc_task1", "B2_rt_mean"),
                               ("B3", "B3_acc_rate", "B3_rt_mean"), ("B4", "B4_acc_rate", "B4_rt_mean"),
                               ("B5", "B5_acc_rate", "B5_rt_mean")]:
        if _has(feats, [rt_col, acc_col]): feats[f"{k}_speed_acc_tradeoff"] = _safe_div(feats[rt_col], feats[acc_col])

    # 반응시간 변동계수(CV)
    for k in ["B1", "B2", "B3", "B4", "B5"]:
        m, s = f"{k}_rt_mean", f"{k}_rt_std"
        if _has(feats, [m, s]): feats[f"{k}_rt_cv"] = _safe_div(feats[s], feats[m])

    # ---- 정리 ----
    drop_cols = df.filter(regex=r'B\d-?\d?').columns.tolist() + ["Test_id", "Test", "PrimaryKey", "Age", "TestDate"]
    final_df = pd.concat([df.drop(columns=drop_cols, errors="ignore"), feats], axis=1)
    final_df.replace([np.inf, -np.inf], np.nan, inplace=True)

    print(f"B 검사 피처 생성 완료. 최종 피처 수: {final_df.shape[1]}")
    return final_df


# ===================================================================
# 🚀 메인 실행 로직
# ===================================================================
if __name__ == "__main__":
    # --- 데이터 로드 ---
    train_meta = pd.read_csv(os.path.join(BASE_DIR, "train.csv"))
    train_A_raw = pd.read_csv(os.path.join(BASE_DIR, "train", "A.csv"))
    train_B_raw = pd.read_csv(os.path.join(BASE_DIR, "train", "B.csv"))

    # --- 피처 엔지니어링 ---
    X_A = feature_engineering_A(train_A_raw)
    X_B = feature_engineering_B(train_B_raw)

    y_A = train_meta.loc[train_meta["Test"] == "A", "Label"].values
    y_B = train_meta.loc[train_meta["Test"] == "B", "Label"].values


    # --- 모델 학습 및 검증 ---
    def train_model(X, y, group_label):
        skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
        oof_preds = np.zeros(len(X))

        # 모델 파라미터
        lgbm_params = {
            'objective': 'binary',
            'metric': 'auc',
            'n_estimators': 2000,
            'learning_rate': 0.02,
            'feature_fraction': 0.8,
            'bagging_fraction': 0.8,
            'bagging_freq': 1,
            'lambda_l1': 0.1,
            'lambda_l2': 0.1,
            'num_leaves': 31,
            'verbose': -1,
            'n_jobs': -1,
            'seed': SEED,
            'boosting_type': 'gbdt',
        }

        print(f"\n===== [{group_label}] 그룹 모델 학습 시작 =====")
        for fold, (train_idx, val_idx) in enumerate(skf.split(X, y)):
            X_train, y_train = X.iloc[train_idx], y[train_idx]
            X_val, y_val = X.iloc[val_idx], y[val_idx]

            model = lgb.LGBMClassifier(**lgbm_params)
            model.fit(X_train, y_train,
                      eval_set=[(X_val, y_val)],
                      eval_metric='auc',
                      callbacks=[lgb.early_stopping(100, verbose=False)])

            val_preds = model.predict_proba(X_val)[:, 1]
            oof_preds[val_idx] = val_preds
            fold_auc = roc_auc_score(y_val, val_preds)
            print(f"Fold {fold + 1} AUC: {fold_auc:.5f}")

        # 전체 OOF 성능 평가
        total_auc = roc_auc_score(y, oof_preds)
        total_brier = brier_score_loss(y, oof_preds)
        print(f"----- [{group_label}] 전체 OOF 성능 -----")
        print(f"AUC: {total_auc:.5f}")
        print(f"Brier Score: {total_brier:.5f}")

        # 전체 데이터로 최종 모델 학습
        print(f"\n[{group_label}] 그룹 전체 데이터로 최종 모델 재학습...")
        final_model = lgb.LGBMClassifier(**lgbm_params)
        final_model.fit(X, y)

        return final_model


    model_A = train_model(X_A, y_A, "A")
    model_B = train_model(X_B, y_B, "B")

    # --- 모델 저장 ---
    os.makedirs("./model", exist_ok=True)
    joblib.dump(model_A, "model/lgbm_A.pkl")
    joblib.dump(model_B, "model/lgbm_B.pkl")
    print("\n모델 저장 완료: ./model/lgbm_A.pkl, ./model/lgbm_B.pkl")