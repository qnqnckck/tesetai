import os
import numpy as np
import pandas as pd
import lightgbm as lgb
from tqdm import tqdm
import joblib
import warnings

# ===================================================================
# ⚙️ 설정 및 경고 메시지 무시
# ===================================================================
warnings.filterwarnings('ignore')
tqdm.pandas()


# ===================================================================
# 🛠️ 전처리 유틸리티 함수 (학습 코드와 100% 동일)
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
        if not isinstance(x, str) or x == "":
            return np.nan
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
# 🧬 피처 엔지니어링 함수 (학습 코드와 100% 동일)
# ===================================================================
def feature_engineering_A(df_A: pd.DataFrame) -> pd.DataFrame:
    print("A 검사 데이터 피처 엔지니어링 시작...")
    df = df_A.copy()
    df["Age_num"] = df["Age"].map(convert_age)
    ym = df["TestDate"].map(split_testdate)
    df["Year"] = [y for y, m in ym]
    df["Month"] = [m for y, m in ym]
    df["YearMonthIndex"] = df["Year"] * 12 + df["Month"]
    feats = pd.DataFrame(index=df.index)
    feats["A1_resp_rate"] = seq_rate(df["A1-3"], "1")
    feats["A1_rt_mean"] = seq_mean(df["A1-4"])
    feats["A1_rt_std"] = seq_std(df["A1-4"])
    rt_left = masked_mean_from_csv_series(df["A1-1"], df["A1-4"], 1)
    rt_right = masked_mean_from_csv_series(df["A1-1"], df["A1-4"], 2)
    feats["A1_rt_side_diff"] = rt_left - rt_right
    rt_slow = masked_mean_from_csv_series(df["A1-2"], df["A1-4"], 1)
    rt_fast = masked_mean_from_csv_series(df["A1-2"], df["A1-4"], 3)
    feats["A1_rt_speed_diff"] = rt_slow - rt_fast
    feats["A2_resp_rate"] = seq_rate(df["A2-3"], "1")
    feats["A2_rt_mean"] = seq_mean(df["A2-4"])
    feats["A2_rt_std"] = seq_std(df["A2-4"])
    feats["A2_rt_cond1_diff"] = masked_mean_from_csv_series(df["A2-1"], df["A2-4"], 1) - masked_mean_from_csv_series(
        df["A2-1"], df["A2-4"], 3)
    feats["A2_rt_cond2_diff"] = masked_mean_from_csv_series(df["A2-2"], df["A2-4"], 1) - masked_mean_from_csv_series(
        df["A2-2"], df["A2-4"], 3)
    s = df["A3-5"].fillna("")
    total = s.apply(lambda x: len(x.split(",")) if x else 0)
    valid = s.apply(lambda x: sum(v in {"1", "2"} for v in x.split(",")) if x else 0)
    invalid = s.apply(lambda x: sum(v in {"3", "4"} for v in x.split(",")) if x else 0)
    correct = s.apply(lambda x: sum(v in {"1", "3"} for v in x.split(",")) if x else 0)
    feats["A3_valid_ratio"] = _safe_div(valid, total)
    feats["A3_invalid_ratio"] = _safe_div(invalid, total)
    feats["A3_correct_ratio"] = _safe_div(correct, total)
    feats["A3_resp2_rate"] = seq_rate(df["A3-6"], "1")
    feats["A3_rt_mean"] = seq_mean(df["A3-7"])
    feats["A3_rt_std"] = seq_std(df["A3-7"])
    feats["A4_acc_rate"] = seq_rate(df["A4-3"], "1")
    feats["A4_rt_mean"] = seq_mean(df["A4-5"])
    feats["A4_rt_std"] = seq_std(df["A4-5"])
    feats["A4_stroop_diff"] = masked_mean_from_csv_series(df["A4-1"], df["A4-5"], 2) - masked_mean_from_csv_series(
        df["A4-1"], df["A4-5"], 1)
    feats["A5_acc_rate"] = seq_rate(df["A5-2"], "1")
    feats["A5_acc_nonchange"] = masked_mean_from_csv_series(df["A5-1"], df["A5-2"], 1)
    feats["A5_acc_change"] = masked_mean_in_set_series(df["A5-1"], df["A5-2"], {2, 3, 4})
    feats["A1_speed_acc_tradeoff"] = _safe_div(feats["A1_rt_mean"], feats["A1_resp_rate"])
    feats["A2_speed_acc_tradeoff"] = _safe_div(feats["A2_rt_mean"], feats["A2_resp_rate"])
    feats["A4_speed_acc_tradeoff"] = _safe_div(feats["A4_rt_mean"], feats["A4_acc_rate"])
    for k in ["A1", "A2", "A3", "A4"]:
        m, s = f"{k}_rt_mean", f"{k}_rt_std"
        if _has(feats, [m, s]): feats[f"{k}_rt_cv"] = _safe_div(feats[s], feats[m])
    for name, base in [("A1_rt_side_gap_abs", "A1_rt_side_diff"), ("A1_rt_speed_gap_abs", "A1_rt_speed_diff"),
                       ("A4_stroop_gap_abs", "A4_stroop_diff")]:
        if base in feats.columns: feats[name] = feats[base].abs()
    feats["A5_change_nonchange_gap"] = feats["A5_acc_change"] - feats["A5_acc_nonchange"]
    drop_cols = df.filter(regex=r'A\d-\d').columns.tolist() + ["Test_id", "Test", "PrimaryKey", "Age", "TestDate"]
    final_df = pd.concat([df.drop(columns=drop_cols, errors="ignore"), feats], axis=1)
    final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    print("A 검사 피처 엔지니어링 완료.")
    return final_df


def feature_engineering_B(df_B: pd.DataFrame) -> pd.DataFrame:
    print("B 검사 데이터 피처 엔지니어링 시작...")
    df = df_B.copy()
    df["Age_num"] = df["Age"].map(convert_age)
    ym = df["TestDate"].map(split_testdate)
    df["Year"] = [y for y, m in ym]
    df["Month"] = [m for y, m in ym]
    df["YearMonthIndex"] = df["Year"] * 12 + df["Month"]
    feats = pd.DataFrame(index=df.index)
    for k in ["B1", "B2", "B3", "B4", "B5"]:
        if k in ["B1", "B2"]:
            feats[f"{k}_acc_task1"] = seq_rate(df[f"{k}-1"], "1")
            feats[f"{k}_acc_task2"] = seq_rate(df[f"{k}-3"], "1")
            feats[f"{k}_rt_mean"] = seq_mean(df[f"{k}-2"]) * 1000
            feats[f"{k}_rt_std"] = seq_std(df[f"{k}-2"]) * 1000
        else:
            feats[f"{k}_acc_rate"] = seq_rate(df[f"{k}-1"], "1")
            feats[f"{k}_rt_mean"] = seq_mean(df[f"{k}-2"]) * 1000
            feats[f"{k}_rt_std"] = seq_std(df[f"{k}-2"]) * 1000
    for k in ["B6", "B7", "B8"]:
        feats[f"{k}_acc_rate"] = seq_rate(df[k], "1")
    for k, acc_col, rt_col in [("B1", "B1_acc_task1", "B1_rt_mean"), ("B2", "B2_acc_task1", "B2_rt_mean"),
                               ("B3", "B3_acc_rate", "B3_rt_mean"), ("B4", "B4_acc_rate", "B4_rt_mean"),
                               ("B5", "B5_acc_rate", "B5_rt_mean")]:
        if _has(feats, [rt_col, acc_col]): feats[f"{k}_speed_acc_tradeoff"] = _safe_div(feats[rt_col], feats[acc_col])
    for k in ["B1", "B2", "B3", "B4", "B5"]:
        m, s = f"{k}_rt_mean", f"{k}_rt_std"
        if _has(feats, [m, s]): feats[f"{k}_rt_cv"] = _safe_div(feats[s], feats[m])
    drop_cols = df.filter(regex=r'B\d-?\d?').columns.tolist() + ["Test_id", "Test", "PrimaryKey", "Age", "TestDate"]
    final_df = pd.concat([df.drop(columns=drop_cols, errors="ignore"), feats], axis=1)
    final_df.replace([np.inf, -np.inf], np.nan, inplace=True)
    print("B 검사 피처 엔지니어링 완료.")
    return final_df


# ===================================================================
# 🚀 메인 추론 로직
# ===================================================================
def main():
    # ---- 경로 설정 ----
    # 대회 서버 환경에 맞게 제공된 기본 경로를 사용합니다.
    DATA_DIR = "./data"
    MODEL_DIR = "./model"
    OUT_DIR   = "./output"
    OUT_PATH  = os.path.join(OUT_DIR, "submission.csv")


    # ---- 모델 로드 ----
    print("Load models...")
    model_A = joblib.load(os.path.join(MODEL_DIR, "lgbm_A.pkl"))
    model_B = joblib.load(os.path.join(MODEL_DIR, "lgbm_B.pkl"))
    print(" OK.")

    # ---- 테스트 데이터 로드 ----
    print("테스트 데이터 로딩 시작...")
    test_meta = pd.read_csv(os.path.join(DATA_DIR, "test.csv"))
    test_A_raw = pd.read_csv(os.path.join(DATA_DIR, "test", "A.csv"))
    test_B_raw = pd.read_csv(os.path.join(DATA_DIR, "test", "B.csv"))
    print(f"테스트 데이터 로딩 완료. meta={len(test_meta)}, A={len(test_A_raw)}, B={len(test_B_raw)}")

    # ---- 피처 엔지니어링 ----
    # test.csv 에 있는 Test_id를 기준으로 각 raw 데이터와 병합할 필요 없이,
    # raw 데이터 자체를 변환하고 나중에 Test_id를 기준으로 합칩니다.
    X_A_test = feature_engineering_A(test_A_raw)
    X_B_test = feature_engineering_B(test_B_raw)

    # ---- 예측 ----
    print("추론 시작...")
    # 모델이 학습한 피처 순서와 이름을 자동으로 인지하므로, 컬럼 정렬이 필요 없습니다.
    preds_A = model_A.predict_proba(X_A_test)[:, 1]
    preds_B = model_B.predict_proba(X_B_test)[:, 1]

    # ---- 제출 파일 생성 ----
    # 각 예측 결과에 Test_id를 다시 붙여줍니다.
    df_preds_A = pd.DataFrame({'Test_id': test_A_raw['Test_id'], 'Label': preds_A})
    df_preds_B = pd.DataFrame({'Test_id': test_B_raw['Test_id'], 'Label': preds_B})

    # A와 B의 예측 결과를 하나로 합칩니다.
    df_preds = pd.concat([df_preds_A, df_preds_B], ignore_index=True)

    # sample_submission.csv 파일을 기준으로 최종 제출 파일을 만듭니다.
    submission_df = pd.read_csv(os.path.join(DATA_DIR, "sample_submission.csv"))
    submission_df = submission_df.drop(columns='Label')  # 기존 Label 컬럼은 제거

    # Test_id를 기준으로 예측값을 병합합니다.
    final_submission = submission_df.merge(df_preds, on='Test_id', how='left')

    # submission.csv 로 저장
    final_submission.to_csv(OUT_PATH, index=False)
    print("\n✅ submission.csv 파일 생성 완료!")
    print(final_submission.head())


if __name__ == "__main__":
    main()