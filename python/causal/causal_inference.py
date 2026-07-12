#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
创新4: 因果推断 - 险种对医疗负担的因果效应
方法: 倾向性评分匹配(PSM) + 双重机器学习(Double ML)
处理变量: 险种(城镇职工 vs 城乡居民)
结果变量: 自付比例、次均费用
混杂因子: 年龄、地区、病种、性别
"""

import os
import numpy as np
import pandas as pd
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import GradientBoostingClassifier, GradientBoostingRegressor
from sklearn.model_selection import cross_val_predict, KFold
from sklearn.metrics import r2_score
from scipy import stats

plt.rcParams['font.sans-serif'] = ['DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.abspath(os.path.join(os.path.dirname(__file__), "../.."))
DATA_DIR = os.path.join(BASE_DIR, "data/ml")
MODEL_DIR = os.path.join(BASE_DIR, "python/causal")
os.makedirs(MODEL_DIR, exist_ok=True)


# ============================================================
# 1. 数据准备
# ============================================================

def prepare_data():
    print("=" * 60)
    print("因果推断 - 数据准备")
    print("=" * 60)

    df = pd.read_csv(os.path.join(DATA_DIR, "person_profile.csv"))

    # 只保留城镇职工和城乡居民
    df = df[df['insurance_type'].isin(['城镇职工', '城乡居民'])].copy()
    print(f"样本量: {len(df)} (城镇职工+城乡居民)")

    # 处理变量 T: 1=城镇职工, 0=城乡居民
    df['T'] = (df['insurance_type'] == '城镇职工').astype(int)
    print(f"城镇职工: {df['T'].sum()}, 城乡居民: {(1 - df['T']).sum()}")

    # 结果变量
    df['avg_reimbursement_rate'] = pd.to_numeric(df['avg_reimbursement_rate'], errors='coerce').fillna(50)
    df['total_expense'] = pd.to_numeric(df['total_expense'], errors='coerce').fillna(0)
    df['total_self_paid'] = pd.to_numeric(df['total_self_paid'], errors='coerce').fillna(0)

    # 自付比例 (越低越好)
    df['self_pay_ratio'] = df['total_self_paid'] / (df['total_expense'] + 1)

    # 混杂因子
    df['age'] = pd.to_numeric(df['age'], errors='coerce').fillna(df['age'].median())
    df['total_visits'] = pd.to_numeric(df['total_visits'], errors='coerce').fillna(0)

    # 编码类别特征
    for col in ['gender', 'region', 'age_group']:
        le = LabelEncoder()
        df[col + '_enc'] = le.fit_transform(df[col].fillna('未知').astype(str))

    # 混杂因子列
    confounders = ['age', 'total_visits', 'gender_enc', 'region_enc', 'age_group_enc']
    X = df[confounders].values.astype(np.float64)
    T = df['T'].values.astype(np.float64)
    Y_self = df['self_pay_ratio'].values.astype(np.float64)
    Y_expense = df['total_expense'].values.astype(np.float64)

    # 标准化
    scaler = StandardScaler()
    X = scaler.fit_transform(X)

    print(f"混杂因子: {confounders}")
    print(f"X shape: {X.shape}")

    return df, X, T, Y_self, Y_expense, confounders


# ============================================================
# 2. 倾向性评分匹配 (PSM)
# ============================================================

def propensity_score_matching(df, X, T, Y_self, Y_expense):
    print("\n" + "=" * 60)
    print("2.1 倾向性评分匹配 (PSM)")
    print("=" * 60)

    # 倾向性评分估计
    ps_model = LogisticRegression(max_iter=1000, C=1.0)
    ps_model.fit(X, T)
    ps = ps_model.predict_proba(X)[:, 1]

    # 1:1 最近邻匹配 (卡尺 = 0.05)
    treated_idx = np.where(T == 1)[0]
    control_idx = np.where(T == 0)[0]

    treated_ps = ps[treated_idx]
    control_ps = ps[control_idx]

    matched_treated = []
    matched_control = []
    caliper = 0.05

    for i, t_idx in enumerate(treated_idx):
        diff = np.abs(control_ps - treated_ps[i])
        best_idx = np.argmin(diff)
        if diff[best_idx] < caliper:
            matched_treated.append(t_idx)
            matched_control.append(control_idx[best_idx])

    matched_treated = np.array(matched_treated)
    matched_control = np.array(matched_control)

    print(f"匹配前: 处理组={len(treated_idx)}, 对照组={len(control_idx)}")
    print(f"匹配后: 处理组={len(matched_treated)}, 对照组={len(matched_control)}")

    # 匹配前后平衡性检查
    def standardized_diff(X_t, X_c):
        pooled_std = np.sqrt((np.var(X_t, axis=0) + np.var(X_c, axis=0)) / 2)
        pooled_std[pooled_std == 0] = 1e-6
        return (np.mean(X_t, axis=0) - np.mean(X_c, axis=0)) / pooled_std

    before_sd = standardized_diff(X[T == 1], X[T == 0])
    after_sd = standardized_diff(X[matched_treated], X[matched_control])

    print(f"\n标准化差异 (|SMD|<0.1 表示平衡):")
    confounders = ['age', 'total_visits', 'gender_enc', 'region_enc', 'age_group_enc']
    for i, name in enumerate(confounders):
        print(f"  {name:15s}: before={before_sd[i]:+.3f}, after={after_sd[i]:+.3f}")

    # ATE 估计 (PSM)
    ate_self = np.mean(Y_self[matched_treated]) - np.mean(Y_self[matched_control])
    ate_expense = np.mean(Y_expense[matched_treated]) - np.mean(Y_expense[matched_control])

    # t-test
    t_stat_self, p_val_self = stats.ttest_ind(Y_self[matched_treated], Y_self[matched_control])
    t_stat_exp, p_val_exp = stats.ttest_ind(Y_expense[matched_treated], Y_expense[matched_control])

    print(f"\nPSM 因果效应估计:")
    print(f"  自付比例 ATE: {ate_self:+.6f} (p={p_val_self:.4f})")
    print(f"  次均费用 ATE: {ate_expense:+.2f} (p={p_val_exp:.4f})")

    if p_val_self < 0.05:
        direction = "降低" if ate_self < 0 else "增加"
        print(f"  结论: 城镇职工相比城乡居民, 自付比例显著{direction} |{ate_self:.6f}|")
    else:
        print(f"  结论: 自付比例差异不显著 (p={p_val_self:.4f})")

    # 保存 PSM 结果
    ps_results = {
        'ate_self_pay': float(ate_self),
        'ate_expense': float(ate_expense),
        'p_value_self': float(p_val_self),
        'p_value_expense': float(p_val_exp),
        'n_matched': len(matched_treated),
        'before_smd': before_sd.tolist(),
        'after_smd': after_sd.tolist(),
    }
    import json
    with open(os.path.join(MODEL_DIR, "psm_results.json"), 'w') as f:
        json.dump(ps_results, f, indent=2)

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))

    # 倾向性评分分布
    axes[0].hist(ps[T == 0], bins=30, alpha=0.5, label='城乡居民', color='blue')
    axes[0].hist(ps[T == 1], bins=30, alpha=0.5, label='城镇职工', color='red')
    axes[0].set_xlabel('Propensity Score')
    axes[0].set_ylabel('Count')
    axes[0].set_title('PS Distribution Before Matching')
    axes[0].legend()

    # SMD 对比
    x = np.arange(len(confounders))
    w = 0.35
    axes[1].barh(x - w/2, before_sd, w, label='Before Matching', color='red', alpha=0.7)
    axes[1].barh(x + w/2, after_sd, w, label='After Matching', color='green', alpha=0.7)
    axes[1].set_yticks(x)
    axes[1].set_yticklabels(confounders)
    axes[1].axvline(0.1, color='gray', linestyle='--', label='|SMD|=0.1')
    axes[1].axvline(-0.1, color='gray', linestyle='--')
    axes[1].set_xlabel('Standardized Mean Difference')
    axes[1].set_title('Covariate Balance')
    axes[1].legend()

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "psm_balance.png"), dpi=150)
    plt.close()
    print(f"  图表已保存: psm_balance.png")

    return ps_model, ps_results


# ============================================================
# 3. 双重机器学习 (Double ML)
# ============================================================

def double_ml(X, T, Y_self, Y_expense):
    print("\n" + "=" * 60)
    print("2.2 双重机器学习 (Double ML)")
    print("=" * 60)

    n = len(X)
    n_folds = 5
    kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)

    # 模型
    model_t = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
    model_y = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)

    # 结果1: 自付比例
    print("\n结果变量: 自付比例")
    ate_self, se_self = double_ml_estimate(X, T, Y_self, model_t, model_y, kf, n)
    ci_self = (ate_self - 1.96 * se_self, ate_self + 1.96 * se_self)
    print(f"  ATE: {ate_self:+.6f}")
    print(f"  SE:  {se_self:.6f}")
    print(f"  95% CI: [{ci_self[0]:+.6f}, {ci_self[1]:+.6f}]")
    print(f"  p-value: {2 * stats.norm.sf(abs(ate_self / se_self)):.4f}")

    # 结果2: 次均费用
    print("\n结果变量: 次均费用")
    ate_exp, se_exp = double_ml_estimate(X, T, Y_expense, model_t, model_y, kf, n)
    ci_exp = (ate_exp - 1.96 * se_exp, ate_exp + 1.96 * se_exp)
    print(f"  ATE: {ate_exp:+.2f}")
    print(f"  SE:  {se_exp:.2f}")
    print(f"  95% CI: [{ci_exp[0]:+.2f}, {ci_exp[1]:+.2f}]")
    print(f"  p-value: {2 * stats.norm.sf(abs(ate_exp / se_exp)):.4f}")

    dml_results = {
        'ate_self_pay': float(ate_self),
        'se_self_pay': float(se_self),
        'ci_self_pay': [float(ci_self[0]), float(ci_self[1])],
        'ate_expense': float(ate_exp),
        'se_expense': float(se_exp),
        'ci_expense': [float(ci_exp[0]), float(ci_exp[1])],
    }
    import json
    with open(os.path.join(MODEL_DIR, "double_ml_results.json"), 'w') as f:
        json.dump(dml_results, f, indent=2)

    # 可视化
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    effects = [ate_self, ate_exp]
    errors = [1.96 * se_self, 1.96 * se_exp]
    labels = ['Self-Pay Ratio', 'Avg Expense']
    for i, ax in enumerate(axes):
        ax.errorbar([0], [effects[i]], yerr=[errors[i]], fmt='o', capsize=10, color='blue')
        ax.axhline(y=0, color='red', linestyle='--', alpha=0.5)
        ax.set_title(f'Double ML ATE: {labels[i]}')
        ax.set_ylabel('ATE')
        ax.set_xticks([])

    plt.tight_layout()
    plt.savefig(os.path.join(MODEL_DIR, "double_ml_effects.png"), dpi=150)
    plt.close()
    print(f"  图表已保存: double_ml_effects.png")

    return dml_results


def double_ml_estimate(X, T, Y, model_t, model_y, kf, n):
    """Double ML estimator"""
    y_residuals = np.zeros(n)
    t_residuals = np.zeros(n)

    for train_idx, test_idx in kf.split(X):
        X_train, X_test = X[train_idx], X[test_idx]
        T_train, T_test = T[train_idx], T[test_idx]
        Y_train, Y_test = Y[train_idx], Y[test_idx]

        # E[T|X]
        model_t_clone = GradientBoostingClassifier(n_estimators=100, max_depth=3, random_state=42)
        model_t_clone.fit(X_train, T_train)
        t_pred = model_t_clone.predict_proba(X_test)[:, 1]

        # E[Y|X]
        model_y_clone = GradientBoostingRegressor(n_estimators=100, max_depth=3, random_state=42)
        model_y_clone.fit(X_train, Y_train)
        y_pred = model_y_clone.predict(X_test)

        t_residuals[test_idx] = T_test - t_pred
        y_residuals[test_idx] = Y_test - y_pred

    # ATE = E[Y_residual | T_residual] via regression
    mask = t_residuals != 0
    ate = np.mean(y_residuals[mask] * t_residuals[mask]) / np.mean(t_residuals[mask] ** 2)

    # Standard error
    score = y_residuals[mask] - ate * t_residuals[mask]
    se = np.sqrt(np.mean(score ** 2) / (np.sum(t_residuals[mask] ** 2) / n))

    return ate, se


# ============================================================
# Main
# ============================================================

def main():
    df, X, T, Y_self, Y_expense, confounders = prepare_data()

    # PSM
    ps_model, ps_results = propensity_score_matching(df, X, T, Y_self, Y_expense)

    # Double ML
    dml_results = double_ml(X, T, Y_self, Y_expense)

    print("\n" + "=" * 60)
    print("创新4 完成! 因果推断")
    print("=" * 60)
    print(f"PSM ATE (自付比): {ps_results['ate_self_pay']:+.6f}")
    print(f"Double ML ATE (自付比): {dml_results['ate_self_pay']:+.6f}")
    print(f"结果保存: {MODEL_DIR}/")


if __name__ == "__main__":
    main()