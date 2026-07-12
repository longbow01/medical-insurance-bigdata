#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医保大数据 - 阶段4: 机器学习预测
4.1 费用回归 (XGBoost) - 预测次均费用
4.2 高费用风险分类 - Top10%费用风险
4.3 就诊类型分类 - 门诊/住院/急诊
4.4 模型评估 + SHAP 可解释性
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.metrics import (mean_squared_error, mean_absolute_error, r2_score,
                             accuracy_score, f1_score, roc_auc_score,
                             classification_report, confusion_matrix)
from sklearn.ensemble import RandomForestClassifier, GradientBoostingRegressor
import xgboost as xgb
import shap

plt.rcParams['font.sans-serif'] = ['SimHei', 'DejaVu Sans']
plt.rcParams['axes.unicode_minus'] = False

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data/ml")
MODEL_DIR = os.path.join(BASE_DIR, "python")
os.makedirs(MODEL_DIR, exist_ok=True)

# ============================================================
# 1. 数据加载与特征工程
# ============================================================

def load_and_prepare():
    print("=" * 60)
    print("数据加载与特征工程")
    print("=" * 60)

    df = pd.read_csv(os.path.join(DATA_DIR, "visit_aggregation.csv"))
    print(f"原始数据: {df.shape}")

    # 目标变量: 次均费用
    y_reg = df['total_amount'].values

    # 高费用风险标签: Top 10%
    threshold = np.percentile(y_reg, 90)
    y_risk = (y_reg >= threshold).astype(int)
    print(f"高费用阈值: {threshold:.2f}, 高风险比例: {y_risk.mean():.2%}")

    # 就诊类型标签
    le_type = LabelEncoder()
    y_type = le_type.fit_transform(df['visit_type'])
    type_names = le_type.classes_
    print(f"就诊类型: {list(type_names)}")

    # 特征工程
    features = df.copy()

    # 数值特征
    numeric_cols = ['age', 'item_count', 'reimbursement_rate', 'reimbursed_amount', 'self_paid_amount']
    for c in numeric_cols:
        features[c] = pd.to_numeric(features[c], errors='coerce').fillna(0)

    # 类别特征编码
    cat_cols = ['gender', 'insurance_type', 'region', 'hospital', 'department',
                'diagnosis', 'visit_type', 'age_group', 'year_month']

    # 使用 LabelEncoder
    encoders = {}
    for c in cat_cols:
        features[c] = features[c].fillna('未知')
        le = LabelEncoder()
        features[c + '_enc'] = le.fit_transform(features[c].astype(str))
        encoders[c] = le

    # 特征列
    feature_cols = numeric_cols + [c + '_enc' for c in cat_cols]
    X = features[feature_cols].values.astype(np.float32)

    # 特征名称
    feature_names = numeric_cols + cat_cols

    print(f"特征维度: {X.shape}")
    print(f"特征数: {len(feature_cols)}")

    # 数据划分
    X_train, X_test, y_reg_train, y_reg_test, y_risk_train, y_risk_test, y_type_train, y_type_test = \
        train_test_split(X, y_reg, y_risk, y_type, test_size=0.2, random_state=42, stratify=y_type)

    # 采样 5000 条用于 SHAP (避免内存溢出)
    X_shap = X_test[:min(1000, len(X_test))]

    result = {
        'X_train': X_train, 'X_test': X_test,
        'y_reg_train': y_reg_train, 'y_reg_test': y_reg_test,
        'y_risk_train': y_risk_train, 'y_risk_test': y_risk_test,
        'y_type_train': y_type_train, 'y_type_test': y_type_test,
        'X_shap': X_shap,
        'feature_names': feature_names,
        'type_names': type_names,
        'encoders': encoders,
        'df': df,
        'features': features,
    }
    return result


# ============================================================
# 4.1 费用回归 (XGBoost)
# ============================================================

def train_expense_regressor(data):
    print("\n" + "=" * 60)
    print("4.1 费用回归预测 (XGBoost)")
    print("=" * 60)

    model = xgb.XGBRegressor(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        verbosity=0, n_jobs=-1
    )
    model.fit(data['X_train'], data['y_reg_train'])

    y_pred = model.predict(data['X_test'])
    y_pred = np.maximum(y_pred, 0)  # 费用不能为负

    mse = mean_squared_error(data['y_reg_test'], y_pred)
    rmse = np.sqrt(mse)
    mae = mean_absolute_error(data['y_reg_test'], y_pred)
    r2 = r2_score(data['y_reg_test'], y_pred)

    print(f"  RMSE: {rmse:.2f}")
    print(f"  MAE:  {mae:.2f}")
    print(f"  R2:   {r2:.4f}")

    # 特征重要性
    importance = model.feature_importances_
    indices = np.argsort(importance)[::-1]
    print("\n  Top 10 特征重要性:")
    for i in range(min(10, len(indices))):
        print(f"    {data['feature_names'][indices[i]]:20s}: {importance[indices[i]]:.4f}")

    # 保存模型
    joblib.dump(model, os.path.join(MODEL_DIR, "expense_regressor.pkl"))
    print(f"\n  模型已保存: expense_regressor.pkl")

    return model, y_pred


# ============================================================
# 4.2 高费用风险分类
# ============================================================

def train_high_cost_classifier(data):
    print("\n" + "=" * 60)
    print("4.2 高费用风险人群分类 (XGBoost)")
    print("=" * 60)

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=5, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        scale_pos_weight=(1 - data['y_risk_train'].mean()) / data['y_risk_train'].mean(),
        verbosity=0, n_jobs=-1
    )
    model.fit(data['X_train'], data['y_risk_train'])

    y_pred = model.predict(data['X_test'])
    y_proba = model.predict_proba(data['X_test'])[:, 1]

    acc = accuracy_score(data['y_risk_test'], y_pred)
    f1 = f1_score(data['y_risk_test'], y_pred)
    auc = roc_auc_score(data['y_risk_test'], y_proba)

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC:       {auc:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(data['y_risk_test'], y_pred, target_names=['正常', '高风险']))

    joblib.dump(model, os.path.join(MODEL_DIR, "high_cost_classifier.pkl"))
    print(f"  模型已保存: high_cost_classifier.pkl")

    return model, y_proba


# ============================================================
# 4.3 就诊类型分类
# ============================================================

def train_visit_type_classifier(data):
    print("\n" + "=" * 60)
    print("4.3 就诊类型分类 (XGBoost)")
    print("=" * 60)

    model = xgb.XGBClassifier(
        n_estimators=200, max_depth=6, learning_rate=0.05,
        subsample=0.8, colsample_bytree=0.8, random_state=42,
        verbosity=0, n_jobs=-1
    )
    model.fit(data['X_train'], data['y_type_train'])

    y_pred = model.predict(data['X_test'])

    acc = accuracy_score(data['y_type_test'], y_pred)
    f1 = f1_score(data['y_type_test'], y_pred, average='weighted')

    print(f"  Accuracy:  {acc:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"\n  Classification Report:")
    print(classification_report(data['y_type_test'], y_pred, target_names=list(data['type_names'])))

    joblib.dump(model, os.path.join(MODEL_DIR, "visit_type_classifier.pkl"))
    print(f"  模型已保存: visit_type_classifier.pkl")

    return model


# ============================================================
# 4.4 SHAP 可解释性
# ============================================================

def shap_analysis(model, data, model_name):
    print(f"\n{'=' * 60}")
    print(f"4.4 SHAP 分析 - {model_name}")
    print("=" * 60)

    X_sample = data['X_shap']
    feature_names = data['feature_names']

    explainer = shap.TreeExplainer(model)
    shap_values = explainer.shap_values(X_sample)

    if isinstance(shap_values, list):
        shap_values = shap_values[1] if len(shap_values) > 1 else shap_values[0]

    # Summary plot
    fig, ax = plt.subplots(figsize=(10, 6))
    shap.summary_plot(shap_values, X_sample, feature_names=feature_names,
                      show=False, max_display=15)
    plt.tight_layout()
    fig_path = os.path.join(MODEL_DIR, f"shap_summary_{model_name}.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  SHAP summary plot saved: {fig_path}")

    # Feature importance bar plot
    mean_abs_shap = np.abs(shap_values).mean(axis=0)
    top_indices = np.argsort(mean_abs_shap)[-10:]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.barh(range(len(top_indices)), mean_abs_shap[top_indices])
    ax.set_yticks(range(len(top_indices)))
    ax.set_yticklabels([feature_names[i] for i in top_indices])
    ax.set_xlabel('Mean |SHAP Value|')
    ax.set_title(f'SHAP Feature Importance - {model_name}')
    plt.tight_layout()
    fig_path = os.path.join(MODEL_DIR, f"shap_bar_{model_name}.png")
    plt.savefig(fig_path, dpi=150, bbox_inches='tight')
    plt.close()
    print(f"  SHAP bar plot saved: {fig_path}")

    return shap_values


# ============================================================
# Main
# ============================================================

def main():
    data = load_and_prepare()

    # 4.1
    reg_model, y_pred_reg = train_expense_regressor(data)

    # 4.2
    risk_model, y_proba_risk = train_high_cost_classifier(data)

    # 4.3
    type_model = train_visit_type_classifier(data)

    # 4.4
    shap_analysis(reg_model, data, "expense_regressor")
    shap_analysis(risk_model, data, "high_cost_risk")

    print("\n" + "=" * 60)
    print("阶段4 完成!")
    print(f"模型保存目录: {MODEL_DIR}")
    print("=" * 60)


if __name__ == "__main__":
    main()