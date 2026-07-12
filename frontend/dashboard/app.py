#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医保大数据可视化平台 - Flask 后端
大屏驾驶舱 + 后台管理系统
"""

import os
import json
import time
import functools
import joblib
import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_from_directory
from flask_cors import CORS

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "public", "data")

app = Flask(__name__, static_folder="static", template_folder="templates")
CORS(app)

# In-memory cache with TTL (30s for files that never change = effectively permanent)
_cache = {}
_cache_ttl = {}

def load_json(filename, ttl=300):
    now = time.time()
    if filename in _cache and now - _cache_ttl.get(filename, 0) < ttl:
        return _cache[filename]
    path = os.path.join(DATA_DIR, filename)
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        _cache[filename] = data
        _cache_ttl[filename] = now
        return data
    return {}

def invalidate_cache(filename=None):
    if filename:
        _cache.pop(filename, None)
        _cache_ttl.pop(filename, None)
    else:
        _cache.clear()
        _cache_ttl.clear()

# Preload model at startup
try:
    _model_path = os.path.join(DATA_DIR, "expense_regressor.pkl")
    _expense_model = joblib.load(_model_path)
except Exception:
    _expense_model = None


# ============================================================
# 页面路由
# ============================================================

@app.route("/")
def cockpit():
    return send_from_directory("templates", "dashboard.html")


@app.route("/admin")
def admin():
    return send_from_directory("templates", "admin.html")


# ============================================================
# 大屏驾驶舱 API
# ============================================================

@app.route("/api/kpi")
def api_kpi():
    return jsonify(load_json("kpi.json"))

@app.route("/api/monthly_trend")
def api_monthly_trend():
    return jsonify(load_json("monthly_trend.json"))

@app.route("/api/insurance_type")
def api_insurance_type():
    return jsonify(load_json("insurance_type.json"))

@app.route("/api/heatmap")
def api_heatmap():
    return jsonify(load_json("heatmap_hospital_dept.json"))

@app.route("/api/expense_pie")
def api_expense_pie():
    return jsonify(load_json("expense_pie.json"))

# ① 河南省地图
@app.route("/api/region_summary")
def api_region_summary():
    return jsonify(load_json("region_summary.json"))

# ② 桑基图
@app.route("/api/sankey")
def api_sankey():
    return jsonify(load_json("sankey_data.json"))

# ③ 瀑布图
@app.route("/api/waterfall")
def api_waterfall():
    return jsonify(load_json("waterfall_data.json"))

# ④ 异常TopN
@app.route("/api/anomaly_topn")
def api_anomaly_topn():
    return jsonify(load_json("anomaly_topn.json"))

# ⑤ 政策沙盘
@app.route("/api/sandbox")
def api_sandbox():
    return jsonify(load_json("scenario_results.json"))

@app.route("/api/sandbox/simulate", methods=["POST"])
def api_sandbox_simulate():
    try:
        params = request.json
        delta = params.get("reimb_rate_delta", 0)
        deductible_delta = params.get("deductible_delta", 0)

        df = pd.DataFrame(load_json("high_risk_patients.json"))
        total_expense = df["total_expense"].sum()
        current_rate = 0.56
        new_rate = max(0, min(0.95, current_rate + delta / 100.0))

        old_reimb = total_expense * current_rate
        moral_hazard = abs(delta) * 0.002
        new_expense = total_expense * (1 + moral_hazard)
        new_reimb = new_expense * new_rate
        fund_change = new_reimb - old_reimb

        benefited = int((df["total_expense"] * new_rate > df["total_expense"] * current_rate).sum())

        return jsonify({
            "fund_change": round(float(fund_change), 2),
            "fund_change_pct": round(float(fund_change / old_reimb * 100), 2) if old_reimb > 0 else 0,
            "benefit_ratio": round(float(benefited / len(df) * 100), 2),
            "old_fund": round(float(old_reimb), 2),
            "new_fund": round(float(new_reimb), 2),
            "new_rate_pct": round(float(new_rate * 100), 2),
        })
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# ⑥ 因果推断
@app.route("/api/causal")
def api_causal():
    return jsonify({
        "psm": load_json("psm_results.json"),
        "double_ml": load_json("double_ml_results.json")
    })


# ============================================================
# 后台管理系统 API
# ============================================================

# 数据质量监控
@app.route("/api/quality_report")
def api_quality_report():
    return jsonify(load_json("quality_report.json"))

# 高风险人员名单 (分页)
@app.route("/api/high_risk_patients")
def api_high_risk_patients():
    data = load_json("high_risk_patients.json")
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 15))
    search = request.args.get("search", "").strip()
    age_filter = request.args.get("age_group", "")
    risk_filter = request.args.get("risk_level", "")

    filtered = data
    if search:
        filtered = [r for r in filtered if search.lower() in r["person_id"].lower()]
    if age_filter:
        filtered = [r for r in filtered if r["age_group"] == age_filter]
    if risk_filter:
        filtered = [r for r in filtered if r["risk_level"] == risk_filter]

    total = len(filtered)
    start = (page - 1) * per_page
    page_data = filtered[start:start + per_page]

    return jsonify({
        "total": total, "page": page, "per_page": per_page,
        "total_pages": (total + per_page - 1) // per_page,
        "data": page_data
    })

# 就诊明细查询 (分页)
@app.route("/api/visit_details")
def api_visit_details():
    data = load_json("visit_details.json")
    page = int(request.args.get("page", 1))
    per_page = int(request.args.get("per_page", 15))
    search = request.args.get("search", "").strip()
    hospital_filter = request.args.get("hospital", "")
    type_filter = request.args.get("visit_type", "")

    filtered = data
    if search:
        filtered = [r for r in filtered if search.lower() in r.get("person_id","").lower() or search.lower() in r.get("record_id","").lower()]
    if hospital_filter:
        filtered = [r for r in filtered if r.get("hospital") == hospital_filter]
    if type_filter:
        filtered = [r for r in filtered if r.get("visit_type") == type_filter]

    total = len(filtered)
    start = (page - 1) * per_page
    page_data = filtered[start:start + per_page]

    hospitals = sorted(set(r.get("hospital","") for r in data))
    visit_types = sorted(set(r.get("visit_type","") for r in data))

    return jsonify({
        "total": total, "page": page, "per_page": per_page,
        "total_pages": (total + per_page - 1) // per_page,
        "data": page_data,
        "hospitals": hospitals,
        "visit_types": visit_types
    })

# 模型管理
@app.route("/api/models")
def api_models():
    models = []
    model_files = {
        "expense_regressor.pkl": {"name": "费用回归模型", "type": "XGBoost Regressor", "task": "预测次均费用", "metric": "R²=0.95, RMSE=7280"},
        "high_cost_classifier.pkl": {"name": "高费用风险分类", "type": "XGBoost Classifier", "task": "Top10%风险预测", "metric": "AUC=0.9995, F1=0.97"},
        "visit_type_classifier.pkl": {"name": "就诊类型分类", "type": "XGBoost Classifier", "task": "门诊/住院/急诊", "metric": "Accuracy=100%"},
        "trajectory_transformer.pt": {"name": "就诊轨迹Transformer", "type": "Transformer Encoder", "task": "下次诊断预测+异常检测", "metric": "Acc=6%, 异常检出20人"},
    }
    for fname, info in model_files.items():
        path = os.path.join(DATA_DIR, fname)
        if os.path.exists(path):
            size = os.path.getsize(path)
            models.append({
                "file": fname,
                "name": info["name"],
                "type": info["type"],
                "task": info["task"],
                "metric": info["metric"],
                "size_kb": round(size / 1024, 1),
                "status": "已加载"
            })
    return jsonify(models)

# 费用预测推理
@app.route("/api/predict_expense", methods=["POST"])
def api_predict_expense():
    try:
        if _expense_model is None:
            return jsonify({"error": "模型未加载，请检查模型文件是否存在"}), 503
        data = request.json
        if not data or "features" not in data:
            return jsonify({"error": "缺少 features 参数"}), 400
        features = np.array(data["features"]).reshape(1, -1).astype(np.float32)
        pred = float(_expense_model.predict(features)[0])
        return jsonify({"predicted_expense": round(max(pred, 0.0), 2)})
    except Exception as e:
        return jsonify({"error": str(e)}), 500

# 静态文件
@app.route("/data/<path:filename>")
def serve_data(filename):
    return send_from_directory(DATA_DIR, filename)

# 特征重要性 (3个模型)
@app.route("/api/feature_importance")
def api_feature_importance():
    return jsonify(load_json("feature_importance.json"))

# Transformer 训练曲线
@app.route("/api/training_curve")
def api_training_curve():
    return jsonify(load_json("training_curve.json"))

# PSM 平衡度
@app.route("/api/psm_balance")
def api_psm_balance():
    return jsonify(load_json("psm_balance.json"))

@app.route("/img/<path:filename>")
def serve_img(filename):
    return send_from_directory(DATA_DIR, filename)


if __name__ == "__main__":
    print("=" * 55)
    print("  医保大数据可视化平台")
    print("  大屏驾驶舱: http://localhost:5050")
    print("  后台管理:   http://localhost:5050/admin")
    print("=" * 55)
    app.run(host="0.0.0.0", port=5050, debug=False, threaded=True)