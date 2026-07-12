# 医保大数据可视化平台

Medical Insurance Big Data Platform — 基于河南医保数据的全链路大数据分析系统。

## 技术栈

| 层级 | 技术 |
|------|------|
| 数据存储 | Hadoop HDFS 3.3.6、Hive 3.1.3 |
| 数据计算 | Spark 3.5.6 (PySpark) |
| 元数据管理 | MySQL 8.0 (Hive Metastore) |
| 机器学习 | XGBoost、Transformer (PyTorch)、Double ML |
| 后端 | Flask (Python) |
| 前端 | Tailwind CSS + ECharts 5.5 |

## 数仓架构（4层模型）

```
ODS ──→ DWD ──→ DWS ──→ ADS
原始    清洗    汇总    应用
外部表  ORC     ORC     ORC
```

## 项目结构

```
├── hive/                          # Hive 建表 DDL
│   ├── create_tables.sql          # 19张表的完整 DDL
│   ├── execute_ddl.py             # DDL 执行器
│   └── rebuild_tables.py          # 非分区建表脚本
├── spark/
│   ├── cleaning/
│   │   └── data_cleaning.py       # 数据清洗 ETL 管线（ODS→DWD→DIM→DWS）
│   └── analysis/
│       └── data_analysis.py       # 数据分析管线（DWS→ADS）
├── python/
│   ├── ml_prediction.py           # XGBoost 模型训练（回归/分类）
│   ├── causal/
│   │   └── causal_inference.py    # 因果推断 PSM + Double ML
│   ├── sequence/
│   │   ├── patient_trajectory.py  # 就诊轨迹 Transformer + 异常检测
│   │   └── anomaly_scores.csv     # 异常检测结果
│   └── sandbox/
│       └── policy_sandbox.py      # 政策沙盘模拟引擎
├── data/ml/                       # ML 训练数据集 (CSV)
├── frontend/dashboard/
│   ├── app.py                     # Flask 后端 (24个 REST API)
│   ├── run.py                     # 启动脚本
│   ├── start.sh                   # 一键启动
│   ├── templates/
│   │   ├── dashboard.html         # 大屏驾驶舱 (13个 ECharts)
│   │   └── admin.html            # 后台管理系统
│   └── public/data/               # 前端数据文件 (19个 JSON + GeoJSON)
└── .gitignore
```

## 快速开始

### 前置要求

- Hadoop 3.x（HDFS + YARN）
- Spark 3.x（PySpark + Hive Support）
- Hive 3.x（Metastore）
- Python 3.10+（Flask + ECharts）
- Conda 环境（或 pip 安装依赖）

### 启动前端

```bash
cd frontend/dashboard
bash start.sh
```

访问：
- 驾驶舱: http://localhost:5050
- 后台管理: http://localhost:5050/admin

### 数据管线

1. 上传 CSV 到 HDFS → 建 ODS 外部表
2. 执行 `hive/execute_ddl.py` → 19张表
3. 执行 `spark/cleaning/data_cleaning.py` → ODS→DWD 清洗 → DWS 宽表
4. 执行 `spark/analysis/data_analysis.py` → DWS→ADS 分析
5. 执行 `python/ml_prediction.py` → XGBoost 训练
6. 执行 `python/causal/causal_inference.py` → 因果推断
7. 执行 `python/sequence/patient_trajectory.py` → Transformer 轨迹
8. 执行 `python/sandbox/policy_sandbox.py` → 沙盘模拟
9. 导出数据 JSON → `frontend/dashboard/public/data/`
10. 启动 Flask 前端展示

## 创新亮点

1. **Tailwind CSS 前端** — 以 Utility-First 范式替代传统 Bootstrap，暗色金融风格 UI
2. **就诊轨迹 Transformer** — 时序建模就医路径，异常检测
3. **因果推断** — PSM + Double ML 剔除混杂，评估政策真实效应
4. **政策沙盘** — 交互式 what-if 模拟，实时基金推演

## License

MIT
