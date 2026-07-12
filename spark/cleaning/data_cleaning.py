#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医保大数据 - 阶段2: 数据清洗与预处理
清洗三张原始表 -> DWD 层 -> 维度表 -> 特征工程宽表(DWS)
"""

from pyspark.sql import SparkSession, DataFrame
from pyspark.sql.functions import (
    col, when, regexp_replace, regexp_extract, to_date, datediff,
    year, month, concat, lit, substring, length, trim, upper, lower,
    coalesce, round as spark_round, count, sum as spark_sum, avg,
    max as spark_max, min as spark_min, abs as spark_abs, stddev, median,
    collect_list, row_number, monotonically_increasing_id
)
from pyspark.sql.window import Window
from pyspark.sql.types import DoubleType, IntegerType, StringType, DateType
import sys

# ============================================================
# 诊断中英映射字典
# ============================================================
DIAGNOSIS_MAP = {
    "Pneumonia": "肺炎",
    "Coronary Heart Disease": "冠心病",
    "Hypertension": "高血压",
    "Diabetes": "糖尿病",
    "Gastritis": "胃炎",
    "Anemia": "贫血",
    "Fracture": "骨折",
    "Appendicitis": "阑尾炎",
    "Hyperthyroidism": "甲状腺功能亢进",
    "Cervical Spondylosis": "颈椎病",
    "Gastric Ulcer": "胃溃疡",
    "Bronchitis": "支气管炎",
    "Nephritis": "肾炎",
    "Hepatitis": "肝炎",
    "Arthritis": "关节炎",
    "Asthma": "哮喘",
    "Cholecystitis": "胆囊炎",
    "Pancreatitis": "胰腺炎",
    "Myocardial Infarction": "心肌梗死",
    "Cerebral Infarction": "脑梗死",
    "Pulmonary Tuberculosis": "肺结核",
    "Urinary Tract Infection": "尿路感染",
}

# 医院别名合并映射
HOSPITAL_ALIAS_MAP = {
    "第一人民医院": "市第一人民医院",
    "中心医院": "市中心医院",
}

# 险种标准化映射
INSURANCE_TYPE_MAP = {
    "城乡": "城乡居民",
    "城职": "城镇职工",
    "灵活": "灵活就业",
}

# 报销标志映射
REIMBURSABLE_MAP = {
    "Y": "是",
    "N": "否",
    "y": "是",
    "n": "否",
}


def get_spark():
    return SparkSession.builder \
        .appName("medical_insurance_cleaning") \
        .config("spark.sql.warehouse.dir", "hdfs://localhost:9000/user/hive/warehouse") \
        .config("spark.sql.catalogImplementation", "hive") \
        .config("spark.hadoop.javax.jdo.option.ConnectionURL", "jdbc:mysql://localhost:3306/hive_metastore?useSSL=false&serverTimezone=Asia/Shanghai") \
        .config("spark.hadoop.javax.jdo.option.ConnectionDriverName", "com.mysql.cj.jdbc.Driver") \
        .config("spark.hadoop.javax.jdo.option.ConnectionUserName", "YOUR_USER") \
        .config("spark.hadoop.javax.jdo.option.ConnectionPassword", "YOUR_PASSWORD") \
        .config("spark.hadoop.hive.metastore.schema.verification", "false") \
        .enableHiveSupport() \
        .getOrCreate()


def clean_insurance_info(spark: SparkSession) -> DataFrame:
    """清洗参保人信息表"""
    print("\n" + "=" * 60)
    print("2.1 清洗 insurance_info")
    print("=" * 60)

    df = spark.table("medical_insurance.ods_insurance_info")
    total_before = df.count()
    print(f"  原始行数: {total_before}")

    # 过滤掉疑似header行(person_id列值为'person_id'的行)
    df = df.filter(col("person_id") != "person_id")
    print(f"  去除header后: {df.count()}")

    # 去除重复 person_id (保留第一条)
    window = Window.partitionBy("person_id").orderBy("register_date")
    df = df.withColumn("rn", row_number().over(window)).filter(col("rn") == 1).drop("rn")
    print(f"  去重后: {df.count()}")

    # 险种标准化: 城乡->城乡居民, 城职->城镇职工, 灵活->灵活就业
    for short, full in INSURANCE_TYPE_MAP.items():
        df = df.withColumn("insurance_type",
                           when(col("insurance_type") == short, full).otherwise(col("insurance_type")))

    # 年龄处理: 越界值(0或>110)用身份证反推
    df = df.withColumn("age", col("age").cast(IntegerType()))
    df = df.withColumn("birth_year",
                       when((length(col("id_card")) == 18) & (col("id_card").isNotNull()),
                            substring(col("id_card"), 7, 4).cast(IntegerType())).otherwise(None))
    df = df.withColumn("age",
                       when((col("age") < 0) | (col("age") > 110),
                            when(col("birth_year").isNotNull(), lit(2026) - col("birth_year"))
                            .otherwise(45)).otherwise(col("age")))
    df = df.withColumn("age", when(col("age") < 0, 45).otherwise(col("age")))
    df = df.withColumn("age", when(col("age") > 110, 70).otherwise(col("age")))

    # 性别空值填补: 根据身份证第17位
    df = df.withColumn("gender_from_id",
                       when((length(col("id_card")) == 18) & (col("id_card").isNotNull()),
                            when(substring(col("id_card"), 17, 1).cast(IntegerType()) % 2 == 1, "男")
                            .otherwise("女")).otherwise(None))
    df = df.withColumn("gender",
                       when((trim(col("gender")) == "") | (col("gender").isNull()),
                            coalesce(col("gender_from_id"), lit("男")))
                       .otherwise(col("gender")))

    # 姓名空值填补
    df = df.withColumn("name",
                       when(trim(col("name")) == "", None).otherwise(col("name")))

    # 地区空值填补: 用最频繁地区
    most_common_region = df.groupBy("region").count() \
        .orderBy(col("count").desc()).first()[0]
    df = df.withColumn("region",
                       when((trim(col("region")) == "") | (col("region").isNull()),
                            most_common_region).otherwise(col("region")))

    # 身份证空值标记
    df = df.withColumn("id_card",
                       when(trim(col("id_card")) == "", None).otherwise(col("id_card")))

    # 注册日期空值处理
    df = df.withColumn("register_date",
                       when(trim(col("register_date")) == "", None).otherwise(col("register_date")))
    # 状态标准化
    df = df.withColumn("status", trim(col("status")))

    # 类型转换
    df = df.withColumn("age", col("age").cast(IntegerType()))

    # 清理中间列
    df = df.select("person_id", "name", "gender", "age", "id_card",
                   "insurance_type", "register_date", "status", "region")
    df = df.drop("birth_year", "gender_from_id")

    # 移除 region 为空的行
    df = df.filter(col("region").isNotNull() & (trim(col("region")) != ""))

    print(f"  清洗后行数: {df.count()}")
    return df


def clean_medical_record(spark: SparkSession) -> DataFrame:
    """清洗就诊记录表"""
    print("\n" + "=" * 60)
    print("2.2 清洗 medical_record")
    print("=" * 60)

    df = spark.table("medical_insurance.ods_medical_record")
    df = df.filter(col("record_id") != "record_id")
    print(f"  原始行数: {df.count()}")

    # 日期格式统一: 处理 yyyy-MM-dd 和 yyyy/MM/dd
    df = df.withColumn("visit_date", trim(col("visit_date")))
    df = df.withColumn("visit_date",
                       when(col("visit_date").contains("/"),
                            to_date(col("visit_date"), "yyyy/MM/dd"))
                       .otherwise(to_date(col("visit_date"), "yyyy-MM-dd")))

    # 诊断中英归一化
    for en_name, cn_name in DIAGNOSIS_MAP.items():
        df = df.withColumn("diagnosis",
                           when(trim(col("diagnosis")) == en_name, cn_name)
                           .otherwise(col("diagnosis")))

    # 医院别名合并
    for alias, standard in HOSPITAL_ALIAS_MAP.items():
        df = df.withColumn("hospital",
                           when(col("hospital") == alias, standard)
                           .otherwise(col("hospital")))

    # 科室标准化: 去除空格
    df = df.withColumn("department", trim(col("department")))

    # 就诊类型标准化
    df = df.withColumn("visit_type", trim(col("visit_type")))

    # 诊断ICD编码 (简化映射)
    icd_map = spark.createDataFrame(
        [(k, v) for k, v in DIAGNOSIS_MAP.items() if k], ["diagnosis", "diagnosis_en"]
    )
    # 使用简单的数字编码
    df = df.withColumn("diagnosis_icd", concat(lit("ICD-"), substring(col("diagnosis"), 1, 1)))

    # 添加年月分区列
    df = df.withColumn("year_month", concat(
        year(col("visit_date")).cast("string"),
        lit("-"),
        when(month(col("visit_date")) < 10,
             concat(lit("0"), month(col("visit_date")).cast("string")))
        .otherwise(month(col("visit_date")).cast("string"))
    ))

    # 过滤无效日期
    df = df.filter(col("visit_date").isNotNull())

    print(f"  清洗后行数: {df.count()}")
    return df


def clean_expense_detail(spark: SparkSession) -> DataFrame:
    """清洗费用明细表"""
    print("\n" + "=" * 60)
    print("2.3 清洗 expense_detail")
    print("=" * 60)

    df = spark.table("medical_insurance.ods_expense_detail")
    df = df.filter(col("detail_id") != "detail_id")
    print(f"  原始行数: {df.count()}")

    # 报销标志标准化: Y/N -> 是/否
    for key, val in REIMBURSABLE_MAP.items():
        df = df.withColumn("reimbursable",
                           when(trim(col("reimbursable")) == key, val)
                           .otherwise(col("reimbursable")))

    # 类型转换
    df = df.withColumn("quantity", col("quantity").cast(IntegerType()))
    df = df.withColumn("unit_price", col("unit_price").cast(DoubleType()))
    df = df.withColumn("total_amount", col("total_amount").cast(DoubleType()))
    df = df.withColumn("reimbursed_amount", col("reimbursed_amount").cast(DoubleType()))
    df = df.withColumn("self_paid_amount", col("self_paid_amount").cast(DoubleType()))

    # 负总额修正: 取绝对值
    df = df.withColumn("total_amount", spark_abs(col("total_amount")))

    # 报销+自付>总额的逻辑错误修正: 按总额重新计算
    df = df.withColumn("_sum_check",
                       col("reimbursed_amount") + col("self_paid_amount"))
    df = df.withColumn("self_paid_amount",
                       when(col("_sum_check") > col("total_amount") + 0.01,
                            col("total_amount") - col("reimbursed_amount"))
                       .otherwise(col("self_paid_amount")))
    # 自付额不能为负
    df = df.withColumn("self_paid_amount",
                       when(col("self_paid_amount") < 0, 0.0)
                       .otherwise(col("self_paid_amount")))
    df = df.withColumn("reimbursed_amount",
                       when(col("reimbursed_amount") < 0, 0.0)
                       .otherwise(col("reimbursed_amount")))

    # 异常单价修正: 用同项目类别的中位数替换
    median_prices = df.groupBy("item_category").agg(
        avg("unit_price").alias("_avg_price"),
        spark_max("unit_price").alias("_max_price")
    )
    # 标记异常: 单价 > 同类别平均值*5 或 单价为0但数量>0
    df = df.join(median_prices, "item_category", "left")
    df = df.withColumn("unit_price",
                       when((col("unit_price") > col("_avg_price") * 5) & (col("unit_price") > 0),
                            col("_avg_price"))
                       .when((col("unit_price") == 0) & (col("quantity") > 0),
                             col("_avg_price"))
                       .otherwise(col("unit_price")))
    # 重新计算总额
    df = df.withColumn("total_amount",
                       when(col("quantity") > 0,
                            spark_round(col("quantity") * col("unit_price"), 2))
                       .otherwise(col("total_amount")))

    # 去掉中间列
    df = df.select("detail_id", "record_id", "item_name", "item_category",
                   "quantity", "unit_price", "total_amount", "reimbursable",
                   "reimbursed_amount", "self_paid_amount")

    # 关联 medical_record 获取日期
    df_records = spark.table("medical_insurance.ods_medical_record") \
        .filter(col("record_id") != "record_id") \
        .select("record_id", "visit_date")
    df_records = df_records.withColumn("visit_date", trim(col("visit_date")))
    df_records = df_records.withColumn("visit_date",
                                       when(col("visit_date").contains("/"),
                                            to_date(col("visit_date"), "yyyy/MM/dd"))
                                       .otherwise(to_date(col("visit_date"), "yyyy-MM-dd")))
    # 如果清洗后的 medical_record 已经作为 DWD，则从 DWD 读取
    df = df.join(df_records, "record_id", "left")
    df = df.withColumn("year_month", concat(
        year(col("visit_date")).cast("string"),
        lit("-"),
        when(month(col("visit_date")) < 10,
             concat(lit("0"), month(col("visit_date")).cast("string")))
        .otherwise(month(col("visit_date")).cast("string"))
    ))
    df = df.drop("visit_date")

    print(f"  清洗后行数: {df.count()}")
    return df


def generate_quality_report(spark: SparkSession):
    """生成数据质量报告 -> ads_quality_report"""
    print("\n" + "=" * 60)
    print("2.4 数据质量报告")
    print("=" * 60)

    reports = []

    # --- insurance_info 质量检查 ---
    df_ins = spark.table("medical_insurance.ods_insurance_info") \
        .filter(col("person_id") != "person_id")
    total = df_ins.count()

    # 完整性: 非空检查
    for col_name in ["name", "gender", "id_card", "region"]:
        null_count = df_ins.filter(
            col(col_name).isNull() | (trim(col(col_name)) == "")
        ).count()
        reports.append(("ods_insurance_info", "完整性",
                         f"{col_name} 非空", total, total - null_count, null_count,
                         round((total - null_count) / total * 100, 2) if total > 0 else 0, ""))

    # 一致性: 险种值域
    valid_types = ["城镇职工", "城乡居民", "灵活就业"]
    invalid_type = df_ins.filter(~col("insurance_type").isin(valid_types)).count()
    reports.append(("ods_insurance_info", "一致性",
                     "险种标准值域", total, total - invalid_type, invalid_type,
                     round((total - invalid_type) / total * 100, 2) if total > 0 else 0,
                     "包含缩写: 城乡/城职/灵活"))

    # 唯一性: person_id 重复
    total_unique = df_ins.select("person_id").distinct().count()
    reports.append(("ods_insurance_info", "唯一性",
                     "person_id 唯一", total, total_unique, total - total_unique,
                     round(total_unique / total * 100, 2) if total > 0 else 0, ""))

    # 有效性: 年龄范围
    df_ins_num = df_ins.withColumn("age_int", col("age").cast(IntegerType()))
    invalid_age = df_ins_num.filter(
        (col("age_int") < 0) | (col("age_int") > 110)
    ).count()
    reports.append(("ods_insurance_info", "有效性",
                     "年龄 0-110", total, total - invalid_age, invalid_age,
                     round((total - invalid_age) / total * 100, 2) if total > 0 else 0,
                     "含有0岁或>110岁异常值"))

    # --- medical_record 质量检查 ---
    df_rec = spark.table("medical_insurance.ods_medical_record") \
        .filter(col("record_id") != "record_id")
    total_rec = df_rec.count()

    # 一致性: 诊断中英混杂
    df_rec_check = df_rec.withColumn("is_english",
                                     when(substring(col("diagnosis"), 1, 1).rlike("[A-Za-z]"), 1).otherwise(0))
    en_count = df_rec_check.filter(col("is_english") == 1).count()
    reports.append(("ods_medical_record", "一致性",
                     "诊断语言统一", total_rec, total_rec - en_count, en_count,
                     round((total_rec - en_count) / total_rec * 100, 2) if total_rec > 0 else 0,
                     "英文诊断需映射"))

    # 一致性: 日期格式
    slash_count = df_rec.filter(col("visit_date").contains("/")).count()
    reports.append(("ods_medical_record", "一致性",
                     "日期格式统一", total_rec, total_rec - slash_count, slash_count,
                     round((total_rec - slash_count) / total_rec * 100, 2) if total_rec > 0 else 0,
                     "含/分隔符需统一"))

    # --- expense_detail 质量检查 ---
    df_exp = spark.table("medical_insurance.ods_expense_detail") \
        .filter(col("detail_id") != "detail_id")
    total_exp = df_exp.count()

    # 一致性: 报销标志
    df_exp_check = df_exp.withColumn("reimb_valid",
                                     when(trim(col("reimbursable")).isin("Y", "N", "是", "否"), 1).otherwise(0))
    invalid_reimb = df_exp_check.filter(col("reimb_valid") == 0).count()
    reports.append(("ods_expense_detail", "一致性",
                     "报销标志编码", total_exp, total_exp - invalid_reimb, invalid_reimb,
                     round((total_exp - invalid_reimb) / total_exp * 100, 2) if total_exp > 0 else 0,
                     "Y/N和是/否混用"))

    # 有效性: 负总额
    neg_count = df_exp.filter(col("total_amount").cast(DoubleType()) < 0).count()
    reports.append(("ods_expense_detail", "有效性",
                     "非负总额", total_exp, total_exp - neg_count, neg_count,
                     round((total_exp - neg_count) / total_exp * 100, 2) if total_exp > 0 else 0,
                     "含有负总额"))

    # 逻辑检查: 报销+自付=总额
    df_exp_check2 = df_exp.withColumn("diff",
                                      col("total_amount").cast(DoubleType()) -
                                      (col("reimbursed_amount").cast(DoubleType()) +
                                       col("self_paid_amount").cast(DoubleType())))
    mismatch = df_exp_check2.filter(spark_abs(col("diff")) > 0.01).count()
    reports.append(("ods_expense_detail", "完整性",
                     "报销+自付=总额", total_exp, total_exp - mismatch, mismatch,
                     round((total_exp - mismatch) / total_exp * 100, 2) if total_exp > 0 else 0,
                     "总额≠报销+自付"))

    report_df = spark.createDataFrame(reports, [
        "table_name", "check_dimension", "check_rule",
        "total_rows", "pass_rows", "fail_rows", "pass_rate", "sample_issues"
    ])
    report_df.show(truncate=False)
    return report_df


def load_dimension_tables(spark: SparkSession, df_ins: DataFrame, df_rec: DataFrame):
    """加载维度表"""
    print("\n" + "=" * 60)
    print("加载维度表")
    print("=" * 60)

    # dim_person
    df_ins = df_ins.withColumn("age_group",
                               when(col("age") <= 18, "未成年")
                               .when(col("age") <= 35, "青年")
                               .when(col("age") <= 50, "中年")
                               .when(col("age") <= 65, "中老年")
                               .otherwise("老年"))
    df_ins.select("person_id", "name", "gender", "age", "age_group",
                  "insurance_type", "region", "register_date", "status") \
        .write.mode("overwrite").insertInto("medical_insurance.dim_person")

    # dim_hospital
    hospitals = df_rec.select("hospital").distinct().collect()
    hospital_data = [(i, r[0], r[0], "三级") for i, r in enumerate(hospitals)]
    spark.createDataFrame(hospital_data, ["hospital_id", "hospital_name", "hospital_alias", "hospital_level"]) \
        .write.mode("overwrite").insertInto("medical_insurance.dim_hospital")

    # dim_department
    departments = df_rec.select("department").distinct().collect()
    dept_data = [(i, r[0]) for i, r in enumerate(departments)]
    spark.createDataFrame(dept_data, ["department_id", "department_name"]) \
        .write.mode("overwrite").insertInto("medical_insurance.dim_department")

    # dim_diagnosis
    diagnoses = df_rec.select("diagnosis").distinct().collect()
    diag_data = []
    for r in diagnoses:
        d = r[0]
        icd = "ICD-" + d[:2] if d else "ICD-XX"
        diag_data.append((d, icd, d, "", "常见病"))
    spark.createDataFrame(diag_data, ["diagnosis_name", "diagnosis_icd", "diagnosis_cn", "diagnosis_en", "category"]) \
        .write.mode("overwrite").insertInto("medical_insurance.dim_diagnosis")

    # dim_insurance_type
    spark.createDataFrame(
        [(1, "城镇职工"), (2, "城乡居民"), (3, "灵活就业")],
        ["type_id", "type_name"]
    ).write.mode("overwrite").insertInto("medical_insurance.dim_insurance_type")

    # dim_date
    date_data = []
    for y in range(2023, 2026):
        for m in range(1, 13):
            date_id = f"{y}{m:02d}"
            q = (m - 1) // 3 + 1
            ym = f"{y}-{m:02d}"
            date_data.append((date_id, y, m, q, ym))
    spark.createDataFrame(date_data, ["date_id", "year", "month", "quarter", "year_month"]) \
        .write.mode("overwrite").insertInto("medical_insurance.dim_date")

    print("  维度表加载完成")


def feature_engineering(spark: SparkSession, df_ins: DataFrame, df_rec: DataFrame, df_exp: DataFrame):
    """
    特征工程: 构建 DWS 宽表
    - dws_person_profile: 参保人画像
    - dws_visit_aggregation: 就诊事件宽表
    - dws_expense_aggregation: 费用聚合宽表
    """
    print("\n" + "=" * 60)
    print("2.5 特征工程 - 构建 DWS 宽表")
    print("=" * 60)

    # --- dws_person_profile: 参保人画像宽表 ---
    print("  构建 dws_person_profile...")

    # 按就诊次数聚合
    visit_agg = df_rec.groupBy("person_id").agg(
        count("record_id").alias("total_visits"),
        spark_sum(when(col("visit_type") == "门诊", 1).otherwise(0)).alias("total_outpatient"),
        spark_sum(when(col("visit_type") == "住院", 1).otherwise(0)).alias("total_inpatient"),
        spark_sum(when(col("visit_type") == "急诊", 1).otherwise(0)).alias("total_emergency"),
        spark_min("visit_date").alias("first_visit_date"),
        spark_max("visit_date").alias("last_visit_date")
    )

    # 按费用聚合
    expense_agg = df_exp.groupBy("record_id").agg(
        spark_sum("total_amount").alias("total_amount"),
        spark_sum("reimbursed_amount").alias("reimbursed_amount"),
        spark_sum("self_paid_amount").alias("self_paid_amount")
    )
    # 关联 record->person
    expense_by_person = df_rec.select("record_id", "person_id") \
        .join(expense_agg, "record_id", "inner") \
        .groupBy("person_id").agg(
            spark_sum("total_amount").alias("total_expense"),
            spark_sum("reimbursed_amount").alias("total_reimbursed"),
            spark_sum("self_paid_amount").alias("total_self_paid")
        )

    # 合并
    df_ins = df_ins.withColumn("age_group",
                               when(col("age") <= 18, "未成年")
                               .when(col("age") <= 35, "青年")
                               .when(col("age") <= 50, "中年")
                               .when(col("age") <= 65, "中老年")
                               .otherwise("老年"))

    profile = df_ins \
        .join(visit_agg, "person_id", "left") \
        .join(expense_by_person, "person_id", "left")

    profile = profile.withColumn("avg_reimbursement_rate",
                                 when(col("total_expense") > 0,
                                      spark_round(col("total_reimbursed") / col("total_expense") * 100, 2))
                                 .otherwise(0.0))

    # 风险等级: 按费用排序
    profile = profile.withColumn("risk_level",
                                 when(col("total_expense") > 100000, "高风险")
                                 .when(col("total_expense") > 50000, "中风险")
                                 .otherwise("低风险"))

    profile = profile.fillna({
        "total_visits": 0, "total_outpatient": 0, "total_inpatient": 0,
        "total_emergency": 0, "total_expense": 0.0, "total_reimbursed": 0.0,
        "total_self_paid": 0.0, "avg_reimbursement_rate": 0.0
    })

    profile.select("person_id", "name", "gender", "age", "age_group",
                   "insurance_type", "region", "status",
                   "total_visits", "total_outpatient", "total_inpatient", "total_emergency",
                   "total_expense", "total_reimbursed", "total_self_paid",
                   "avg_reimbursement_rate", "first_visit_date", "last_visit_date", "risk_level") \
        .write.mode("overwrite").insertInto("medical_insurance.dws_person_profile")
    print(f"    dws_person_profile: {profile.count()} rows")

    # --- dws_visit_aggregation: 就诊事件宽表 ---
    print("  构建 dws_visit_aggregation...")

    # 费用聚合到record级别
    expense_by_record = df_exp.groupBy("record_id").agg(
        spark_sum("total_amount").alias("total_amount"),
        spark_sum("reimbursed_amount").alias("reimbursed_amount"),
        spark_sum("self_paid_amount").alias("self_paid_amount"),
        count("detail_id").alias("item_count")
    )

    visit_wide = df_rec.join(expense_by_record, "record_id", "left") \
        .join(df_ins.select("person_id", "age", "age_group", "gender",
                            "insurance_type", "region"), "person_id", "left")

    visit_wide = visit_wide.withColumn("reimbursement_rate",
                                       when(col("total_amount") > 0,
                                            spark_round(col("reimbursed_amount") / col("total_amount") * 100, 2))
                                       .otherwise(0.0))

    visit_wide = visit_wide.fillna({
        "total_amount": 0.0, "reimbursed_amount": 0.0,
        "self_paid_amount": 0.0, "reimbursement_rate": 0.0, "item_count": 0
    })

    visit_wide = visit_wide.withColumn("year_month", concat(
        year(col("visit_date")).cast("string"),
        lit("-"),
        when(month(col("visit_date")) < 10,
             concat(lit("0"), month(col("visit_date")).cast("string")))
        .otherwise(month(col("visit_date")).cast("string"))
    ))

    visit_wide.select("record_id", "person_id", "visit_date", "year_month",
                      "hospital", "department", "diagnosis", "diagnosis_icd",
                      "visit_type", "total_amount", "reimbursed_amount",
                      "self_paid_amount", "reimbursement_rate", "item_count",
                      "age", "age_group", "gender", "insurance_type", "region") \
        .write.mode("overwrite").insertInto("medical_insurance.dws_visit_aggregation")
    print(f"    dws_visit_aggregation: {visit_wide.count()} rows")

    # --- dws_expense_aggregation: 费用聚合宽表 ---
    print("  构建 dws_expense_aggregation...")

    # 关联 record 获取维度
    expense_with_dims = df_exp.join(
        df_rec.select("record_id", "visit_date", "visit_type", "diagnosis", "person_id"),
        "record_id", "left"
    ).join(
        df_ins.select("person_id", "insurance_type", "region"),
        "person_id", "left"
    )

    expense_with_dims = expense_with_dims.withColumn("year_month", concat(
        year(col("visit_date")).cast("string"),
        lit("-"),
        when(month(col("visit_date")) < 10,
             concat(lit("0"), month(col("visit_date")).cast("string")))
        .otherwise(month(col("visit_date")).cast("string"))
    ))

    expense_agg = expense_with_dims.groupBy(
        "year_month", "region", "insurance_type", "visit_type", "diagnosis", "item_category"
    ).agg(
        count("detail_id").alias("visit_count"),
        spark_sum("total_amount").alias("total_expense"),
        spark_sum("reimbursed_amount").alias("total_reimbursed"),
        spark_sum("self_paid_amount").alias("total_self_paid")
    )

    expense_agg = expense_agg.withColumn("avg_expense",
                                         spark_round(col("total_expense") / col("visit_count"), 2))
    expense_agg = expense_agg.withColumn("avg_reimbursement_rate",
                                         when(col("total_expense") > 0,
                                              spark_round(col("total_reimbursed") / col("total_expense") * 100, 2))
                                         .otherwise(0.0))

    expense_agg.write.mode("overwrite").insertInto("medical_insurance.dws_expense_aggregation")
    print(f"    dws_expense_aggregation: {expense_agg.count()} rows")


def main():
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    print("=" * 60)
    print("医保大数据 - 阶段2: 数据清洗与预处理")
    print("=" * 60)

    # 2.1 清洗参保人表
    df_ins_clean = clean_insurance_info(spark)

    # 2.2 清洗就诊表
    df_rec_clean = clean_medical_record(spark)

    # 2.3 清洗费用表
    df_exp_clean = clean_expense_detail(spark)

    # 写入 DWD 层
    print("\n" + "=" * 60)
    print("写入 DWD 层")
    print("=" * 60)

    df_ins_clean.write.mode("overwrite").insertInto("medical_insurance.dwd_insurance_info")
    print(f"  dwd_insurance_info: {df_ins_clean.count()} rows")

    df_rec_clean.write.mode("overwrite").insertInto("medical_insurance.dwd_medical_record")
    print(f"  dwd_medical_record: {df_rec_clean.count()} rows")

    df_exp_clean.write.mode("overwrite").insertInto("medical_insurance.dwd_expense_detail")
    print(f"  dwd_expense_detail: {df_exp_clean.count()} rows")

    # 2.4 数据质量报告
    quality_report = generate_quality_report(spark)
    quality_report.write.mode("overwrite").insertInto("medical_insurance.ads_quality_report")
    print("  质量报告已写入 ads_quality_report")

    # 加载维度表
    load_dimension_tables(spark, df_ins_clean, df_rec_clean)

    # 2.5 特征工程
    feature_engineering(spark, df_ins_clean, df_rec_clean, df_exp_clean)

    print("\n" + "=" * 60)
    print("阶段2 完成!")
    print("=" * 60)

    spark.stop()


if __name__ == "__main__":
    main()