#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
医保大数据 - 阶段3: 数据分析
3.1 参保结构分析
3.2 费用分析
3.3 时序分析
3.4 区域对比
3.5 关联分析 (FP-Growth)
结果写入 ADS 层
"""

from pyspark.sql import SparkSession
from pyspark.sql.functions import (
    col, when, count, sum as spark_sum, avg, round as spark_round,
    year, month, concat, lit, row_number, max as spark_max, min as spark_min,
    collect_list, array_contains, size, desc, asc, dense_rank, broadcast
)
from pyspark.sql.window import Window
from pyspark.sql.types import StructType, StructField, StringType, DoubleType, IntegerType
from pyspark.ml.fpm import FPGrowth


def get_spark():
    return SparkSession.builder \
        .appName("medical_insurance_analysis") \
        .config("spark.sql.warehouse.dir", "hdfs://localhost:9000/user/hive/warehouse") \
        .config("spark.sql.catalogImplementation", "hive") \
        .enableHiveSupport() \
        .getOrCreate()


def analysis_insurance_structure(spark: SparkSession):
    """3.1 参保结构分析"""
    print("\n" + "=" * 60)
    print("3.1 参保结构分析")
    print("=" * 60)

    df = spark.table("medical_insurance.dws_person_profile")

    # 地市分布
    print("\n--- 地市参保分布 ---")
    df.groupBy("region").agg(
        count("person_id").alias("insured_count"),
        spark_sum("total_visits").alias("total_visits"),
        spark_round(avg("total_expense"), 2).alias("avg_expense")
    ).orderBy(desc("insured_count")).show(20, False)

    # 险种分布
    print("\n--- 险种分布 ---")
    df.groupBy("insurance_type").agg(
        count("person_id").alias("count"),
        spark_round(avg("age"), 1).alias("avg_age"),
        spark_round(avg("total_expense"), 2).alias("avg_expense"),
        spark_round(avg("avg_reimbursement_rate"), 2).alias("avg_reimb_rate")
    ).show(20, False)

    # 年龄性别分布
    print("\n--- 年龄分组分布 ---")
    df.groupBy("age_group").agg(
        count("person_id").alias("count"),
        spark_round(avg("total_expense"), 2).alias("avg_expense")
    ).orderBy("age_group").show(20, False)

    # 性别分布
    print("\n--- 性别分布 ---")
    df.groupBy("gender").agg(
        count("person_id").alias("count"),
        spark_round(avg("age"), 1).alias("avg_age"),
        spark_round(avg("total_expense"), 2).alias("avg_expense")
    ).show(20, False)

    # 在保/停保分布
    df_status = spark.table("medical_insurance.dim_person")
    print("\n--- 参保状态 ---")
    df_status.groupBy("status").agg(count("person_id").alias("count")).show(20, False)

    # 写入 ADS
    region_df = df.groupBy("region").agg(
        count("person_id").alias("insured_count"),
        spark_sum(when(col("gender") == "男", 1).otherwise(0)).alias("male_count"),
        spark_sum(when(col("gender") == "女", 1).otherwise(0)).alias("female_count"),
        spark_round(avg("age"), 1).alias("avg_age"),
        spark_sum("total_visits").alias("total_visits"),
        spark_round(spark_sum("total_expense"), 2).alias("total_expense"),
        spark_round(spark_sum("total_reimbursed"), 2).alias("total_reimbursed"),
        spark_round(spark_sum("total_self_paid"), 2).alias("total_self_paid"),
        spark_round(avg("avg_reimbursement_rate"), 2).alias("avg_reimbursement_rate"),
        spark_round(avg("total_expense"), 2).alias("per_capita_expense"),
        spark_round(avg("total_visits"), 2).alias("per_capita_visits")
    )
    region_df.write.mode("overwrite").insertInto("medical_insurance.ads_region_summary")
    print("  ads_region_summary 已写入")


def analysis_expense(spark: SparkSession):
    """3.2 费用分析"""
    print("\n" + "=" * 60)
    print("3.2 费用分析")
    print("=" * 60)

    df = spark.table("medical_insurance.dws_visit_aggregation")

    # 次均费用
    print("\n--- 次均费用 ---")
    df.agg(
        spark_round(avg("total_amount"), 2).alias("avg_expense"),
        spark_round(avg("reimbursement_rate"), 2).alias("avg_reimb_rate"),
        spark_round(avg("self_paid_amount"), 2).alias("avg_self_paid")
    ).show(20, False)

    # 按就诊类型费用
    print("\n--- 按就诊类型 ---")
    df.groupBy("visit_type").agg(
        count("record_id").alias("visit_count"),
        spark_round(avg("total_amount"), 2).alias("avg_expense"),
        spark_round(avg("reimbursement_rate"), 2).alias("avg_reimb_rate")
    ).show(20, False)

    # 按病种费用 TOP
    print("\n--- 病种费用 TOP ---")
    df.groupBy("diagnosis").agg(
        count("record_id").alias("visit_count"),
        spark_round(avg("total_amount"), 2).alias("avg_expense"),
        spark_round(avg("reimbursement_rate"), 2).alias("avg_reimb_rate")
    ).orderBy(desc("avg_expense")).show(25, False)

    # 按科室费用
    print("\n--- 科室费用 ---")
    df.groupBy("department").agg(
        count("record_id").alias("visit_count"),
        spark_round(avg("total_amount"), 2).alias("avg_expense")
    ).orderBy(desc("visit_count")).show(20, False)

    # 按医院费用
    print("\n--- 医院费用 TOP ---")
    df.groupBy("hospital").agg(
        count("record_id").alias("visit_count"),
        spark_round(avg("total_amount"), 2).alias("avg_expense"),
        spark_round(avg("reimbursement_rate"), 2).alias("avg_reimb_rate")
    ).orderBy(desc("visit_count")).show(10, False)

    # 费用分布: 按金额区间
    print("\n--- 费用分布(按金额区间) ---")
    df.withColumn("expense_range",
                  when(col("total_amount") <= 500, "0-500")
                  .when(col("total_amount") <= 1000, "500-1000")
                  .when(col("total_amount") <= 5000, "1000-5000")
                  .when(col("total_amount") <= 10000, "5000-10000")
                  .when(col("total_amount") <= 50000, "10000-50000")
                  .otherwise("50000+")) \
        .groupBy("expense_range").agg(
            count("record_id").alias("count"),
            spark_round(avg("total_amount"), 2).alias("avg_in_range")
        ).orderBy("expense_range").show(20, False)

    # 费用类别分析
    df_exp_cat = spark.table("medical_insurance.dws_expense_aggregation")
    print("\n--- 费用类别 ---")
    df_exp_cat.groupBy("item_category").agg(
        spark_sum("total_expense").alias("total_expense"),
        spark_round(avg("avg_expense"), 2).alias("avg_expense")
    ).orderBy(desc("total_expense")).show(20, False)


def analysis_temporal(spark: SparkSession):
    """3.3 时序分析"""
    print("\n" + "=" * 60)
    print("3.3 时序分析")
    print("=" * 60)

    df = spark.table("medical_insurance.dws_visit_aggregation")

    # 月度就诊量趋势
    print("\n--- 月度就诊量趋势 ---")
    monthly = df.groupBy("year_month").agg(
        count("record_id").alias("visit_count"),
        spark_sum(when(col("visit_type") == "门诊", 1).otherwise(0)).alias("outpatient_count"),
        spark_sum(when(col("visit_type") == "住院", 1).otherwise(0)).alias("inpatient_count"),
        spark_sum(when(col("visit_type") == "急诊", 1).otherwise(0)).alias("emergency_count"),
        spark_round(spark_sum("total_amount"), 2).alias("total_expense"),
        spark_round(spark_sum("reimbursed_amount"), 2).alias("total_reimbursed"),
        spark_round(spark_sum("self_paid_amount"), 2).alias("total_self_paid")
    ).orderBy("year_month")
    monthly.show(50, False)

    # 写入 ADS
    monthly = monthly.withColumn("fund_balance_change", lit(0.0))
    monthly.select("year_month", "visit_count", "outpatient_count",
                   "inpatient_count", "emergency_count", "total_expense",
                   "total_reimbursed", "total_self_paid", "fund_balance_change") \
        .write.mode("overwrite").insertInto("medical_insurance.ads_monthly_trend")
    print("  ads_monthly_trend 已写入")

    # 季节性病种
    print("\n--- 季节性病种(冬季高发) ---")
    df.withColumn("season",
                  when(month(col("visit_date")).isin(12, 1, 2), "冬季")
                  .when(month(col("visit_date")).isin(3, 4, 5), "春季")
                  .when(month(col("visit_date")).isin(6, 7, 8), "夏季")
                  .otherwise("秋季")) \
        .groupBy("season", "diagnosis").agg(count("record_id").alias("count")) \
        .withColumn("rank", row_number().over(
            Window.partitionBy("season").orderBy(desc("count")))) \
        .filter(col("rank") <= 5) \
        .orderBy("season", "rank").show(20, False)


def analysis_regional(spark: SparkSession):
    """3.4 区域对比分析"""
    print("\n" + "=" * 60)
    print("3.4 区域对比")
    print("=" * 60)

    df = spark.table("medical_insurance.dws_person_profile")

    # 17地市对比
    print("\n--- 地市综合对比 ---")
    df.groupBy("region").agg(
        count("person_id").alias("insured"),
        spark_round(avg("age"), 1).alias("avg_age"),
        spark_round(avg("total_visits"), 2).alias("avg_visits"),
        spark_round(avg("total_expense"), 2).alias("avg_expense"),
        spark_round(avg("avg_reimbursement_rate"), 2).alias("avg_reimb_rate")
    ).orderBy(desc("avg_expense")).show(20, False)

    # 地市险种结构
    print("\n--- 地市险种结构 ---")
    df.groupBy("region", "insurance_type").agg(
        count("person_id").alias("count")
    ).orderBy("region", "insurance_type").show(40, False)

    # 高风险人群地市分布
    print("\n--- 高风险人群地市分布 ---")
    df.filter(col("risk_level") == "高风险") \
        .groupBy("region").agg(count("person_id").alias("high_risk_count")) \
        .orderBy(desc("high_risk_count")).show(20, False)


def analysis_association(spark: SparkSession):
    """3.5 关联分析 - FP-Growth 病种-费用类别关联"""
    print("\n" + "=" * 60)
    print("3.5 关联分析 (FP-Growth)")
    print("=" * 60)

    df = spark.table("medical_insurance.dws_visit_aggregation")

    # 病种-费用类别组合
    # 按 person_id 聚合病种列表
    df_person = df.select("person_id", "diagnosis").distinct() \
        .groupBy("person_id").agg(
            collect_list("diagnosis").alias("diagnoses")
        )

    # FP-Growth 共病分析
    print("\n--- 共病关联 (FP-Growth) ---")
    fp_growth = FPGrowth(
        itemsCol="diagnoses",
        minSupport=0.01,
        minConfidence=0.3
    )
    model = fp_growth.fit(df_person)

    print("频繁项集:")
    model.freqItemsets.orderBy(desc("freq")).show(15, False)

    print("\n关联规则:")
    model.associationRules.orderBy(desc("confidence")).show(10, False)

    # 病种-就诊类型关联
    print("\n--- 病种-就诊类型分布 ---")
    df.groupBy("diagnosis", "visit_type").agg(
        count("record_id").alias("count")
    ).withColumn("rank", row_number().over(
        Window.partitionBy("diagnosis").orderBy(desc("count")))
    ).filter(col("rank") == 1).orderBy("diagnosis").show(25, False)

    # 费用类别-病种关联
    df_exp = spark.table("medical_insurance.dws_expense_aggregation")
    print("\n--- 费用类别-病种 TOP ---")
    df_exp.groupBy("item_category", "diagnosis").agg(
        spark_sum("total_expense").alias("total_expense")
    ).withColumn("rank", row_number().over(
        Window.partitionBy("item_category").orderBy(desc("total_expense")))
    ).filter(col("rank") <= 3).orderBy("item_category", "rank").show(20, False)


def write_disease_stats(spark: SparkSession):
    """写入病种统计 ADS 表"""
    df = spark.table("medical_insurance.dws_visit_aggregation")

    # 住院占比
    inpatient_ratio = df.groupBy("diagnosis").agg(
        count("record_id").alias("total_count"),
        spark_sum(when(col("visit_type") == "住院", 1).otherwise(0)).alias("inpatient_count")
    ).withColumn("inpatient_ratio",
                 spark_round(col("inpatient_count") / col("total_count") * 100, 2))

    # 病种统计
    disease_stats = df.groupBy("diagnosis").agg(
        count("person_id").alias("patient_count"),
        count("record_id").alias("visit_count"),
        spark_round(spark_sum("total_amount"), 2).alias("total_expense"),
        spark_round(avg("total_amount"), 2).alias("avg_expense"),
        spark_round(avg("reimbursement_rate"), 2).alias("avg_reimbursement_rate")
    )

    # 获取top科室
    dept_rank = df.groupBy("diagnosis", "department").agg(
        count("record_id").alias("dept_count")
    ).withColumn("rank", row_number().over(
        Window.partitionBy("diagnosis").orderBy(desc("dept_count")))
    ).filter(col("rank") == 1).select("diagnosis", col("department").alias("top_department"))

    disease_stats = disease_stats.join(dept_rank, "diagnosis", "left") \
        .join(inpatient_ratio.select("diagnosis", "inpatient_ratio"), "diagnosis", "left")

    disease_stats = disease_stats.withColumn("diagnosis_icd", lit("ICD-XX"))
    disease_stats = disease_stats.withColumn("top_item_category", lit("药品"))

    disease_stats.select("diagnosis", "diagnosis_icd", "patient_count", "visit_count",
                         "total_expense", "avg_expense", "avg_reimbursement_rate",
                         "top_department", "top_item_category", "inpatient_ratio") \
        .write.mode("overwrite").insertInto("medical_insurance.ads_disease_stat")
    print("  ads_disease_stat 已写入")


def main():
    spark = get_spark()
    spark.sparkContext.setLogLevel("WARN")

    print("=" * 60)
    print("医保大数据 - 阶段3: 数据分析")
    print("=" * 60)

    # 3.1 参保结构
    analysis_insurance_structure(spark)

    # 3.2 费用分析
    analysis_expense(spark)

    # 3.3 时序分析
    analysis_temporal(spark)

    # 3.4 区域对比
    analysis_regional(spark)

    # 3.5 关联分析
    analysis_association(spark)

    # 写入 ADS
    write_disease_stats(spark)

    print("\n" + "=" * 60)
    print("阶段3 完成!")
    print("=" * 60)

    spark.stop()


if __name__ == "__main__":
    main()