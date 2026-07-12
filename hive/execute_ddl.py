#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Execute Hive DDL script via PySpark with Hive support."""

import os
from pyspark.sql import SparkSession
import sys

if __name__ == "__main__":
    spark = SparkSession.builder \
        .appName("medical_insurance_ddl") \
        .config("spark.sql.warehouse.dir", "hdfs://localhost:9000/user/hive/warehouse") \
        .config("spark.hadoop.javax.jdo.option.ConnectionURL",
                "jdbc:derby:;databaseName=/tmp/metastore_db;create=true") \
        .config("spark.sql.catalogImplementation", "hive") \
        .enableHiveSupport() \
        .getOrCreate()

    spark.sparkContext.setLogLevel("WARN")

    sql_file = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(os.path.abspath(__file__)), "create_tables.sql")

    with open(sql_file, "r", encoding="utf-8") as f:
        sql_content = f.read()

    statements = [s.strip() for s in sql_content.split(";") if s.strip() and not s.strip().startswith("--")]

    for stmt in statements:
        try:
            spark.sql(stmt)
            first_line = stmt.split("\n")[0][:80]
            print(f"[OK] {first_line}...")
        except Exception as e:
            print(f"[ERR] {str(e)[:120]}")

    print("\n=== All tables ===")
    spark.sql("USE medical_insurance")
    spark.sql("SHOW TABLES").show(100, False)

    spark.stop()
    print("\nDDL execution completed.")
