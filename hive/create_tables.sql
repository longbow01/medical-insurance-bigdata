-- ============================================================
-- 医保大数据项目 - Hive 建库建表 DDL
-- 分层: ODS -> DWD -> DWS -> ADS + 维度表
-- ============================================================

DROP DATABASE IF EXISTS medical_insurance CASCADE;
CREATE DATABASE medical_insurance;
USE medical_insurance;

-- ============================================================
-- ODS 层 (源数据层, 外部表映射 HDFS 原始 CSV)
-- ============================================================

DROP TABLE IF EXISTS ods_insurance_info;
CREATE EXTERNAL TABLE ods_insurance_info (
    person_id    STRING,
    name         STRING,
    gender       STRING,
    age          STRING,
    id_card      STRING,
    insurance_type STRING,
    region       STRING,
    register_date STRING,
    status       STRING
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
    'separatorChar' = ',',
    'quoteChar'     = '"',
    'escapeChar'    = '\\'
)
STORED AS TEXTFILE
LOCATION '/medical/raw/insurance_info'
TBLPROPERTIES ('skip.header.line.count' = '1');

DROP TABLE IF EXISTS ods_medical_record;
CREATE EXTERNAL TABLE ods_medical_record (
    record_id   STRING,
    person_id   STRING,
    visit_date  STRING,
    hospital    STRING,
    department  STRING,
    diagnosis   STRING,
    doctor      STRING,
    visit_type  STRING
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
    'separatorChar' = ',',
    'quoteChar'     = '"',
    'escapeChar'    = '\\'
)
STORED AS TEXTFILE
LOCATION '/medical/raw/medical_record'
TBLPROPERTIES ('skip.header.line.count' = '1');

DROP TABLE IF EXISTS ods_expense_detail;
CREATE EXTERNAL TABLE ods_expense_detail (
    detail_id         STRING,
    record_id         STRING,
    item_name         STRING,
    item_category     STRING,
    quantity          STRING,
    unit_price        STRING,
    total_amount      STRING,
    reimbursable      STRING,
    reimbursed_amount STRING,
    self_paid_amount  STRING
)
ROW FORMAT SERDE 'org.apache.hadoop.hive.serde2.OpenCSVSerde'
WITH SERDEPROPERTIES (
    'separatorChar' = ',',
    'quoteChar'     = '"',
    'escapeChar'    = '\\'
)
STORED AS TEXTFILE
LOCATION '/medical/raw/expense_detail'
TBLPROPERTIES ('skip.header.line.count' = '1');


-- ============================================================
-- DWD 层 (数据仓库明细层, ORC 压缩, 分区)
-- ============================================================

DROP TABLE IF EXISTS dwd_insurance_info;
CREATE TABLE dwd_insurance_info (
    person_id       STRING,
    name            STRING,
    gender          STRING,
    age             INT,
    id_card         STRING,
    insurance_type  STRING,
    register_date   STRING,
    status          STRING
)
PARTITIONED BY (region STRING)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dwd_medical_record;
CREATE TABLE dwd_medical_record (
    record_id       STRING,
    person_id       STRING,
    visit_date      STRING,
    hospital        STRING,
    department      STRING,
    diagnosis       STRING,
    diagnosis_icd   STRING,
    doctor          STRING,
    visit_type      STRING
)
PARTITIONED BY (year_month STRING)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dwd_expense_detail;
CREATE TABLE dwd_expense_detail (
    detail_id         STRING,
    record_id         STRING,
    item_name         STRING,
    item_category     STRING,
    quantity          INT,
    unit_price        DOUBLE,
    total_amount      DOUBLE,
    reimbursable      STRING,
    reimbursed_amount DOUBLE,
    self_paid_amount  DOUBLE
)
PARTITIONED BY (year_month STRING)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');


-- ============================================================
-- DIM 维度表 (星型模型)
-- ============================================================

DROP TABLE IF EXISTS dim_person;
CREATE TABLE dim_person (
    person_id      STRING,
    name           STRING,
    gender         STRING,
    age            INT,
    age_group      STRING,
    insurance_type STRING,
    region         STRING,
    register_date  STRING,
    status         STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dim_hospital;
CREATE TABLE dim_hospital (
    hospital_id   INT,
    hospital_name STRING,
    hospital_alias STRING,
    hospital_level STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dim_department;
CREATE TABLE dim_department (
    department_id   INT,
    department_name STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dim_diagnosis;
CREATE TABLE dim_diagnosis (
    diagnosis_name STRING,
    diagnosis_icd  STRING,
    diagnosis_cn   STRING,
    diagnosis_en   STRING,
    category       STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dim_date;
CREATE TABLE dim_date (
    date_id      STRING,
    year         INT,
    month        INT,
    quarter      INT,
    year_month   STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dim_insurance_type;
CREATE TABLE dim_insurance_type (
    type_id   INT,
    type_name STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');


-- ============================================================
-- DWS 层 (汇总宽表)
-- ============================================================

DROP TABLE IF EXISTS dws_person_profile;
CREATE TABLE dws_person_profile (
    person_id             STRING,
    name                  STRING,
    gender                STRING,
    age                   INT,
    age_group             STRING,
    insurance_type        STRING,
    region                STRING,
    status                STRING,
    total_visits          INT,
    total_outpatient      INT,
    total_inpatient       INT,
    total_emergency       INT,
    total_expense         DOUBLE,
    total_reimbursed      DOUBLE,
    total_self_paid       DOUBLE,
    avg_reimbursement_rate DOUBLE,
    first_visit_date      STRING,
    last_visit_date       STRING,
    risk_level            STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dws_visit_aggregation;
CREATE TABLE dws_visit_aggregation (
    record_id         STRING,
    person_id         STRING,
visit_date        STRING,
        year_month        STRING,
    hospital          STRING,
    department        STRING,
    diagnosis         STRING,
    diagnosis_icd     STRING,
    visit_type        STRING,
    total_amount      DOUBLE,
    reimbursed_amount DOUBLE,
    self_paid_amount  DOUBLE,
    reimbursement_rate DOUBLE,
    item_count        INT,
    age               INT,
    age_group         STRING,
    gender            STRING,
    insurance_type    STRING,
    region            STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS dws_expense_aggregation;
CREATE TABLE dws_expense_aggregation (
    year_month          STRING,
    region              STRING,
    insurance_type      STRING,
    visit_type           STRING,
    diagnosis            STRING,
    item_category        STRING,
    visit_count          BIGINT,
    total_expense        DOUBLE,
    total_reimbursed     DOUBLE,
    total_self_paid      DOUBLE,
    avg_expense          DOUBLE,
    avg_reimbursement_rate DOUBLE
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');


-- ============================================================
-- ADS 层 (应用层)
-- ============================================================

DROP TABLE IF EXISTS ads_region_summary;
CREATE TABLE ads_region_summary (
    region              STRING,
    insured_count       BIGINT,
    male_count          BIGINT,
    female_count       BIGINT,
    avg_age             DOUBLE,
    total_visits        BIGINT,
    total_expense       DOUBLE,
    total_reimbursed    DOUBLE,
    total_self_paid     DOUBLE,
    avg_reimbursement_rate DOUBLE,
    per_capita_expense  DOUBLE,
    per_capita_visits   DOUBLE
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS ads_disease_stat;
CREATE TABLE ads_disease_stat (
    diagnosis           STRING,
    diagnosis_icd       STRING,
    patient_count       BIGINT,
    visit_count         BIGINT,
    total_expense       DOUBLE,
    avg_expense         DOUBLE,
    avg_reimbursement_rate DOUBLE,
    top_department      STRING,
    top_item_category   STRING,
    inpatient_ratio     DOUBLE
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS ads_monthly_trend;
CREATE TABLE ads_monthly_trend (
    year_month          STRING,
    visit_count         BIGINT,
    outpatient_count    BIGINT,
    inpatient_count     BIGINT,
    emergency_count     BIGINT,
    total_expense       DOUBLE,
    total_reimbursed    DOUBLE,
    total_self_paid     DOUBLE,
    fund_balance_change DOUBLE
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');

DROP TABLE IF EXISTS ads_quality_report;
CREATE TABLE ads_quality_report (
    table_name          STRING,
    check_dimension     STRING,
    check_rule          STRING,
    total_rows          BIGINT,
    pass_rows           BIGINT,
    fail_rows           BIGINT,
    pass_rate           DOUBLE,
    sample_issues       STRING
)
STORED AS ORC
TBLPROPERTIES ('orc.compress' = 'SNAPPY');