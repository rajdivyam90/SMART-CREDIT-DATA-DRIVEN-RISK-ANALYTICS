use czech_bank

--=======================================-
--1. Accounts table

SELECT *
FROM ACCOUNTS

--Cleaning ACCOUNTS.FREQUENCY & ACCOUNTS.DATE

CREATE OR REPLACE TABLE ACCOUNTS_CLEANED AS
SELECT 
    account_id,
    district_id,
    CASE 
        WHEN frequency = 'POPLATEK MESICNE' THEN 'Monthly Issuance'
        WHEN frequency = 'POPLATEK TYDNE' THEN 'Weekly Issuance'
        WHEN frequency = 'POPLATEK PO OBRATU' THEN 'Issuance After Transaction'
        ELSE 'Unknown'
    END AS frequency_english,
    TO_DATE(TO_CHAR(date), 'YYMMDD') AS account_date
FROM 
    accounts;

--Check cleaned table

SELECT *
FROM ACCOUNTS_CLEANED

--Accounts table is clean

--=======================================-
--2. District table


SELECT *
FROM DISTRICT

--Cleaning DISTRICT headers

CREATE OR REPLACE TABLE DISTRICT_CLEANED AS
SELECT 
    A1::INTEGER AS district_id,
    A2::VARCHAR(100) AS district_name,
    A3::VARCHAR(100) region_name,
    A4::INTEGER AS population,
    A5::INTEGER AS municipalities_under_499,
    A6::INTEGER AS municipalities_500_to_1999,
    A7::INTEGER AS municipalities_2000_to_9999,
    A8::INTEGER AS municipalities_over_10000,
    A9::INTEGER AS number_of_cities,
    A10::FLOAT AS ratio_of_urban_inhabitants,
    A11::INTEGER AS average_salary,
    TRY_CAST(NULLIF(A12::VARCHAR, '?') AS FLOAT) AS unemployment_rate_1995,
    TRY_CAST(NULLIF(A13::VARCHAR, '?') AS FLOAT) AS unemployment_rate_1996,
    A14::INTEGER AS number_of_entrepreneurs_per_1000,
    TRY_CAST(NULLIF(A15::VARCHAR, '?') AS INTEGER) AS crimes_committed_1995,
    TRY_CAST(NULLIF(A16::VARCHAR, '?') AS INTEGER) AS crimes_committed_1996
FROM 
    district

--Impute null values with the region median values.
--Find region wise median value

SELECT 
        region_name,
        MEDIAN(unemployment_rate_1995) AS med_unemp_1995,
        MEDIAN(unemployment_rate_1996) AS med_unemp_1996,
        MEDIAN(crimes_committed_1995) AS med_crimes_1995,
        MEDIAN(crimes_committed_1996) AS med_crimes_1996
    FROM DISTRICT_CLEANED
    GROUP BY region_name


--Impute null values with the region wise calculated median.

UPDATE DISTRICT_CLEANED AS target
SET 
    unemployment_rate_1995 = COALESCE(target.unemployment_rate_1995, medians.med_unemp_1995)::FLOAT,
    unemployment_rate_1996 = COALESCE(target.unemployment_rate_1996, medians.med_unemp_1996)::FLOAT,
    crimes_committed_1995 = COALESCE(target.crimes_committed_1995, ROUND(medians.med_crimes_1995))::INTEGER,
    crimes_committed_1996 = COALESCE(target.crimes_committed_1996, ROUND(medians.med_crimes_1996))::INTEGER
FROM (
SELECT 
        region_name,
        MEDIAN(unemployment_rate_1995) AS med_unemp_1995,
        MEDIAN(unemployment_rate_1996) AS med_unemp_1996,
        MEDIAN(crimes_committed_1995) AS med_crimes_1995,
        MEDIAN(crimes_committed_1996) AS med_crimes_1996
    FROM DISTRICT_CLEANED
    GROUP BY region_name
) AS medians
WHERE 
    target.region_name = medians.region_name
    AND (
        target.unemployment_rate_1995 IS NULL
        OR target.unemployment_rate_1996 IS NULL
        OR target.crimes_committed_1995 IS NULL
        OR target.crimes_committed_1996 IS NULL
    )

--Check cleaned district table

SELECT *
FROM DISTRICT_CLEANED

--District table has been cleaned.

--=======================================-
--3. Client table

SELECT *
FROM CLIENT

--Extract birth date and gender from birth number.
--+50 has been added to month number for female account holders. Subtract that to get actual birth dates and flag those account holders as Female.

CREATE OR REPLACE TABLE CLIENT_CLEANED AS
WITH parsed_client AS (
    SELECT 
        *,
        LPAD(TRIM(birth_number::VARCHAR), 6, '0') AS bn_str
    FROM client
),
decoded_client AS (
    SELECT 
        *,
        CASE 
            WHEN SUBSTR(bn_str, 3, 2)::INTEGER > 50 THEN 'Female'
            ELSE 'Male'
        END AS gender,
        CASE 
            WHEN SUBSTR(bn_str, 3, 2)::INTEGER > 50 
                THEN SUBSTR(bn_str, 3, 2)::INTEGER - 50
            ELSE SUBSTR(bn_str, 3, 2)::INTEGER
        END AS birth_month,
        SUBSTR(bn_str, 1, 2)::INTEGER AS birth_yy,
        SUBSTR(bn_str, 5, 2)::INTEGER AS birth_day
    FROM parsed_client
)
SELECT 
    client_id,
    gender,
    DATE_FROM_PARTS(
        1900 + birth_yy,
        birth_month,
        birth_day
    )::TIMESTAMP_NTZ AS birth_datetime,
    district_id
FROM decoded_client;

--Check cleaned client table

SELECT *
FROM CLIENT_CLEANED

--=======================================-
--4. Disp table

SELECT *
FROM DISP

CREATE OR REPLACE TABLE DISP_CLEANED AS 
SELECT *
FROM DISP

--Client table is cleaned
--Check cleaned table

SELECT *
FROM DISP_CLEANED

--=======================================-
--5. trans table

SELECT *
FROM TRANS

--Check for 0 values

SELECT
    COUNT(*) AS total_rows,
    COUNT_IF(TRY_CAST(account::VARCHAR AS DECIMAL(38,0)) = 0) AS zero_in_account_to,
    COUNT_IF(TRY_CAST(amount::VARCHAR AS FLOAT) = 0) AS zero_in_amount,
    COUNT_IF(TRY_CAST(balance::VARCHAR AS FLOAT) = 0) AS zero_in_balance,
    COUNT_IF(TRY_CAST(account_id::VARCHAR AS DECIMAL(38,0)) = 0) AS zero_in_account_id,
    COUNT_IF(TRY_CAST(trans_id::VARCHAR AS DECIMAL(38,0)) = 0) AS zero_in_trans_id
FROM trans;

--Cleaning trans table.
--Chaning OPERATION,TYPE,K_SYMBOL to proper english terms
--Change data types to required types
--Change Nulls in BANK and ACCOUNT_TO to "Not Applicable"

CREATE OR REPLACE TABLE TRANS_CLEANED AS
WITH parsed_trans AS (
    SELECT
        trans_id::INTEGER AS trans_id,
        account_id::INTEGER AS account_id,
        date AS raw_date,
        UPPER(TRIM(type::VARCHAR)) AS raw_type,
        UPPER(TRIM(operation::VARCHAR)) AS raw_operation,
        amount::FLOAT AS amount,
        balance::FLOAT AS balance,
        UPPER(TRIM(k_symbol::VARCHAR)) AS raw_k_symbol,
        NULLIF(TRIM(bank::VARCHAR), '') AS raw_bank,
        CASE
            WHEN NULLIF(TRIM(account::VARCHAR), '') IS NULL THEN NULL
            WHEN TRIM(account::VARCHAR) = '0' THEN NULL
            ELSE TRIM(account::VARCHAR)
        END AS raw_partner_account
    FROM trans
),
dated_trans AS (
    SELECT
        *,
        CASE
            WHEN TRY_TO_DATE(raw_date::VARCHAR, 'DD-MM-YYYY') IS NOT NULL
                THEN TRY_TO_DATE(raw_date::VARCHAR, 'DD-MM-YYYY')
            WHEN TRY_TO_DATE(raw_date::VARCHAR, 'YYYY-MM-DD') IS NOT NULL
                THEN TRY_TO_DATE(raw_date::VARCHAR, 'YYYY-MM-DD')
            ELSE TRY_TO_DATE(LPAD(TRIM(raw_date::VARCHAR), 6, '0'), 'YYMMDD')
        END::TIMESTAMP_NTZ AS date_datetime
    FROM parsed_trans
)
SELECT
    trans_id,
    account_id,
    date_datetime AS date,
    CASE raw_type
        WHEN 'PRIJEM' THEN 'Credit'
        WHEN 'VYDAJ'  THEN 'Withdrawal'
        WHEN 'VYBER'  THEN 'Withdrawal'
        ELSE COALESCE(NULLIF(raw_type, ''), 'Unknown')
    END AS type,
    CASE raw_operation
        WHEN 'VKLAD'          THEN 'Credit in Cash'
        WHEN 'VYBER KARTOU'   THEN 'Credit Card Withdrawal'
        WHEN 'VYBER'          THEN 'Cash Withdrawal'
        WHEN 'PREVOD Z UCTU'  THEN 'Collection from Another Bank'
        WHEN 'PREVOD NA UCET' THEN 'Remittance to Another Bank'
        ELSE 'Unspecified'
    END AS operation,
    amount,
    balance,
    CASE raw_k_symbol
        WHEN 'POJISTNE'    THEN 'Insurance Payment'
        WHEN 'SIPO'        THEN 'Household Payment'
        WHEN 'DUCHOD'      THEN 'Old-Age Pension'
        WHEN 'UVER'        THEN 'Loan Payment'
        WHEN 'UROK'        THEN 'Interest Credited'
        WHEN 'SLUZBY'      THEN 'Statement Payment'
        WHEN 'SANKC. UROK' THEN 'Sanction Interest'
        ELSE 'Unspecified'
    END AS k_symbol,
    COALESCE(raw_bank, 'NOT_APPLICABLE') AS bank,
    COALESCE(raw_partner_account, 'NOT_APPLICABLE') AS partner_account
FROM dated_trans;

--Check cleaned trans table
SELECT *
FROM TRANS_CLEANED

--trans table is clean

--=======================================-
--6. Order Table

SELECT *
FROM "ORDER"

--Change to appropriate data types
--Impute missing values in K_SYMBOL to NOT MENTIONED

CREATE OR REPLACE TABLE ORDER_CLEANED AS
WITH parsed_order AS (
    SELECT
        order_id::INTEGER AS order_id,
        account_id::INTEGER AS account_id,
        UPPER(TRIM(bank_to::VARCHAR)) AS raw_bank_to,
        TRIM(account_to::VARCHAR)::BIGINT AS account_to,
        amount::FLOAT AS amount,
        UPPER(TRIM(k_symbol::VARCHAR)) AS raw_k_symbol
    FROM "ORDER"
)
SELECT
    order_id,
    account_id,
    COALESCE(NULLIF(raw_bank_to, ''), 'NOT_APPLICABLE') AS bank_to,
    account_to,
    amount,
    CASE
        WHEN NULLIF(raw_k_symbol, '') IS NULL THEN 'NOT MENTIONED'
        WHEN raw_k_symbol = 'POJISTNE' THEN 'Insurance Payment'
        WHEN raw_k_symbol = 'SIPO'     THEN 'Household Payment'
        WHEN raw_k_symbol = 'LEASING'  THEN 'Leasing'
        WHEN raw_k_symbol = 'UVER'     THEN 'Loan Payment'
        ELSE 'NOT_MENTIONED'
    END AS k_symbol
FROM parsed_order;

--Check cleaned table

SELECT *
FROM ORDER_CLEANED

--=======================================-
--7. Card Table

SELECT *
FROM CARD

--Capitalize first letter in TYPE
--Turn ISSUED date to actual datetime format

CREATE OR REPLACE TABLE CARD_CLEANED AS
WITH parsed_card AS (
    SELECT
        card_id::INTEGER AS card_id,
        disp_id::INTEGER AS disp_id,
        INITCAP(TRIM(type::VARCHAR)) AS type,
        SPLIT_PART(TRIM(issued::VARCHAR), ' ', 1) AS raw_issued_date
    FROM card
)
SELECT
    card_id,
    disp_id,
    type,
    CASE
        WHEN TRY_TO_DATE(raw_issued_date, 'DD-MM-YYYY') IS NOT NULL
            THEN TRY_TO_DATE(raw_issued_date, 'DD-MM-YYYY')
        WHEN TRY_TO_DATE(raw_issued_date, 'YYYY-MM-DD') IS NOT NULL
            THEN TRY_TO_DATE(raw_issued_date, 'YYYY-MM-DD')
        ELSE TRY_TO_DATE(LPAD(raw_issued_date, 6, '0'), 'YYMMDD')
    END::TIMESTAMP_NTZ AS issued
FROM parsed_card;

--Check cleaned table

SELECT *
FROM CARD_CLEANED

--=======================================-
--8. loan Table

SELECT *
FROM LOAN

--Convert date to appropriate datetime format.
--Create status description column
--Create default flag with loan_id having "B" or "D" as status.

CREATE OR REPLACE TABLE LOAN_CLEANED AS
WITH parsed_loan AS (
    SELECT
        loan_id::INTEGER AS loan_id,
        account_id::INTEGER AS account_id,
        TRIM(date::VARCHAR) AS raw_date,
        amount::FLOAT AS amount,
        duration::INTEGER AS duration_months,
        payments::FLOAT AS monthly_payments,
        UPPER(TRIM(status::VARCHAR)) AS raw_status
    FROM loan
)
SELECT
    loan_id,
    account_id,
    CASE
        WHEN TRY_TO_DATE(raw_date, 'DD-MM-YYYY') IS NOT NULL
            THEN TRY_TO_DATE(raw_date, 'DD-MM-YYYY')
        WHEN TRY_TO_DATE(raw_date, 'YYYY-MM-DD') IS NOT NULL
            THEN TRY_TO_DATE(raw_date, 'YYYY-MM-DD')
        ELSE TRY_TO_DATE(LPAD(raw_date, 6, '0'), 'YYMMDD')
    END::TIMESTAMP_NTZ AS date,
    amount,
    duration_months,
    monthly_payments,
    raw_status AS status_code,
    CASE raw_status
        WHEN 'A' THEN 'Contract Finished - Paid'
        WHEN 'B' THEN 'Contract Finished - Unpaid'
        WHEN 'C' THEN 'Running Contract - OK'
        WHEN 'D' THEN 'Running Contract - Client in Debt'
        ELSE 'Unknown'
    END AS status_description,
    CASE
        WHEN raw_status IN ('B', 'D') THEN 1
        ELSE 0
    END AS is_default_or_debt_flag
FROM parsed_loan;

--Check cleaned table

SELECT *
FROM LOAN_CLEANED

----------------------------------------------------------------------------END of Data Cleaning-----------------------------------------------------------------------------------------