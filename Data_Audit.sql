create database CZECH_BANK;
use CZECH_BANK;
--=====================================================================================================================================================================================--
---------------------------------------------------------------------------------Data inconsistencies check------------------------------------------------------------------------------
--=====================================================================================================================================================================================--
--1. Accounts table

SELECT *
FROM ACCOUNTS

--Check for missing values

select
sum(case when account_id is null then 1 else 0 end) as null_account_id,
sum(case when district_id is null then 1 else 0 end) as null_district_id,
sum(case when frequency is null then 1 else 0 end) as null_frequency,
sum(case when date is null then 1 else 0 end) as null_date
from accounts

--Check for duplicates
SELECT DISTINCT *
FROM ACCOUNTS                              

--There are no exact row duplicates.

--Check for inconsistent mapping between columns in accounts table
SELECT *
FROM ACCOUNTS
WHERE account_id IN (SELECT account_id
                     FROM ACCOUNTS
                     GROUP BY account_id
                     HAVING COUNT(account_id)>1)
ORDER BY account_id

--Accounts table is checked.
--===============================--

--2. District table

SELECT *
FROM DISTRICT

--Check for duplicate districts having multiple mappings in city
SELECT A2,A3
FROM DISTRICT
WHERE A2 IN (SELECT A2
             FROM DISTRICT
             GROUP BY A2
             HAVING COUNT(A2)>1)
ORDER BY A2

--Check for duplicate cities having multiple districts
SELECT A2,A3
FROM DISTRICT
WHERE A3 IN (SELECT A3
             FROM DISTRICT
             GROUP BY A3
             HAVING COUNT(A3)>1)
ORDER BY A3

--Visual inspection shows 0 null values in district table
--District table is checked
--===============================--

--3. Client table

SELECT *
FROM CLIENT

--Check for null values
select
sum(case when client_id is null then 1 else 0 end) as null_client_id,
sum(case when birth_number is null then 1 else 0 end) as null_birth_number,
sum(case when district_id is null then 1 else 0 end) as null_district_id
from client
--No nulls exist in client table

--Check for duplicates
SELECT DISTINCT *
FROM CLIENT

--Check if client_id is repeating across

SELECT *
FROM CLIENT
WHERE CLIENT_ID IN (SELECT CLIENT_ID
                    FROM CLIENT
                    GROUP BY CLIENT_ID
                    HAVING COUNT(CLIENT_ID)>1)
ORDER BY CLIENT_ID

--Client table is checked
--===============================--

--4. Disp table

SELECT *
FROM DISP

--Check for nulls
select
sum(case when disp_id is null then 1 else 0 end) as null_disp_id,
sum(case when client_id is null then 1 else 0 end) as null_client_id,
sum(case when account_id is null then 1 else 0 end) as null_account_id,
sum(case when type is null then 1 else 0 end) as null_type
from disp

--No nulls found

--Check for data inconsistencies
SELECT *
FROM DISP
WHERE ACCOUNT_ID IN (SELECT account_id
                     FROM DISP
                     GROUP BY account_id
                     HAVING COUNT(account_id)>1)
ORDER BY DISP_ID

--Multiple account_id exist per client_id and disp_id

--Check for duplicates
SELECT *
FROM DISP
GROUP BY DISP_ID, CLIENT_ID,account_id,TYPE
HAVING COUNT(*)>1

--No duplicates exist
--===============================--

--5. trans table
SELECT *
FROM TRANS

--Check for nulls
select
sum(case when trans_id is null then 1 else 0 end) as null_trans_id,
sum(case when account_id is null then 1 else 0 end) as null_account_id,
sum(case when date is null then 1 else 0 end) as null_date,
sum(case when type is null then 1 else 0 end) as null_type,
sum(case when operation is null then 1 else 0 end) as null_operation,
sum(case when amount is null then 1 else 0 end) as null_amount,
sum(case when balance is null then 1 else 0 end) as null_balance,
sum(case when k_symbol is null then 1 else 0 end) as null_k_symbol,
sum(case when bank is null then 1 else 0 end) as null_bank,
sum(case when account is null then 1 else 0 end) as null_account
from trans

--TYPE & OPERATION are not in english and have to be converted to proper english translation through data dictionary
--K_symbol also has to be converted to english through the data dictionary

--Check for negative balance reords
SELECT *
FROM TRANS
WHERE BALANCE<0

--2260 entries have a negative balance

--Check number of records with missing values
--Records with Null operations

SELECT *
FROM TRANS WHERE OPERATION IS NULL

--98,966 SUCH RECORDS EXIST

--Records with Null K_SYMBOL
SELECT *
FROM TRANS
WHERE K_SYMBOL IS NULL

--301,165 such records exists

--Records with Null BANK
SELECT *
FROM TRANS
WHERE BANK IS NULL

--437,368 SUCH RECORDS EXIST

--Records with Null ACCOUNT
SELECT *
FROM TRANS
WHERE ACCOUNT IS NULL

--422,996 SUCH RECORDS EXIST

--===============================--
--6. Order table

SELECT *
FROM "ORDER"

--Check for null values

select
sum(case when order_id is null then 1 else 0 end) as null_order_id,
sum(case when account_id is null then 1 else 0 end) as null_account_id,
sum(case when bank_to is null then 1 else 0 end) as null_bank_to,
sum(case when account_to is null then 1 else 0 end) as null_account_to,
sum(case when amount is null then 1 else 0 end) as null_amount,
sum(case when k_symbol is null then 1 else 0 end) as null_k_symbol
from "ORDER"

--Check records with missing k_symbol

SELECT *
FROM "ORDER"
WHERE K_SYMBOL IS NULL

--1,379 SUCH RECORDS EXIST.

--===============================--

--7. Card table

SELECT *
FROM CARD

--ISSUED column has inconsistent date format

--Check for nulls

select
sum(case when card_id is null then 1 else 0 end) as null_card_id,
sum(case when disp_id is null then 1 else 0 end) as null_disp_id,
sum(case when type is null then 1 else 0 end) as null_type,
sum(case when issued is null then 1 else 0 end) as null_issued
from card

--No nulls exist

--Check if duplicate rows exist

SELECT *
FROM CARD
GROUP BY CARD_ID,DISP_ID,TYPE,ISSUED
HAVING COUNT(*)>1

--No duplicates exist


--===============================--
--8. LOAN TABLE

SELECT *
FROM LOAN

--Check for null values

select
sum(case when loan_id is null then 1 else 0 end) as null_loan_id,
sum(case when account_id is null then 1 else 0 end) as null_account_id,
sum(case when date is null then 1 else 0 end) as null_date,
sum(case when amount is null then 1 else 0 end) as null_amount,
sum(case when duration is null then 1 else 0 end) as null_duration,
sum(case when payments is null then 1 else 0 end) as null_payments,
sum(case when status is null then 1 else 0 end) as null_status
from loan

--No nulls exist

--Check for negatuve amount

SELECT *
FROM LOAN
WHERE AMOUNT<0

--No such records

--Check for duplicate rows

SELECT *
FROM LOAN
GROUP BY LOAN_ID,account_id,DATE,AMOUNT,DURATION,PAYMENTS,STATUS
HAVING COUNT(*)>1

--No duplicates exist

--Check date values

SELECT DATE
FROM LOAN

--Inconsistent date format.
--------------------------------------------------------------------------------END OF DATA AUDIT----------------------------------------------------------------------------------------