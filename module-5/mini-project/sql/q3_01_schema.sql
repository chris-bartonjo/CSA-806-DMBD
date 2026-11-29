-- Question 3: star schema for the store sales data warehouse.
-- One fact table at the grain "one product family in one store on one day", with four dimensions.
-- Running this file again drops and rebuilds everything, so the notebook can be run from the start.

DROP VIEW IF EXISTS v_sales;
DROP TABLE IF EXISTS fact_sales, dim_date, dim_store, dim_product, stg_sales, stg_stores, stg_holidays CASCADE;

-- Staging tables hold the CSV files exactly as they arrive. They are UNLOGGED (no write-ahead log) because they are
-- temporary and can always be reloaded from the files.
CREATE UNLOGGED TABLE stg_sales (
    id          bigint,
    sale_date   text,
    store_nbr   int,
    family      text,
    sales       numeric,
    onpromotion int
);

CREATE UNLOGGED TABLE stg_stores (
    store_nbr  int,
    city       text,
    state      text,
    store_type text,
    cluster    int
);

CREATE UNLOGGED TABLE stg_holidays (
    holiday_date text,
    holiday_type text,
    locale       text,
    locale_name  text,
    description  text,
    transferred  boolean
);

-- Date dimension: every calendar day from the first to the last sale, including days the stores were closed.
CREATE TABLE dim_date (
    date_key      int PRIMARY KEY,          -- YYYYMMDD
    date_value    date NOT NULL UNIQUE,
    year          int  NOT NULL,
    quarter       int  NOT NULL,
    quarter_label text NOT NULL,            -- e.g. 2016-Q4
    month         int  NOT NULL,
    month_name    text NOT NULL,
    year_month    text NOT NULL,            -- e.g. 2016-12
    day           int  NOT NULL,
    iso_dow       int  NOT NULL,            -- 1 = Monday ... 7 = Sunday
    day_of_week   text NOT NULL,
    national_event text                     -- national holidays and events on that day (e.g. Navidad, Terremoto Manabi)
);

-- Store dimension: store -> city -> province (state) -> region of Ecuador.
CREATE TABLE dim_store (
    store_key  serial PRIMARY KEY,
    store_nbr  int  NOT NULL UNIQUE,
    city       text NOT NULL,
    state      text NOT NULL,
    region     text NOT NULL,
    store_type text NOT NULL,
    cluster    int  NOT NULL
);

-- Product dimension: product family -> department (the department grouping is added in the ETL).
CREATE TABLE dim_product (
    product_key serial PRIMARY KEY,
    family      text NOT NULL UNIQUE,
    department  text NOT NULL
);

-- Fact table: units sold (fractional for goods sold by weight) and the number of items on promotion.
CREATE TABLE fact_sales (
    date_key           int NOT NULL REFERENCES dim_date (date_key),
    store_key          int NOT NULL REFERENCES dim_store (store_key),
    product_key        int NOT NULL REFERENCES dim_product (product_key),
    units_sold         numeric NOT NULL,         -- exact, as in the CSV
    items_on_promotion int NOT NULL,
    PRIMARY KEY (date_key, store_key, product_key)
);
