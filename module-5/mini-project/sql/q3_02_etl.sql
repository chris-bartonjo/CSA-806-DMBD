-- Question 3: transform and load. Run after the three CSV files have been copied into the staging tables.
-- Dimensions are filled first, then the fact table looks up each key.

-- Clean: trim text and remove any repeated store, family and date rows (the notebook check finds none).
UPDATE stg_sales SET family = trim(family);
DELETE FROM stg_sales a USING stg_sales b
 WHERE a.ctid > b.ctid AND a.sale_date = b.sale_date AND a.store_nbr = b.store_nbr AND a.family = b.family;

-- dim_date: a full calendar so that closed days (25 December) still appear in drill-downs.
INSERT INTO dim_date
SELECT to_char(d, 'YYYYMMDD')::int,
       d::date,
       extract(year FROM d)::int,
       extract(quarter FROM d)::int,
       to_char(d, 'YYYY') || '-Q' || extract(quarter FROM d)::int,
       extract(month FROM d)::int,
       trim(to_char(d, 'Month')),
       to_char(d, 'YYYY-MM'),
       extract(day FROM d)::int,
       extract(isodow FROM d)::int,
       trim(to_char(d, 'Day')),
       h.names
FROM generate_series((SELECT min(sale_date::date) FROM stg_sales),
                     (SELECT max(sale_date::date) FROM stg_sales), interval '1 day') AS d
LEFT JOIN (SELECT holiday_date::date AS hd, string_agg(description, '; ') AS names
             FROM stg_holidays
            WHERE locale = 'National' AND NOT transferred AND holiday_type <> 'Work Day'
            GROUP BY 1) h ON h.hd = d::date;

-- dim_store: provinces are grouped into the three mainland regions of Ecuador.
INSERT INTO dim_store (store_nbr, city, state, region, store_type, cluster)
SELECT store_nbr, trim(city), trim(state),
       CASE WHEN trim(state) IN ('Guayas', 'Manabi', 'El Oro', 'Los Rios', 'Santa Elena', 'Esmeraldas',
                                 'Santo Domingo de los Tsachilas') THEN 'Coast'
            WHEN trim(state) = 'Pastaza' THEN 'Amazon'
            ELSE 'Highlands' END,
       trim(store_type), cluster
FROM stg_stores
ORDER BY store_nbr;

-- dim_product: the 33 product families are grouped into five departments.
INSERT INTO dim_product (family, department)
SELECT family,
       CASE WHEN family IN ('BREAD/BAKERY', 'DAIRY', 'DELI', 'EGGS', 'MEATS', 'POULTRY', 'PRODUCE', 'SEAFOOD',
                            'PREPARED FOODS', 'FROZEN FOODS') THEN 'Fresh and chilled food'
            WHEN family IN ('GROCERY I', 'GROCERY II', 'BEVERAGES', 'LIQUOR,WINE,BEER') THEN 'Groceries and drinks'
            WHEN family IN ('CLEANING', 'HOME CARE', 'HOME AND KITCHEN I', 'HOME AND KITCHEN II', 'HOME APPLIANCES',
                            'HARDWARE', 'LAWN AND GARDEN', 'AUTOMOTIVE', 'PET SUPPLIES') THEN 'Household'
            WHEN family IN ('PERSONAL CARE', 'BEAUTY', 'BABY CARE', 'LADIESWEAR', 'LINGERIE') THEN 'Personal care and clothing'
            ELSE 'Books, school and leisure' END
FROM (SELECT DISTINCT family FROM stg_sales) f
ORDER BY family;

-- fact_sales: one row per store, family and day, with the dimension keys looked up.
INSERT INTO fact_sales (date_key, store_key, product_key, units_sold, items_on_promotion)
SELECT to_char(s.sale_date::date, 'YYYYMMDD')::int, ds.store_key, dp.product_key, s.sales, s.onpromotion
FROM stg_sales s
JOIN dim_store ds ON ds.store_nbr = s.store_nbr
JOIN dim_product dp ON dp.family = s.family;

CREATE INDEX ON fact_sales (store_key, date_key);
CREATE INDEX ON fact_sales (product_key, date_key);

-- One view joins the fact table to all its dimensions for the OLAP queries.
CREATE VIEW v_sales AS
SELECT d.date_value, d.year, d.quarter, d.quarter_label, d.month, d.month_name, d.year_month, d.day,
       d.iso_dow, d.day_of_week, d.national_event,
       s.store_nbr, s.city, s.state, s.region, s.store_type, s.cluster,
       p.family, p.department,
       f.units_sold, f.items_on_promotion
FROM fact_sales f
JOIN dim_date d USING (date_key)
JOIN dim_store s USING (store_key)
JOIN dim_product p USING (product_key);
