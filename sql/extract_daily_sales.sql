-- Aggregate raw transactional sales to daily product-store level
-- Replace :start_date and :end_date with parameters or supply via client
SELECT
  sale_date::date AS ds,
  store_id,
  product_id,
  SUM(units_sold) AS units_sold,
  AVG(price) AS avg_price,
  SUM(units_sold * price) AS revenue
FROM sales
WHERE sale_date BETWEEN :start_date AND :end_date
GROUP BY sale_date::date, store_id, product_id
ORDER BY ds, store_id, product_id;
