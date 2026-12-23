-- Top customers, ranked with a window function
WITH totals AS (
  SELECT CustomerID, SUM(Revenue) AS revenue, COUNT(DISTINCT InvoiceNo) AS orders
  FROM clean_transactions WHERE CustomerID IS NOT NULL GROUP BY CustomerID)
SELECT TOP 20 *, RANK() OVER (ORDER BY revenue DESC) AS revenue_rank,
  CASE WHEN orders > 1 THEN 'Repeat' ELSE 'One-time' END AS buyer_type
FROM totals ORDER BY revenue DESC;
GO
-- Monthly revenue view and month-on-month change
CREATE OR ALTER VIEW monthly_revenue AS
  SELECT DATEFROMPARTS(YEAR(InvoiceDate), MONTH(InvoiceDate), 1) AS month_start,
         SUM(Revenue) AS revenue
  FROM clean_transactions
  GROUP BY DATEFROMPARTS(YEAR(InvoiceDate), MONTH(InvoiceDate), 1);
GO
SELECT *, revenue - LAG(revenue) OVER (ORDER BY month_start) AS change
FROM monthly_revenue ORDER BY month_start;
