WITH segments AS (
    SELECT
        tariff_plan,
        complaint_flag,
        COUNT(*) AS total_customers,
        SUM(churn) AS churned_customers
    FROM customers
    GROUP BY tariff_plan, complaint_flag
)
SELECT *,
    ROUND(100.0 * churned_customers / total_customers, 2) AS churn_rate
FROM segments
ORDER BY churn_rate DESC;
