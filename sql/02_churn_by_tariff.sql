SELECT
    CASE
        WHEN tariff_plan = 1 THEN 'Pay as you go'
        WHEN tariff_plan = 2 THEN 'Contract'
        ELSE 'Unknown'
    END AS plan_type,
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate
FROM customers
GROUP BY tariff_plan
ORDER BY churn_rate DESC;
