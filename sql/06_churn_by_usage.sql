SELECT
    CASE
        WHEN frequency_of_use = 0 THEN 'No calls'
        WHEN frequency_of_use <= 30 THEN '1-30 calls'
        WHEN frequency_of_use <= 100 THEN '31-100 calls'
        ELSE '101+ calls'
    END AS usage_group,
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate
FROM customers
GROUP BY usage_group
ORDER BY MIN(frequency_of_use);
