SELECT
    complaint_flag,
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate
FROM customers
GROUP BY complaint_flag
ORDER BY complaint_flag;
