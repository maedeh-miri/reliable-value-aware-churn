SELECT
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    COUNT(*) - SUM(churn) AS retained_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate
FROM customers;
