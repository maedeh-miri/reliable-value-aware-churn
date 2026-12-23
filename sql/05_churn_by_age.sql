SELECT
    age_group,
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * AVG(churn), 2) AS churn_rate,
    ROUND(100.0 * SUM(churn) / SUM(SUM(churn)) OVER (), 2) AS churn_share
FROM customers
GROUP BY age_group
ORDER BY age_group;
