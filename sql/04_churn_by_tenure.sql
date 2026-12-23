SELECT
    CASE
        WHEN subscription_length < 12 THEN 'Under 12 months'
        WHEN subscription_length < 24 THEN '12-23 months'
        WHEN subscription_length < 36 THEN '24-35 months'
        ELSE '36+ months'
    END AS tenure_group,
    COUNT(*) AS total_customers,
    SUM(churn) AS churned_customers,
    ROUND(100.0 * SUM(churn) / COUNT(*), 2) AS churn_rate
FROM customers
GROUP BY tenure_group
ORDER BY MIN(subscription_length);
