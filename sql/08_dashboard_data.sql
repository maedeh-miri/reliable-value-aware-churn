WITH plans(id, plan_type) AS (
    VALUES (1, 'Pay as you go'), (2, 'Contract')
)
SELECT
    p.plan_type,
    c.complaint_flag,
    c.age_group,
    c.subscription_length,
    c.frequency_of_use,
    c.call_failure,
    c.churn
FROM customers AS c
LEFT JOIN plans AS p
    ON c.tariff_plan = p.id;
