-- analysis_queries.sql
-- Business-question queries run against experiment_results.
-- These are the queries a data scientist would actually be asked to write
-- when a stakeholder asks "how did the test go?"

-- 1. Overall conversion rate by group
SELECT
    "group",
    COUNT(*)                                   AS users,
    SUM(converted)                             AS conversions,
    ROUND(AVG(converted) * 100, 3)             AS conversion_rate_pct
FROM experiment_results
GROUP BY "group";

-- 2. Daily conversion rate trend by group (checks for novelty effects /
--    whether the lift is stable over time)
SELECT
    DATE(visit_timestamp)                      AS visit_date,
    "group",
    COUNT(*)                                   AS users,
    ROUND(AVG(converted) * 100, 3)             AS conversion_rate_pct
FROM experiment_results
GROUP BY visit_date, "group"
ORDER BY visit_date, "group";

-- 3. Conversion rate by group AND device type (segment breakdown)
SELECT
    device_type,
    "group",
    COUNT(*)                                   AS users,
    ROUND(AVG(converted) * 100, 3)             AS conversion_rate_pct
FROM experiment_results
GROUP BY device_type, "group"
ORDER BY device_type, "group";

-- 4. Conversion rate by group AND traffic source
SELECT
    traffic_source,
    "group",
    COUNT(*)                                   AS users,
    ROUND(AVG(converted) * 100, 3)             AS conversion_rate_pct
FROM experiment_results
GROUP BY traffic_source, "group"
ORDER BY traffic_source, "group";

-- 5. Sample ratio mismatch (SRM) check: are users actually split ~50/50?
--    A skewed split can indicate a broken randomization/assignment bug.
SELECT
    "group",
    COUNT(*) AS users,
    ROUND(100.0 * COUNT(*) / (SELECT COUNT(*) FROM experiment_results), 2) AS pct_of_total
FROM experiment_results
GROUP BY "group";
