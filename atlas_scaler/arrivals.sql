-- psql parameters: end_minute (exclusive Unix minute), minutes (history length).
-- Keep one-shot admissions visible even while the promoter is backlogged.
WITH bounds AS (
    SELECT to_timestamp((:end_minute - :minutes)::bigint * 60) AS lo,
           to_timestamp(:end_minute::bigint * 60) AS hi
), events AS (
    SELECT j.created_at AS at, j.required_gpu_count AS gpu
    FROM jobs j CROSS JOIN bounds b
    WHERE j.cron_expr IS NULL AND j.created_at >= b.lo AND j.created_at < b.hi
    UNION ALL
    SELECT r.created_at, j.required_gpu_count
    FROM job_runs r JOIN jobs j ON j.id = r.job_id CROSS JOIN bounds b
    WHERE j.cron_expr IS NOT NULL AND r.created_at >= b.lo AND r.created_at < b.hi
), counts AS (
    SELECT floor(extract(epoch FROM at)/60)::bigint AS minute,
           count(*) FILTER (WHERE gpu = 0) AS cpu,
           count(*) FILTER (WHERE gpu > 0) AS gpu
    FROM events GROUP BY 1
)
SELECT m.minute, coalesce(c.cpu, 0) AS cpu, coalesce(c.gpu, 0) AS gpu
FROM generate_series(:end_minute - :minutes, :end_minute - 1) AS m(minute)
LEFT JOIN counts c ON c.minute = m.minute
ORDER BY m.minute;
