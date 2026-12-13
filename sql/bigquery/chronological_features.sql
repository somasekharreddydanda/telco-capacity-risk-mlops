-- BigQuery / DuckDB Chronological Leakage-Free Feature Engineering & Forward Failure Window
-- Uses strictly historical lags/rolling trends up to timestamp T and forward-looking label over (T, T + 24h].

WITH base AS (
    SELECT
        link_id,
        region,
        ts_hour,
        utilization_pct,
        error_count,
        crc_errors,
        optical_rx_dbm,
        temperature_c,
        failure_event,
        LAG(utilization_pct, 1) OVER (PARTITION BY link_id ORDER BY ts_hour) AS util_lag_1h,
        LAG(utilization_pct, 6) OVER (PARTITION BY link_id ORDER BY ts_hour) AS util_lag_6h,
        LAG(utilization_pct, 24) OVER (PARTITION BY link_id ORDER BY ts_hour) AS util_lag_24h,
        AVG(utilization_pct) OVER (
            PARTITION BY link_id ORDER BY ts_hour ROWS BETWEEN 12 PRECEDING AND 1 PRECEDING
        ) AS util_roll_mean_12h,
        STDDEV_POP(utilization_pct) OVER (
            PARTITION BY link_id ORDER BY ts_hour ROWS BETWEEN 24 PRECEDING AND 1 PRECEDING
        ) AS util_roll_std_24h,
        SUM(error_count) OVER (
            PARTITION BY link_id ORDER BY ts_hour ROWS BETWEEN 12 PRECEDING AND CURRENT ROW
        ) AS error_roll_sum_12h,
        SUM(crc_errors) OVER (
            PARTITION BY link_id ORDER BY ts_hour ROWS BETWEEN 24 PRECEDING AND CURRENT ROW
        ) AS crc_roll_sum_24h,
        -- Strictly causal 6-hour temperature delta & optical degradation trend
        temperature_c - LAG(temperature_c, 6) OVER (PARTITION BY link_id ORDER BY ts_hour) AS temp_delta_6h,
        optical_rx_dbm - LAG(optical_rx_dbm, 12) OVER (PARTITION BY link_id ORDER BY ts_hour) AS optical_delta_12h,
        -- Forward-looking failure label over next 1..24 hours (strictly excluding current hour)
        MAX(failure_event) OVER (
            PARTITION BY link_id ORDER BY ts_hour ROWS BETWEEN 1 FOLLOWING AND 24 FOLLOWING
        ) AS failure_within_24h,
        -- Hours until next failure within 24h horizon for actionable lead-time evaluation
        ROW_NUMBER() OVER (PARTITION BY link_id ORDER BY ts_hour) AS link_seq
    FROM raw_link_telemetry
)
SELECT
    link_id,
    region,
    ts_hour,
    utilization_pct,
    error_count,
    crc_errors,
    optical_rx_dbm,
    temperature_c,
    COALESCE(util_lag_1h, utilization_pct) AS util_lag_1h,
    COALESCE(util_lag_6h, utilization_pct) AS util_lag_6h,
    COALESCE(util_lag_24h, utilization_pct) AS util_lag_24h,
    COALESCE(util_roll_mean_12h, utilization_pct) AS util_roll_mean_12h,
    COALESCE(util_roll_std_24h, 0.0) AS util_roll_std_24h,
    utilization_pct - COALESCE(util_lag_6h, utilization_pct) AS util_trend_6h,
    error_roll_sum_12h,
    crc_roll_sum_24h,
    COALESCE(temp_delta_6h, 0.0) AS temp_delta_6h,
    COALESCE(optical_delta_12h, 0.0) AS optical_delta_12h,
    failure_event,
    COALESCE(failure_within_24h, 0) AS failure_within_24h
FROM base
WHERE link_seq > 24
ORDER BY ts_hour, link_id;
