-- schema.sql
-- Defines the experiment_results table used throughout this project.

DROP TABLE IF EXISTS experiment_results;

CREATE TABLE experiment_results (
    user_id         INTEGER PRIMARY KEY,
    "group"         TEXT NOT NULL CHECK ("group" IN ('control', 'treatment')),
    device_type     TEXT NOT NULL,
    traffic_source  TEXT NOT NULL,
    visit_timestamp TEXT NOT NULL,
    converted       INTEGER NOT NULL CHECK (converted IN (0, 1))
);

CREATE INDEX idx_group ON experiment_results ("group");
CREATE INDEX idx_device ON experiment_results (device_type);
