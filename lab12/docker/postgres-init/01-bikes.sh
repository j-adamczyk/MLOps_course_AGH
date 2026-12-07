#!/bin/sh
# Runs once, when Postgres volume is created. Creates the "operational database"
# of our bike sharing company, which is the data source for ML pipelines.
set -e

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" <<SQL
CREATE USER bikes WITH PASSWORD 'bikes';
CREATE DATABASE bikes OWNER bikes;
SQL

psql -v ON_ERROR_STOP=1 --username "$POSTGRES_USER" --dbname bikes <<SQL
CREATE TABLE rentals (
    ts          TIMESTAMP NOT NULL,  -- start of the hour
    holiday     BOOLEAN NOT NULL,
    workingday  BOOLEAN NOT NULL,
    weather     SMALLINT NOT NULL,   -- 1 = clear, 2 = mist, 3 = light rain / snow, 4 = heavy rain / snow
    temperature REAL NOT NULL,       -- Celsius
    humidity    SMALLINT NOT NULL,   -- %
    windspeed   REAL NOT NULL,       -- km/h
    casual      INTEGER NOT NULL,    -- rentals by casual users
    registered  INTEGER NOT NULL,    -- rentals by registered users
    rentals     INTEGER NOT NULL     -- total rentals in this hour
);
COPY rentals FROM '/seed/rentals.csv' WITH (FORMAT csv, HEADER true);
CREATE INDEX rentals_ts_idx ON rentals (ts);
ALTER TABLE rentals OWNER TO bikes;
SQL
