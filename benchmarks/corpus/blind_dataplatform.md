# Tidewater Data Platform — Operations Runbook

This runbook is for everyone who builds on the Tidewater data platform: the
platform team, analytics engineers, analysts and the machine learning team. It
says how data gets in, how it is transformed, who may see it, what it costs and
what to do when it breaks. If a wiki page disagrees with this file, this file
wins and the wiki page should be fixed.

## 1. Platform overview

### 1.1 Architecture at a glance

Product events arrive through Kafka, and Debezium streams row changes out of
the operational Postgres databases. Everything lands first in the `raw`
dataset in BigQuery, untouched, and dbt builds the `staging`, `core` and
`marts` layers on top of it. Airflow schedules every batch job. The streaming
path is a Flink job that writes to the `realtime` dataset with about 90 seconds
of lag; use it for monitoring, not for anything finance reports on.

### 1.2 Environments

There are three environments. In `dev` every engineer gets a personal dataset
named `dev_<username>` that is wiped every Sunday. `staging` is refreshed
nightly from a 5 percent sample of production, which is enough to catch broken
joins but not performance problems. `prod` is only ever written by CI with the
`tw-prod-runner` service account; never point a dbt run at prod from a laptop.

### 1.3 Ownership and contacts

Every dataset has an owning team, recorded in the `owners.yaml` file at the
root of the repository. The platform team owns ingestion and Airflow,
analytics engineering owns the marts and the ML team owns the feature store.
Questions go to the #data-platform channel; anything urgent outside office
hours goes to the pager.

## 2. Ingestion

### 2.1 Adding a new source

To bring a new table onto the platform, open a pull request that adds a source
entry under `sources/` with the table name, its primary key, the column that
records updates and the expected daily row count. The ingestion bot validates
the entry and creates the connector for you. A table without a primary key is
rejected, because rows that cannot be told apart cannot be deduplicated.

### 2.2 Change data capture

Debezium reads the Postgres write-ahead log through a replication slot. If a
connector stops, the slot keeps retaining WAL on the source database and its
disk slowly fills. The alert fires when retained WAL exceeds 20 GB; the on-call
engineer must then restart the connector or drop the slot within the hour,
before the product database runs out of space.

### 2.3 Event tracking

Product events are sent by the tracking SDK as JSON and validated against the
schema registry before they reach Kafka. An event that fails validation is not
dropped: it is written to the `events_quarantine` topic and kept for 14 days,
so it can be replayed once the schema or the client is fixed.

### 2.4 Late-arriving data

Mobile clients buffer events while they are offline and may deliver them days
later. Daily partitions therefore stay open for 72 hours. Any job that reads
yesterday's events must tolerate rows that are still arriving, and finance
figures are only considered final after the partition has closed.

## 3. Transformation

### 3.1 Model layers

Staging models rename and cast columns and do nothing else, one staging model
per source table. Core models join and deduplicate the staging models into
business entities such as customers, orders and subscriptions. Marts are
shaped for one team or one dashboard. A mart must never read from another
mart; logic that two marts share moves down into core.

### 3.2 Naming conventions

Model files carry a layer prefix: `stg_` for staging, `int_` for intermediate
helpers, `fct_` for facts and `dim_` for dimensions. Column names are
snake_case, booleans start with `is_` or `has_`, and every timestamp column
ends in `_at` and holds a UTC value.

### 3.3 Incremental models

Large fact tables are built incrementally. Each run processes only rows whose
`updated_at` is newer than the previous run, minus a three-hour lookback window
that catches rows committed out of order. A full refresh of `fct_events` costs
about $400 in compute, so ask in #data-platform before starting one.

### 3.4 Data tests

Every model declares its tests in its YAML file: `unique` and `not_null` on the
primary key at the very least, and `relationships` tests on its foreign keys. A
failing test on a core model blocks the deploy. On a mart, a failing test only
warns, because a mart is read by people who can be told about a problem.

### 3.5 Reviewing model changes

A pull request that changes a core model must include the CI output of
`dbt build --select state:modified+`, which builds the changed model and every
model that depends on it. Reviewers read the row-count diff that the CI bot
posts as a comment; a change of more than 2 percent needs an explanation in
the pull request description.

## 4. Orchestration

### 4.1 Scheduling

Airflow starts the nightly batch at 02:00 UTC, after the operational databases
have finished their own backups. DAGs are defined in code under `dags/`.
Changing a schedule in the Airflow UI is not allowed: the next deploy silently
overwrites it and nobody can see that it ever changed.

### 4.2 Retries and timeouts

Tasks retry three times with exponential backoff that starts at five minutes.
Every task must set an `execution_timeout`, and the DAG linter rejects a task
without one, because a hung query once held a warehouse slot for nineteen
hours and delayed every report the next morning.

### 4.3 Backfills

To recompute history, run:

```bash
# Rebuild one model for a date range, oldest day first
make backfill MODEL=fct_orders START=2025-01-01 END=2025-03-31
```

Never start a backfill by clearing task instances in the Airflow UI.
Backfills run in their own `backfill` queue, with at most four concurrent days,
so they cannot starve the nightly batch.

### 4.4 Dependencies between DAGs

A DAG that needs another DAG's output declares it with dataset-aware
scheduling, so it starts as soon as the upstream dataset is updated. Some old
DAGs still use an `ExternalTaskSensor`, which occupies a worker slot for as
long as it waits; replace it the next time you touch that DAG.

## 5. Data quality

### 5.1 Freshness targets

Every mart declares a freshness target in its YAML. A tier 1 mart (revenue,
active users) must be no more than 6 hours old at 09:00 in every business
region; tier 2 marts may be a day behind. The freshness monitor checks every
15 minutes and pages only for tier 1.

### 5.2 Anomaly detection

Row counts and key metrics of every core table are compared with a 28-day
seasonal baseline. A deviation of more than four standard deviations opens a
ticket automatically. It does not page anyone, because most anomalies turn out
to be real business events such as a marketing campaign.

### 5.3 Data contracts

A producing team signs a data contract for each source it owns: which columns
exist, their types, and which may never be null. The schema registry enforces
contracts for tracked events and the ingestion bot enforces them for change
data capture. A breaking change needs 30 days' notice in the #data-contracts
channel and a new contract version.

## 6. Access and privacy

### 6.1 Requesting access

Warehouse access is granted to groups, never to individual people. Request
membership of a group such as `analysts-finance` through the access portal.
The dataset owner approves the request, and membership expires after 180 days
unless it is renewed.

### 6.2 Personal data

Columns that hold personal data are tagged `pii` in the model YAML. In every
layer above staging, a policy tag masks them: analysts see a salted hash
instead of the email address or phone number. Unmasked access needs a
documented purpose and sign-off from the privacy officer.

### 6.3 Deletion requests

When a user asks to be forgotten, the privacy service publishes a deletion
event. A daily job removes that user's rows from every table that carries a
`user_id` column, well inside the legal deadline, and writes a proof-of-deletion
record to the audit log so the removal can be shown later.

### 6.4 Sharing data outside the company

Exports to partners go through the secure share bucket, never through email or
chat attachments. Every export needs a ticket that states its legal basis, and
aggregated figures must suppress any group smaller than 10 people so that no
individual can be singled out.

## 7. Cost and performance

### 7.1 Query cost guardrails

An interactive query may read at most 2 TB scanned; above that BigQuery fails
it with a quota error. Scheduled jobs use reserved slots instead of on-demand
pricing. A weekly cost report lists the twenty most expensive queries and who
ran them.

### 7.2 Partitioning and clustering

Fact tables are partitioned by event date and clustered by the columns that
queries filter on most, usually the customer identifier. A query that does not
filter on the partition column scans the entire table, so the SQL linter flags
it in the pull request.

### 7.3 Dashboard performance

Dashboards read from marts or from extracts, never from core tables. A
dashboard that takes longer than ten seconds to load is moved to an extract
that refreshes every hour.

## 8. Incidents

### 8.1 On-call

The platform on-call rotation is weekly and hands over on Tuesdays at 10:00
local time, so nobody inherits a weekend that is already in progress. The
on-call engineer triages pages, runs reruns and backfills, and owns
communication in #data-incidents.

### 8.2 Wrong numbers in a dashboard

When a dashboard shows wrong numbers, first put a warning banner on it with
`make banner DASHBOARD=<id>` so that readers know, then walk the lineage graph
to the first model whose output is wrong. Fix forward with a corrected model
and a backfill (§4.3); never edit warehouse tables by hand.

### 8.3 Postmortems

Any incident that kept a tier 1 mart stale beyond its target, or that published
wrong numbers outside the company, gets a written postmortem within five
business days. Postmortems are blameless and end with an owner and a due date
for every action item.

## 9. Machine learning features

### 9.1 Feature store

Features are defined once in the feature store and served two ways: from the
warehouse for training and from Redis for online inference. Both paths read
the same definition, which prevents training and serving from drifting apart.
Online features have a maximum staleness of 10 minutes.

### 9.2 Point-in-time correctness

Training sets are built with point-in-time joins: each example only sees the
feature values that existed at the moment its label was observed. Joining on
the latest value leaks the future into training and makes offline accuracy
look better than it will ever be in production.

## 10. Retention and deprecation

### 10.1 Retention

Raw data is kept for 400 days and staging data for 90 days; core and marts are
kept indefinitely unless a data contract says otherwise. Quarantined events
keep their own shorter window (§2.3).

### 10.2 Deprecating a model

To retire a model, mark it `deprecated: true` in its YAML with a removal date at
least 60 days away. Downstream owners are notified automatically, queries that
still read the model are logged, and it is dropped only once the logs show no
reads for a whole month.
