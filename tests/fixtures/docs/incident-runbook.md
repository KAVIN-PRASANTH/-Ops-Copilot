---
doc_type: runbook
department: checkout-sre
service: payments-api
version: "2.4"
---

<!-- page: 1 -->
# Payments API Incident Response Runbook

## 1. High p99 Latency and Pgpool Saturation
When `payments-api` p99 latency exceeds **1500ms** for 3 consecutive minutes or pgpool waiting clients rise above **40**, follow this triage sequence:

1. Confirm active connection pool usage via operational telemetry (`get_service_health` and `list_incidents`).
2. Check whether a recent production deployment increased prepared statement lock contention or N+1 queries.
3. Temporarily raise `pgpool_max_connections` only after verifying PostgreSQL primary CPU stays below **75%**.
4. Drain stuck idle-in-transaction sessions older than **30 seconds** (`idle_in_transaction_session_timeout = 30000`).

<!-- page: 2 -->
## 2. Escalation and Incident Mitigation Workflow
For **P0** and **P1** incidents on `payments-api` (tier-0 service):

- Acknowledge the incident within **5 minutes** and assign an active on-call owner (`acknowledge_alert`).
- Transition incident status to `mitigating` once rollback or connection pool throttling begins.
- Only transition an incident to `resolved` after checkout p99 drops below **450ms** for 10 consecutive minutes and error budget burn returns below **1.0x**.
- Document the root cause and rollback SHA in `resolution_note` for audit compliance.

