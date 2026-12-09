---
doc_type: policy
department: platform
service: general
version: "3.1"
---

<!-- page: 1 -->
# Production Deployment & Rollback Policy

## 1. Canary Rollback Triggers
Any production or canary deployment must be **immediately rolled back** to the previous stable version if any of the following conditions persist for **5 minutes**:

- HTTP 5xx error rate exceeds **1.5%** on a tier-0 service (`payments-api`, `auth-gateway`).
- Service error budget drops below **95.0%** during an active rollout window.
- A **P0** or **P1** incident is opened against the newly deployed version within 30 minutes of rollout.

<!-- page: 2 -->
## 2. Post-Rollback Verification & Audit Rules
Every rollback or incident status mutation performed by automated tooling (including the Ops Copilot MCP agent) must satisfy:

1. Parameterized SQL execution only — raw dynamic SQL strings are strictly prohibited.
2. Transactional audit log entry recorded in `ops_audit_log` capturing `previous_state` and `new_state`.
3. Mandatory post-action SQL read-back assertion confirming the persisted row state matches the expected post-transition state before notifying the operator.

