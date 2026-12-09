---
doc_type: policy
department: hr
category: leave
version: "2.0"
---

<!-- page: 1 -->
# Company Leave, Absence & Carryover Policy

## 1. Annual Leave, Accrual & Quarter-End Blackout Rules
- **Annual Leave Allowance:** Full-time employees accrue **20 days** of paid annual leave per calendar year (earned monthly at **1.67 days per month**). Employees joining mid-year receive a prorated allowance starting from their join date.
- **Advance Notice Schedule:**
  - Short leave (**1 to 2 days**): submit at least **2 business days** in advance.
  - Medium leave (**3 to 4 days**): submit at least **7 calendar days** in advance.
  - Extended leave (**5 or more consecutive days**): submit at least **14 calendar days** in advance so project handoff and coverage are arranged.
- **Finance & Quarter-End Blackout:** Employees in the Finance and Payroll teams should avoid scheduling optional annual leave during the **last 5 business days** of March, June, September, and December unless pre-approved by the Finance Director.
- **Negative Leave Balance (Emergency Advance):** Full-time employees who have exhausted their annual leave balance may borrow up to **3 advance leave days** for genuine family emergencies with both Reporting Manager and HR Partner approval; borrowed days are deducted from next quarter's accrual or final settlement if exiting early.

## 2. Sick Leave, Medical Certificates & Year-End Carryover
- **Paid Sick Leave:** Full-time employees receive **10 days** of paid sick leave annually starting Day 1 (including during the 90-day probation period). Interns receive **5 paid sick days** per year.
- **Medical Certificate Requirement:** Sick leave absences longer than **2 consecutive days** (**3 or more consecutive working days**) require an uploaded doctor's medical certificate or clinic discharge note in the HR portal within **48 hours** of returning to work before HR marks the leave compliant.
- **Sandwich / Weekend Counting Rule:** Weekends (Saturday and Sunday) and official public holidays falling inside a **1 to 4 day** weekday leave block are NOT deducted from leave balances; however, approved extended leave blocks of 2+ weeks count continuous calendar periods per regional labor rules.
- **Year-End Carryover Cap:** Up to **5 unused annual leave days** automatically carry forward into the next calendar year and must be used by **March 31** (carryover days expire after Q1). Unused sick leave never carries over and resets on December 31.

<!-- page: 2 -->
# Work From Home (WFH), Hybrid Schedule & Approval Matrix

## 3. Hybrid Work Schedule & Temporary Remote Policy
- **Weekly Hybrid Cadence:** Full-time office-based staff follow a 3-day in-office schedule (Tuesday, Wednesday, Thursday) and may take up to **2 Work-From-Home (WFH) days per week** (typically Monday and Friday) with manager notification at least **1 day ahead**.
- **Core Collaboration Hours:** During WFH days, all employees must remain reachable on Slack/Teams and available for meetings between **10:00 AM and 4:00 PM** local time.
- **Work-From-Anywhere (Temporary International/Domestic Remote):** After completing **6 months** of tenure, full-time employees may request up to **2 weeks per calendar year** of Work-From-Anywhere remote travel, provided IT confirms corporate VPN access and Finance verifies there are no cross-border payroll tax restrictions.

## 4. Leave Approval Hierarchy, Parental & Family Leave
- **Approval Authority Matrix:**
  - Leave requests of **1 to 5 consecutive days** (`pending` status) can be approved directly by the employee's reporting **Manager**.
  - Leave requests longer than **5 consecutive days** (for example, a **7-day vacation**) require secondary **HR Director approval** in addition to reporting Manager sign-off.
  - Same-day emergency sick or bereavement requests should be messaged to the manager before **9:30 AM** and logged retroactively within 24 hours.
- **Parental & Adoption Leave:**
  - Primary caregivers who have completed their **90-day probation period** receive **12 weeks** of 100% paid parental leave (usable continuously or in two blocks within 12 months of birth or adoption).
  - Secondary caregivers receive **4 weeks** of paid paternity/partner leave within **6 months** of birth or adoption.
- **Bereavement, Marriage & Sabbatical Leave:**
  - **Bereavement Leave:** Up to **5 paid days** for immediate family (spouse, parent, child, sibling, grandparent) and **2 days** for extended relatives.
  - **Marriage Leave:** **3 consecutive paid days** once during employment with the company.
  - **Unpaid Sabbatical:** After **3 years** of continuous full-time service, employees may apply for up to **4 weeks** of job-protected unpaid sabbatical leave with Department VP approval.

<!-- page: 3 -->
# Public Holidays, Compensatory Off (Comp-Off) & Absence Rules

## 5. Annual Holiday Calendar & Floating Optional Holidays
- **Fixed Public Holidays:** The company observes **10 fixed national and regional public holidays** published each December for the upcoming year. Employees are never charged annual leave when a public holiday overlaps with a planned vacation.
- **Floating Cultural Holidays:** Full-time employees receive **2 floating optional holidays** per year to observe religious festivals, cultural milestones, or personal wellness days with 3 days prior manager notice.

## 6. Weekend Work, On-Call & Compensatory Off (Comp-Off)
- **Eligibility & Pre-Approval:** Salaried full-time employees asked to work on a scheduled weekend, release freeze, or public holiday must get **written manager pre-approval** (or incident escalation pager confirmation) to earn Compensatory Off.
- **Comp-Off Accrual Tiers:**
  - **2 to 4 hours** of weekend/holiday work earns **0.5 day** Comp-Off.
  - **More than 4 hours** of weekend/holiday work earns **1.0 full day** Comp-Off.
- **Expiration Rule:** Earned Comp-Off credits expire **60 calendar days** after the worked weekend/holiday and cannot be carried across fiscal years or cashed out upon resignation.

## 7. Unplanned Absence & No-Show Escalation
- Employees unable to log in due to illness, transit disruption, or internet outage must inform their manager within **2 hours** of shift start.
- **Unapproved Absence (No-Call / No-Show):** Being absent for **3 consecutive business days** without notifying either the Reporting Manager or HR triggers an HR wellness outreach check first, followed by a formal written warning if unreachable without documented emergency cause.

<!-- page: 4 -->
# Leave Cancellation, Resignation Encashment & Audit Compliance

## 8. Modifying or Cancelling Approved Leave Requests
- **Full Cancellation:** Employees whose travel plans change may cancel an `approved` leave request at least **24 hours before `start_date`**. Cancelling restores the deducted days back into `annual_leave_balance` or `sick_leave_balance` immediately and records an entry in `ops_audit_log`.
- **Early Return / Shortening Leave:** If an employee cuts short an approved 5-day trip and resumes work after 3 days, the manager must update the leave note and email `hr-ops` within 48 hours so the unused 2 days are credited back.

## 9. Notice Period & Final Settlement Leave Encashment
- **Notice Period Policy:** Standard resignation notice period is **30 days** for individual contributors (`P3`/Staff) and **60 days** for Managers, Senior Engineers, and Leads.
- **Leave During Notice Period:** Pre-booked or newly requested annual leave normally **cannot** shorten the notice period; taking approved emergency leave extends the final working day by an equal number of days unless waived in writing by the Department VP and HR Director.
- **Leave Encashment on Exit:** Upon resignation or termination in good standing (excluding summary dismissal for misconduct), unused accrued `annual_leave_balance` up to a maximum cap of **20 days** is encashed in the Final & Full Settlement payroll calculation (`daily base salary = annual base / 260`). Sick leave, WFH quota, and unused Comp-Off are never encashed.
