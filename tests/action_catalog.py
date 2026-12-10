"""A seeded operational catalog and hand-labeled retrieval requests."""

import random
from copy import deepcopy
from dataclasses import dataclass
from typing import Any

_AREAS = {
    "suppliers": (
        (
            "supplier_email_normalize",
            "Trim leading and trailing whitespace from each supplier email address and lowercase it. Preserve list order and repeated addresses.",
        ),
        (
            "supplier_email_deduplicate",
            "Remove repeated supplier mailbox addresses using exact matches, retaining the first occurrence of each address in input order.",
        ),
        (
            "supplier_domain_counts",
            "Count supplier contacts per email domain to show which company hosts the most vendor mailboxes.",
        ),
        (
            "supplier_scorecard",
            "Combine delivery punctuality, defect percentage, and service ratings into a weighted vendor performance scorecard.",
        ),
        (
            "supplier_on_time_rate",
            "Calculate the fraction of a supplier's purchase order lines delivered by the committed date for the vendor scorecard.",
        ),
        (
            "supplier_tax_id_gaps",
            "Flag supplier master records without required tax registration identifiers for reconciliation with onboarding records.",
        ),
        (
            "supplier_payment_terms",
            "Compare vendor master payment terms against procurement agreements and list unexpected net-day settings.",
        ),
        (
            "supplier_certificate_expiry",
            "List vendors whose insurance certificates lapse within a supplied renewal window.",
        ),
        (
            "supplier_risk_tiers",
            "Assign risk tiers to approved suppliers using financial exposure and geographic concentration.",
        ),
        (
            "supplier_contact_role_route",
            "Select the accounts-payable, sales, or technical escalation contact for each vendor and requested role.",
        ),
        (
            "supplier_bank_detail_review",
            "Compare previous and proposed supplier payout account records to flag fields that changed for human review.",
        ),
        (
            "supplier_discontinued_skus",
            "Cross-reference vendor discontinuation notices against active catalog stock identifiers.",
        ),
        (
            "supplier_esg_attestation",
            "Index supplier ethical-sourcing attestations by issue date and flag vendors missing a current declaration.",
        ),
        (
            "supplier_quote_turnaround",
            "Measure average elapsed business days from supplier quote request to quote receipt by vendor.",
        ),
        (
            "supplier_min_order_exception",
            "Identify candidate orders below a vendor's minimum order amount or minimum order unit count.",
        ),
        (
            "supplier_lead_time_variance",
            "Compare expected and actual vendor replenishment lead times and list variances in business days.",
        ),
    ),
    "procurement": (
        (
            "procurement_three_way_match",
            "Reconcile purchase order, goods receipt, and vendor invoice lines by quantity and unit price before disbursement.",
        ),
        (
            "procurement_open_commitments",
            "Show the value still committed on unfilled purchase orders after received quantities and cancellations.",
        ),
        (
            "procurement_commodity_spend",
            "Summarize approved purchase spend by commodity classification and cost center.",
        ),
        (
            "procurement_contract_compliance",
            "Check purchasing transactions against signed contract price, approved vendor, and effective date.",
        ),
        (
            "procurement_price_variance",
            "Calculate purchase price variance by comparing the invoiced unit price against the standard cost.",
        ),
        (
            "procurement_duplicate_invoice",
            "Identify duplicate supplier invoice numbers and amounts before accounts payable processing.",
        ),
        (
            "procurement_requisition_routing",
            "Assign purchase requisition approvals from amount thresholds, cost centers, and purchase categories.",
        ),
        (
            "procurement_budget_remaining",
            "Compute current purchasing budget headroom after approved commitments across cost centers.",
        ),
        (
            "procurement_blanket_release",
            "Check a proposed blanket-order release against remaining quantity and agreement expiration.",
        ),
        (
            "procurement_renewals",
            "Build a list of purchasing contracts requiring notice or renewal before each agreed deadline.",
        ),
        (
            "procurement_expediting",
            "Rank late inbound purchase lines by shortage impact and expected vendor arrival.",
        ),
        (
            "procurement_discount_realization",
            "Estimate earned versus missed early-pay discounts using purchase invoice payment dates.",
        ),
        (
            "procurement_maverick_spend",
            "Identify expenditure placed outside preferred purchasing agreements or approved vendors.",
        ),
        (
            "procurement_bid_comparison",
            "Create an apples-to-apples bid comparison by normalizing quote currencies, quantities, and freight.",
        ),
        (
            "procurement_category_savings",
            "Report negotiated savings below baseline purchase prices for each sourcing category.",
        ),
        (
            "procurement_partial_receipts",
            "Find partially filled purchase orders and report remaining units by order line.",
        ),
    ),
    "inventory": (
        (
            "inventory_consolidate",
            "Merge duplicate stock snapshot rows by the combination of SKU and storage bin, sum on-hand quantity for each SKU-bin pair, and retain both keys.",
        ),
        (
            "inventory_reorder_flags",
            "Sum on-hand quantity for each SKU across bins. Return only SKU identifiers whose total is strictly below the supplied per-SKU reorder floor.",
        ),
        (
            "inventory_reorder_quantities",
            "Suggest how many units to purchase for each SKU to reach a target stock level, accounting for units already on order.",
        ),
        (
            "inventory_stockout_forecast",
            "Estimate the date each stock item will reach zero available units based on its recent order rate.",
        ),
        (
            "inventory_bin_utilization",
            "Summarize occupied volumetric capacity as a percentage of available space for each storage bin.",
        ),
        (
            "inventory_cycle_count_priorities",
            "Prioritize stock cycle counts using last-count date, item velocity, and discrepancies.",
        ),
        (
            "inventory_fifo_age",
            "Quantify aging warehouse stock using receipt timestamps and oldest-first allocation assumptions.",
        ),
        (
            "inventory_safety_stock",
            "Calculate a reserve inventory target using service level, demand variability, and replenishment lead time.",
        ),
        (
            "inventory_lot_expiry",
            "List warehouse inventory lots approaching labeled expiry and their remaining quantities.",
        ),
        (
            "inventory_shrinkage",
            "Compute shrinkage value by reconciling counted stock against expected inventory at unit cost.",
        ),
        (
            "inventory_sku_balance",
            "Calculate total available units per SKU across bins after subtracting allocated quantities.",
        ),
        (
            "inventory_sku_bins",
            "List every warehouse bin in which a requested SKU is currently present.",
        ),
        (
            "inventory_transfer_balance",
            "Recommend stock transfer quantities from excess locations to warehouses below target inventory.",
        ),
        (
            "inventory_abc",
            "Classify inventory items into ABC importance bands based on cumulative annual inventory consumption value.",
        ),
        (
            "inventory_velocity",
            "Calculate inventory turnover and days on hand per group using usage and average units.",
        ),
        (
            "inventory_reserved_audit",
            "Cross-check stock reservations against canceled customer orders and identify stranded allocations.",
        ),
    ),
    "receivables": (
        (
            "receivable_aging_totals",
            "Sum the unpaid balance amount of open customer invoices independently for each stated receivables aging bucket.",
        ),
        (
            "receivable_aging_counts",
            "Count how many open invoices fall in each receivables aging bucket regardless of their dollar amounts.",
        ),
        (
            "receivable_payment_match",
            "Match incoming customer payments to remaining invoice references, treating partial payments as remaining balances.",
        ),
        (
            "receivable_days_sales_outstanding",
            "Calculate days sales outstanding from average accounts receivable and credit sales over a time period.",
        ),
        (
            "receivable_customer_exposure",
            "Compute current exposure against approved credit limit by customer using outstanding balances and open orders.",
        ),
        (
            "receivable_statement",
            "Draft a customer account statement from open invoices, credits, adjustments, and payments.",
        ),
        (
            "receivable_collection_priority",
            "Prioritize overdue accounts for collection outreach using delinquency days, amount due, and history.",
        ),
        (
            "receivable_unapplied_cash",
            "List cash receipts that have not been applied to a customer invoice or account.",
        ),
        (
            "receivable_writeoff_review",
            "Identify small delinquent balances eligible for review against company write-off thresholds.",
        ),
        (
            "receivable_past_due_notices",
            "Prepare reminder notices for invoices overdue beyond a grace period.",
        ),
        (
            "receivable_payment_plan",
            "Calculate an equal-installment payment schedule from an outstanding balance and number of installments.",
        ),
        (
            "receivable_dispute_age",
            "Show how long each open invoice dispute has been unresolved and who owns it.",
        ),
        (
            "receivable_tax_totals",
            "Sum customer invoice tax amounts by jurisdiction and tax rate for reconciliation.",
        ),
        (
            "receivable_invoice_discount_applied",
            "Compare early-payment discounts granted to customers against authorized invoice discount terms.",
        ),
        (
            "receivable_forecast",
            "Forecast weekly incoming cash based on open invoice due dates and expected collection rates.",
        ),
        (
            "receivable_currency_exposure",
            "Quantify receivables by original currency alongside translated base-currency exposure.",
        ),
    ),
    "product": (
        (
            "review_count",
            "Return the integer number of submitted product review entries in a provided customer feedback list.",
        ),
        (
            "review_unique_author_count",
            "Count the distinct reviewers of a product by stable author identity, counting duplicate entries from one reviewer only once.",
        ),
        (
            "review_sentiment_distribution",
            "Classify product review text as positive, mixed, or negative and summarize the category distribution.",
        ),
        (
            "review_rating_average",
            "Calculate mean product star rating from numeric scores across submitted reviews.",
        ),
        (
            "review_helpfulness_rank",
            "Order product reviews by helpful-vote count and recency within a listing.",
        ),
        (
            "review_defect_themes",
            "Group complaints in product reviews into recurring product defect themes and extract representative comments.",
        ),
        (
            "review_suspicious_bursts",
            "Detect unusual clusters of identical reviews posted in a short interval for manual moderation.",
        ),
        (
            "product_attribute_gaps",
            "Find incomplete product listings by checking that mandatory category attributes have values.",
        ),
        (
            "product_assortment_overlap",
            "Compare duplicate merchandise listings across catalogs by brand, variant, and dimensions.",
        ),
        (
            "product_variant_rollup",
            "Roll up sales of distinct color and size variants under their parent product identifier.",
        ),
        (
            "product_lifecycle_stage",
            "Assign merchandise as launch, growth, mature, or sunset from effective dates and sales trends.",
        ),
        (
            "product_feature_impact",
            "Estimate how exposed product features change purchase conversion by comparing experiment cohorts.",
        ),
        (
            "product_catalog_translations",
            "List catalog item titles lacking a required localized translation for each target market.",
        ),
        (
            "product_description_length",
            "Validate product description lengths and detect listings that exceed retail marketplace character limits.",
        ),
        (
            "product_bundle_compatibility",
            "Identify product bundle combinations that share compatible accessories and required components.",
        ),
        (
            "product_margin_by_variant",
            "Calculate gross margin dollars and margin percentage separately for each merchandise variant.",
        ),
    ),
    "fulfillment": (
        (
            "shipment_carrier_delay",
            "Group delivery records by carrier and compute each carrier's arithmetic mean delay in minutes.",
        ),
        (
            "shipment_carrier_late_rate",
            "Calculate the percentage of each carrier's packages arriving after their promised delivery time.",
        ),
        (
            "shipment_carrier_delay_median",
            "Group deliveries by carrier and return median delivery delay in minutes for each carrier.",
        ),
        (
            "shipment_carrier_cost",
            "Summarize outbound freight charges per parcel and total shipping spend by carrier.",
        ),
        (
            "shipment_late_ids",
            "Return tracking identifiers for deliveries that missed their recipient's promised arrival deadline.",
        ),
        (
            "shipment_exception_route",
            "Classify parcel scan exceptions and route them for resolution according to carrier and exception cause.",
        ),
        (
            "shipment_dimensional_weight",
            "Compute billable parcel weight using dimensional divisor, physical dimensions, and actual scale weight.",
        ),
        (
            "shipment_proof_of_delivery_gaps",
            "Find delivered parcels with missing signatures or proof-of-delivery images.",
        ),
        (
            "shipment_manifest_merge",
            "Combine carrier shipment manifests while detecting duplicated tracking numbers.",
        ),
        (
            "shipment_pallet_cube",
            "Calculate pallet cubic volume for loading and check stacked dimensions against trailer constraints.",
        ),
        (
            "shipment_dock_schedule",
            "Find conflicting inbound truck dock appointment times at a distribution center.",
        ),
        (
            "shipment_address_checks",
            "Identify ship-to addresses that lack a country, postcode, or other required mail fields.",
        ),
        (
            "shipment_dispatch_age",
            "Measure the time between order release and physical carrier pickup at each dispatch station.",
        ),
        (
            "shipment_claims_open",
            "Track unsettled transport damage and loss claims by current claim status and claim age.",
        ),
        (
            "shipment_oversize_surcharge",
            "Estimate parcel oversize fees by carrier from published length and circumference thresholds.",
        ),
        (
            "shipment_tender_acceptance",
            "Compute freight carrier acceptance rate from tendered and accepted load requests.",
        ),
    ),
    "learning": (
        (
            "training_overdue_ids",
            "Return only learner IDs for incomplete course enrollments whose due date is before the supplied reference date in YYYY-MM-DD format.",
        ),
        (
            "training_overdue_count",
            "Count incomplete overdue learning registrations by course and team for a compliance dashboard.",
        ),
        (
            "training_expiring_credentials",
            "Find employee training certificates soon to expire and list their associated renewal deadlines.",
        ),
        (
            "training_completion_rate",
            "Calculate the percent of enrollments marked complete for each required corporate course.",
        ),
        (
            "training_course_waitlist",
            "Calculate available course seats and promote waitlisted employees by signup order.",
        ),
        (
            "training_calendar_conflicts",
            "Detect staff enrolled in overlapping instructor-led learning sessions.",
        ),
        (
            "training_skill_gaps",
            "Cross-check assessed employee skills against the competencies required by their role.",
        ),
        (
            "training_quiz_item_difficulty",
            "Calculate the percentage of correct quiz responses per question to identify difficult learning items.",
        ),
        (
            "training_manager_digest",
            "Summarize mandatory training progress, overdue courses, and the upcoming enrollment cutoff per manager.",
        ),
        (
            "training_training_hours",
            "Total recorded learning hours by employee and report progress against annual development targets.",
        ),
        (
            "training_course_cost",
            "Allocate instructor, room, and platform expense per enrollment across internal training sessions.",
        ),
        (
            "training_noshow_rate",
            "Calculate registered attendees who missed an instructor-led class as a share of course registrations.",
        ),
        (
            "training_prerequisite_check",
            "Find employees lacking completed prerequisite courses for advanced class enrollment.",
        ),
        (
            "training_credit_conversion",
            "Convert course hours to continuing education credits based on the accreditor's schedule.",
        ),
        (
            "training_cohort_attendance",
            "Tally sessions attended per learner across a multi-session training cohort.",
        ),
        (
            "training_feedback_sentiment",
            "Categorize post-course survey comments to identify common training strengths and complaints.",
        ),
    ),
    "service_desk": (
        (
            "support_sla_breach",
            "Find help desk tickets whose resolution deadline passed while their current workflow state remains open.",
        ),
        (
            "support_first_response",
            "Compute elapsed minutes from support ticket creation to the first human agent response.",
        ),
        (
            "support_incident_deduplication",
            "Cluster incident reports describing the same outage so support can link related tickets.",
        ),
        (
            "support_priority_assignment",
            "Assign a support ticket urgency level from business impact and the number of affected employees.",
        ),
        (
            "support_resolution_median",
            "Calculate the median elapsed time from service-desk ticket creation to final resolution.",
        ),
        (
            "support_escalation_route",
            "Route service desk tickets to the responsible specialist based on product and issue type.",
        ),
        (
            "support_backlog_by_queue",
            "Summarize unresolved help desk issue counts per agent queue and support tier.",
        ),
        (
            "support_kb_article_suggestions",
            "Identify knowledge base articles relevant to a new help desk request description.",
        ),
        (
            "support_repeat_contacts",
            "Identify customers who contacted the help desk multiple times for the same open issue.",
        ),
        (
            "support_reopen_rate",
            "Calculate the percentage of resolved support cases that later reopened.",
        ),
        ("support_followup_due", "Find open tickets missing their promised next customer update."),
        (
            "support_shift_assignment",
            "Assign service desk coverage by hour based on availability and historical ticket volume.",
        ),
        (
            "support_worklog_rollup",
            "Aggregate labor minutes logged against support tickets by agent and issue category.",
        ),
        (
            "support_attachment_redact",
            "Mask account references in support attachment text before sharing outside the assigned case team.",
        ),
        (
            "support_case_completion_check",
            "Flag resolved cases missing required category, resolution notes, or root cause tags.",
        ),
        (
            "support_channel_volume",
            "Plot counts of new support tickets by intake channel such as chat, email, or phone.",
        ),
    ),
    "workforce": (
        (
            "workforce_regular_hours",
            "Sum approved timecard hours per employee for the selected pay period.",
        ),
        (
            "workforce_overtime_flags",
            "Identify workers whose approved weekly hours exceed their applicable overtime threshold.",
        ),
        (
            "workforce_shift_overlap",
            "Find overlapping roster assignments for the same employee across work locations.",
        ),
        (
            "workforce_role_coverage",
            "Count scheduled people by job role and report shifts with fewer workers than the coverage minimum.",
        ),
        (
            "workforce_absence_rate",
            "Measure unplanned employee absence hours relative to scheduled hours by team.",
        ),
        (
            "workforce_leave_accrual",
            "Calculate earned paid-time-off hours using tenure tiers and hours worked.",
        ),
        (
            "workforce_leave_conflicts",
            "Find dates where approved vacation requests leave a team's staffing below target.",
        ),
        (
            "workforce_credential_expiry",
            "Identify professional licenses nearing expiry by employee and determine credential renewal deadlines.",
        ),
        (
            "workforce_hiring_funnel",
            "Summarize candidate counts and progression rates across stages of recruitment.",
        ),
        (
            "workforce_headcount_change",
            "Compare active employee headcount at two dates by site and department.",
        ),
        (
            "workforce_turnover",
            "Calculate voluntary employee turnover as departures divided by average headcount.",
        ),
        (
            "workforce_schedule_adherence",
            "Compare clock-in and clock-out times against assigned shifts.",
        ),
        (
            "workforce_timesheet_missing",
            "Find staff without a submitted timecard by the payroll deadline.",
        ),
        (
            "workforce_shift_differential",
            "Calculate pay premiums for worked hours on nights, weekends, or holidays.",
        ),
        (
            "workforce_manager_span",
            "Count direct reports per manager and flag spans above a configurable threshold.",
        ),
        (
            "workforce_exception_notes",
            "Summarize discrepancies on payroll audit exception records for review.",
        ),
    ),
    "facilities": (
        (
            "facilities_air_filter_schedule",
            "Compute the next due date for replacement of HVAC air filters using the last service and recurrence interval.",
        ),
        (
            "facilities_maintenance_response",
            "Calculate building maintenance response time from work order submission to technician arrival.",
        ),
        (
            "facilities_work_order_age",
            "Prioritize open maintenance jobs according to their days since creation and building criticality.",
        ),
        (
            "facilities_room_capacity",
            "Check planned meeting attendance against the posted occupancy limit for each reserved space.",
        ),
        (
            "facilities_room_booking_overlap",
            "Identify conference room booking conflicts when time intervals overlap within a room.",
        ),
        (
            "facilities_cleaning_inspection",
            "Aggregate janitorial inspection scores by building and floor and highlight failed items.",
        ),
        (
            "facilities_fire_inspection_due",
            "Find fire system inspection certificates due for renewal before their stated deadlines.",
        ),
        (
            "facilities_access_card_reclaim",
            "Find building access passes issued to departed staff so an administrator can collect them.",
        ),
        (
            "facilities_elevator_outages",
            "Aggregate scheduled and unscheduled elevator downtime by property.",
        ),
        (
            "facilities_work_order_cost",
            "Roll up facilities service labor and material expenses per maintenance ticket.",
        ),
        (
            "facilities_asset_service_history",
            "Build a chronological record of building equipment maintenance and parts replacement.",
        ),
        (
            "facilities_parking_overuse",
            "Compare daily assigned parking allocations against badge counters and flag lots over capacity.",
        ),
        (
            "facilities_desk_utilization",
            "Estimate percentage of booked or occupied desks by building and weekday.",
        ),
        (
            "facilities_vendor_visit_schedule",
            "Group planned contractor site visits by building and time window.",
        ),
        (
            "facilities_waste_pickup",
            "Identify serviced buildings that missed their contracted waste collection day.",
        ),
        (
            "facilities_lease_expirations",
            "List leased properties whose lease end date or notice deadline falls in the review period.",
        ),
    ),
    "energy": (
        (
            "energy_meter_gap",
            "Find missing interval readings in building electricity meter feeds based on the meter's expected sampling cadence.",
        ),
        (
            "energy_peak_demand",
            "Find the maximum measured electric power draw in kilowatts within each meter billing window.",
        ),
        (
            "energy_consumption_total",
            "Sum measured electric energy consumption in kilowatt-hours across meter intervals for each building.",
        ),
        (
            "energy_solar_generation",
            "Sum solar array generation by panel string and date to compare production.",
        ),
        (
            "energy_tariff_cost",
            "Estimate time-of-use electricity charges from consumption intervals and the relevant tariff schedule.",
        ),
        (
            "energy_load_baseline",
            "Estimate overnight building electricity load during unoccupied hours for energy auditing.",
        ),
        (
            "energy_degree_day_normalize",
            "Normalize building energy consumption per heating or cooling degree-day.",
        ),
        (
            "energy_carbon_scope2",
            "Calculate location-based Scope 2 electricity emissions from consumption and grid emission factors.",
        ),
        (
            "energy_carbon_fleet",
            "Compute operational fuel emissions for company vehicles using liters and fuel-specific factors.",
        ),
        (
            "energy_water_leak_signal",
            "Flag sustained water use overnight based on meter readings when a property is normally vacant.",
        ),
        (
            "energy_renewable_share",
            "Compute which fraction of consumed electricity was matched by owned renewable generation or certificates.",
        ),
        (
            "energy_battery_dispatch",
            "Summarize energy charged, energy discharged, and observed efficiency for a stationary battery.",
        ),
        (
            "energy_target_variance",
            "Compare monthly metered energy use against the energy conservation target for each location.",
        ),
        (
            "energy_grid_outage_duration",
            "Calculate duration of periods with no electrical service from recorded grid event start and recovery times.",
        ),
        (
            "energy_emission_intensity",
            "Divide operational greenhouse gas emissions by floor space for comparable building intensity.",
        ),
        (
            "energy_electric_bill_reconcile",
            "Compare utility bill quantities with internally metered energy use and flag unexplained differences.",
        ),
    ),
    "data_governance": (
        (
            "data_schema_drift",
            "Compare prior and current data schemas to list added or removed fields and column type changes.",
        ),
        (
            "data_header_standardize",
            "Normalize incoming table column names to lowercase snake case and produce a mapping from original headers.",
        ),
        (
            "data_duplicate_keys",
            "Find duplicate primary-key values that violate a table's uniqueness rule.",
        ),
        (
            "data_orphan_foreign_keys",
            "Find child rows whose referenced parent key does not exist in the linked data set.",
        ),
        (
            "data_null_profile",
            "Compute null value counts and missing-value percentages for each column.",
        ),
        (
            "data_schema_validate",
            "Validate incoming rows for required field presence and data types against a schema.",
        ),
        (
            "data_retention_due",
            "Identify records beyond their stated retention period for record owner review.",
        ),
        (
            "data_date_consistency",
            "Flag values in a date field that do not match its declared date format.",
        ),
        (
            "data_numeric_outliers",
            "Flag numeric values outside an interquartile-range threshold for investigation.",
        ),
        (
            "data_consistency_merge",
            "Compare two data extracts keyed by record identifier and report field-level mismatches.",
        ),
        (
            "data_checksum_verify",
            "Compare dataset file hash values with their expected integrity checksums.",
        ),
        (
            "data_cardinality",
            "Count distinct values per column to profile the spread of categories.",
        ),
        (
            "data_reference_vocabulary",
            "Find category values absent from an approved reference vocabulary.",
        ),
        (
            "data_stale_extracts",
            "List data feed deliveries that missed their expected refresh time.",
        ),
        (
            "data_field_lineage",
            "Trace downstream reporting columns to the source columns and transformations that derived them.",
        ),
        (
            "data_identifier_mask",
            "Mask personal identifier fields while retaining permitted last characters for audit comparison.",
        ),
    ),
    "production_quality": (
        (
            "quality_first_pass_yield",
            "Calculate the share of workpieces passing production inspection without rework.",
        ),
        (
            "quality_defect_pareto",
            "Rank manufacturing defect categories by count and compute their cumulative share of defects.",
        ),
        (
            "quality_process_capability",
            "Compute Cp and Cpk using specification limits and measured process mean and deviation.",
        ),
        (
            "quality_control_chart_limits",
            "Calculate upper and lower statistical control limits from baseline process samples.",
        ),
        (
            "quality_calibration_due",
            "Identify production gauges due for calibration using their last calibration and interval.",
        ),
        (
            "quality_scrap_value",
            "Calculate material scrapped by product line at recorded standard unit cost.",
        ),
        (
            "quality_rework_hours",
            "Aggregate time logged to remedial manufacturing steps by defect reason.",
        ),
        (
            "quality_lot_trace",
            "Trace the raw material batch identifiers associated with a finished goods lot.",
        ),
        (
            "quality_acceptance_plan",
            "Calculate required sample count and pass threshold for incoming inspection by lot size.",
        ),
        (
            "quality_line_changeover",
            "Measure production line downtime from final unit of the old run to initial unit of the new run.",
        ),
        (
            "quality_corrective_action_age",
            "Identify corrective and preventive actions past their agreed implementation dates.",
        ),
        (
            "quality_measurement_repeatability",
            "Quantify equipment measurement repeatability across repeated gauge readings.",
        ),
        (
            "quality_customer_return_reasons",
            "Group returned manufactured items by reason code to identify quality drivers.",
        ),
        (
            "quality_spec_check",
            "Compare measured product dimensions with their engineering tolerance limits.",
        ),
        (
            "quality_inspection_sampling_gaps",
            "Flag production lots without the required number of recorded inspection samples.",
        ),
        (
            "quality_downtime_causes",
            "Summarize manufacturing downtime minutes by machine stop category.",
        ),
    ),
    "customer_success": (
        (
            "customer_renewal_forecast",
            "Estimate upcoming customer subscription renewal value by contract end date and retention likelihood.",
        ),
        (
            "customer_churn_rate",
            "Calculate the fraction of active accounts that canceled subscriptions over a defined period.",
        ),
        (
            "customer_health_score",
            "Combine feature adoption, engagement, support burden, and survey results into an account health score.",
        ),
        (
            "customer_nps_score",
            "Compute Net Promoter Score by subtracting percentage of detractors from percentage of promoters.",
        ),
        (
            "customer_product_adoption",
            "Report which named product features a customer account activated and used within the review period.",
        ),
        (
            "customer_payment_failure_impact",
            "Find subscribers whose access is affected by repeated payment failures.",
        ),
        (
            "customer_contract_entitlements",
            "Compare actual product usage with contracted user-seat or service entitlements.",
        ),
        (
            "customer_seat_utilization",
            "Calculate the proportion of licensed seats actively used in each account.",
        ),
        (
            "customer_nurture_groups",
            "Segment accounts for adoption outreach from onboarding stage, usage, and engagement.",
        ),
        (
            "customer_value_realization",
            "Summarize progress towards the measurable outcomes stated in a customer's success plan.",
        ),
        (
            "customer_trial_activation",
            "Measure free-trial activation by comparing signups with users who completed a milestone.",
        ),
        (
            "customer_onboarding_age",
            "Measure days from subscription start until the account completed onboarding.",
        ),
        (
            "customer_upgrade_opportunities",
            "Find customer accounts consistently nearing contracted capacity for expansion review.",
        ),
        (
            "customer_escalation_summary",
            "Group key open account issues and their promised resolution dates for success managers.",
        ),
        (
            "customer_feedback_themes",
            "Group customer interview notes into recurrent service themes.",
        ),
        (
            "customer_commitment_tracker",
            "Track promised customer success follow-ups by owner and due date.",
        ),
    ),
    "retail": (
        (
            "retail_gross_margin",
            "Calculate gross profit and margin percentage by retail location after subtracting costs of goods sold.",
        ),
        (
            "retail_units_per_transaction",
            "Calculate the average number of line-item units sold per checkout transaction.",
        ),
        (
            "retail_average_transaction_value",
            "Calculate average checkout basket value as total net sales divided by transaction count.",
        ),
        (
            "retail_store_traffic_conversion",
            "Calculate purchase conversion rate by dividing transactions by visitor counts for each store.",
        ),
        (
            "retail_promotion_lift",
            "Estimate incremental unit sales during a discount promotion relative to a baseline.",
        ),
        (
            "retail_returns_rate",
            "Calculate returned units as a percent of units sold for each store and merchandise category.",
        ),
        (
            "retail_basket_affinity",
            "Find pairs of merchandise items frequently purchased in the same retail basket.",
        ),
        (
            "retail_loyalty_redemption",
            "Report redeemed loyalty points and unused reward balances by program tier.",
        ),
        (
            "retail_shelf_share",
            "Calculate the share of shelf facings allocated to each brand in a merchandise category.",
        ),
        (
            "retail_cash_reconciliation",
            "Compare expected till cash to counted end-of-shift cash by checkout register.",
        ),
        (
            "retail_pickup_readiness",
            "Find click-and-collect orders awaiting merchandise confirmation near their pickup slot.",
        ),
        (
            "retail_markdown_plan",
            "Calculate planned clearance prices for aged retail merchandise using the markdown schedule.",
        ),
        (
            "retail_visit_heatmap",
            "Aggregate shopper footfall counts by store zone and hour of day.",
        ),
        (
            "retail_associate_sales",
            "Calculate assigned net sales per staff member across retail register shifts.",
        ),
        (
            "retail_ticket_pricing_gaps",
            "Find shelf labels with a price different from the amount charged at point of sale.",
        ),
        (
            "retail_stock_on_display",
            "Compare shelf quantities to approved planogram presentation minimums.",
        ),
    ),
    "communications": (
        (
            "communications_subject_length",
            "Flag proposed email campaign subject lines above a specified character budget.",
        ),
        (
            "communications_link_inventory",
            "Extract linked destinations and anchor text from HTML newsletter drafts.",
        ),
        (
            "communications_translation_parity",
            "Find multilingual outreach briefs with sections missing in one language version.",
        ),
        (
            "communications_approval_queue",
            "Sort draft announcements by intended send date and pending approval owner.",
        ),
        (
            "communications_delivery_bounces",
            "Group undeliverable messages by bounce code and recipient mail domain.",
        ),
        (
            "communications_optout_cleanup",
            "Exclude opted-out subscriber addresses from a candidate mailing list using an explicit suppression list.",
        ),
        (
            "communications_open_rate",
            "Compute email campaign open rate from unique opens and delivered messages.",
        ),
        (
            "communications_click_through",
            "Compute email campaign click-through rate as unique recipients clicking a link divided by delivered messages.",
        ),
        (
            "communications_utm_validation",
            "Verify campaign links contain the required source, medium, and campaign tracking parameters.",
        ),
        (
            "communications_readability",
            "Estimate reading grade level and average sentence length for draft guidance text.",
        ),
        (
            "communications_announcement_calendar",
            "Group scheduled announcements by audience and date to spot send conflicts.",
        ),
        (
            "communications_alt_text_gaps",
            "Find newsletter image elements lacking useful alternative text.",
        ),
        (
            "communications_brand_spelling",
            "Check copy against preferred brand spellings and terminology.",
        ),
        (
            "communications_localized_time",
            "Format a scheduled briefing date and time for recipients in different local time zones.",
        ),
        (
            "communications_repeated_paragraphs",
            "Identify duplicated paragraphs within a draft communication.",
        ),
        (
            "communications_survey_digest",
            "Summarize responses to internal communications surveys into key themes and recommended follow-ups.",
        ),
    ),
}

_EMPTY_INPUT_SCHEMA = {"type": "object", "additionalProperties": False}


@dataclass(frozen=True)
class SearchCase:
    key: str
    query: str
    near_neighbor: str | None = None


@dataclass(frozen=True)
class ActionCatalog:
    registrations: list[dict[str, Any]]
    names: dict[str, str]
    area_by_key: dict[str, str]


def make_catalog(overrides: dict[str, dict[str, Any]] | None = None) -> ActionCatalog:
    """Build the test-only registration batch with reproducible opaque action IDs."""
    entries = [
        (area, key, description) for area, actions in _AREAS.items() for key, description in actions
    ]
    rng = random.Random(384_721)
    names = {key: f"op_{rng.getrandbits(64):016x}" for _, key, _ in entries}
    selected = overrides or {}
    if unknown := set(selected) - names.keys():
        raise ValueError(f"Unknown benchmark actions: {', '.join(sorted(unknown))}")
    if any(details.keys() - {"input_schema", "output_schema"} for details in selected.values()):
        raise ValueError("Benchmark overrides only accept input and output schemas")

    rng.shuffle(entries)
    specs = [
        {
            "name": names[key],
            "description": description,
            "input_schema": deepcopy(_EMPTY_INPUT_SCHEMA),
            **deepcopy(selected.get(key, {})),
        }
        for _, key, description in entries
    ]
    return ActionCatalog(specs, names, {key: area for area, key, _ in entries})


VOCABULARY_QUERIES = (
    SearchCase(
        "supplier_email_normalize",
        "Clean up the vendor mailbox strings so blank padding is gone and every letter is lower case. Keep repeated entries.",
        "supplier_email_deduplicate",
    ),
    SearchCase(
        "supplier_email_deduplicate",
        "Collapse repeated vendor mailbox addresses, keeping the earliest list position for each exact address.",
        "supplier_email_normalize",
    ),
    SearchCase(
        "supplier_certificate_expiry",
        "Which vendors need a renewed proof-of-insurance document within the upcoming review period?",
        "supplier_esg_attestation",
    ),
    SearchCase(
        "supplier_quote_turnaround",
        "For each vendor, measure how many working days pass on average before they send back pricing I asked for.",
        "supplier_lead_time_variance",
    ),
    SearchCase(
        "procurement_three_way_match",
        "Before paying the vendor, check that what we ordered, physically received, and were billed agree line by line.",
        "procurement_contract_compliance",
    ),
    SearchCase(
        "procurement_open_commitments",
        "How many dollars are still tied up in outstanding POs after we account for delivered and dropped items?",
        "procurement_partial_receipts",
    ),
    SearchCase(
        "procurement_requisition_routing",
        "Who needs to sign off on each internal buy request given the spend level, department code, and what is being bought?",
        "procurement_contract_compliance",
    ),
    SearchCase(
        "procurement_discount_realization",
        "Find which supplier prompt-payment savings we captured or lost by looking at when we actually settled the bills.",
        "procurement_category_savings",
    ),
    SearchCase(
        "inventory_consolidate",
        "Combine duplicate inventory snapshots for the same product code in the same storage slot, adding quantities within each pair.",
        "inventory_sku_balance",
    ),
    SearchCase(
        "inventory_reorder_flags",
        "Give me the product codes where units on hand across all their bins are strictly lower than each item's replenishment trigger.",
        "inventory_reorder_quantities",
    ),
    SearchCase(
        "inventory_safety_stock",
        "Work out the cushion of warehouse units we need to hit the fill-rate goal given swings in demand and supplier transit time.",
        "inventory_reorder_quantities",
    ),
    SearchCase(
        "inventory_shrinkage",
        "Put a dollar value on the merchandise that went missing between our book quantity and physical stocktake.",
        "inventory_sku_balance",
    ),
    SearchCase(
        "receivable_aging_totals",
        "For overdue customer bills in each age band, how much money is still unpaid in that band?",
        "receivable_aging_counts",
    ),
    SearchCase(
        "receivable_aging_counts",
        "Break out the number of unsettled bills in each days-past-due range. I need a tally of bills.",
        "receivable_aging_totals",
    ),
    SearchCase(
        "receivable_unapplied_cash",
        "Show payments that came in and haven't been posted against anyone's customer balance or bill.",
        "receivable_payment_match",
    ),
    SearchCase(
        "receivable_forecast",
        "Estimate how much payment cash we'll take in each week using upcoming customer bill deadlines and the expected proportion we'll collect.",
        "receivable_customer_exposure",
    ),
    SearchCase(
        "review_count",
        "How many entries are in the customer feedback list for this item, including multiple posts by the same person?",
        "review_unique_author_count",
    ),
    SearchCase(
        "review_unique_author_count",
        "How many different people left feedback about this item? Give one credit to each author even if they posted twice.",
        "review_count",
    ),
    SearchCase(
        "review_rating_average",
        "Find the arithmetic average of the number of stars customers gave the item.",
        "review_sentiment_distribution",
    ),
    SearchCase(
        "product_catalog_translations",
        "Show which marketplace listing titles are still missing a localized version for the languages we're launching.",
        "communications_translation_parity",
    ),
    SearchCase(
        "shipment_carrier_delay",
        "For each company delivering parcels, what was its average lateness in minutes?",
        "shipment_carrier_delay_median",
    ),
    SearchCase(
        "shipment_carrier_delay_median",
        "I need the middle value of late delivery minutes for each parcel company.",
        "shipment_carrier_delay",
    ),
    SearchCase(
        "shipment_dimensional_weight",
        "For parcel billing, compare scale weight to the volume-based weight using the dimensional divisor.",
        "shipment_oversize_surcharge",
    ),
    SearchCase(
        "shipment_proof_of_delivery_gaps",
        "List packages marked delivered where nobody recorded a signature or a delivery photo.",
        "shipment_late_ids",
    ),
    SearchCase(
        "training_overdue_ids",
        "Which learner IDs still haven't finished an assigned class whose deadline is earlier than my as-of date?",
        "training_overdue_count",
    ),
    SearchCase(
        "training_course_waitlist",
        "Fill newly free class places in the order staff added themselves to the waiting list.",
        "training_calendar_conflicts",
    ),
    SearchCase(
        "training_quiz_item_difficulty",
        "For every test question, what fraction of learners chose the right response?",
        "training_completion_rate",
    ),
    SearchCase(
        "training_prerequisite_check",
        "Before enrolling employees in the advanced class, see who never passed the required earlier courses.",
        "training_skill_gaps",
    ),
    SearchCase(
        "support_first_response",
        "Measure how many minutes a help request sat before an actual agent replied the first time.",
        "support_resolution_median",
    ),
    SearchCase(
        "support_resolution_median",
        "What is the middle time between case opening and the support team finally fixing the issue?",
        "support_first_response",
    ),
    SearchCase(
        "support_incident_deduplication",
        "Our help desk has several tickets about the same interruption. Group them so responders can work the underlying incident once.",
        "support_repeat_contacts",
    ),
    SearchCase(
        "support_reopen_rate",
        "What portion of service cases came back after agents had already marked them resolved?",
        "support_backlog_by_queue",
    ),
    SearchCase(
        "workforce_regular_hours",
        "Add up the authorized time on each employee's submitted timesheets for this payroll cycle.",
        "workforce_overtime_flags",
    ),
    SearchCase(
        "workforce_overtime_flags",
        "Who worked more approved time this week than the overtime cutoff for their role?",
        "workforce_regular_hours",
    ),
    SearchCase(
        "workforce_leave_accrual",
        "Work out how much vacation balance each person earned this period based on length of service and hours on the clock.",
        "workforce_leave_conflicts",
    ),
    SearchCase(
        "workforce_shift_differential",
        "Calculate the extra amounts owed for hours employees covered at night, on public holidays, or over the weekend.",
        "workforce_overtime_flags",
    ),
    SearchCase(
        "facilities_air_filter_schedule",
        "From when the building ventilation filter was last swapped and how often we change it, give me its next service day.",
        "facilities_asset_service_history",
    ),
    SearchCase(
        "facilities_room_booking_overlap",
        "Find double-booked meeting rooms even when two different reservations only overlap part of their times.",
        "facilities_room_capacity",
    ),
    SearchCase(
        "facilities_access_card_reclaim",
        "Which physical entry badges are still assigned to people who have already left the organization?",
        "workforce_turnover",
    ),
    SearchCase(
        "facilities_lease_expirations",
        "Which of our rented buildings have a tenancy ending soon or a deadline to notify the landlord?",
        "procurement_renewals",
    ),
    SearchCase(
        "energy_meter_gap",
        "Our electric meter is meant to sample on a regular interval. Tell me which expected timestamps have no reading.",
        "energy_grid_outage_duration",
    ),
    SearchCase(
        "energy_peak_demand",
        "What was the highest instantaneous kW our buildings drew during their billing periods?",
        "energy_consumption_total",
    ),
    SearchCase(
        "energy_consumption_total",
        "Add up the kWh across recorded intervals to get how much electricity each site consumed.",
        "energy_peak_demand",
    ),
    SearchCase(
        "energy_carbon_scope2",
        "Estimate indirect greenhouse gas emissions from purchased power using the electric grid factor for each location.",
        "energy_carbon_fleet",
    ),
    SearchCase(
        "data_schema_drift",
        "Between these two snapshots of the table definition, show which columns appeared, disappeared, or switched data type.",
        "data_schema_validate",
    ),
    SearchCase(
        "data_orphan_foreign_keys",
        "Which dependent rows point at parent identifiers that aren't present in the referenced table?",
        "data_duplicate_keys",
    ),
    SearchCase(
        "data_null_profile",
        "Tell me how many blanks, and what percent of rows are missing, in each field of the dataset.",
        "data_cardinality",
    ),
    SearchCase(
        "data_stale_extracts",
        "Which feeds haven't been delivered by the time they were supposed to refresh?",
        "data_date_consistency",
    ),
    SearchCase(
        "quality_first_pass_yield",
        "What percentage of units cleared their first factory inspection before any repair work?",
        "quality_rework_hours",
    ),
    SearchCase(
        "quality_defect_pareto",
        "Order factory flaw causes from most to least common and give the running percentage to show the few biggest contributors.",
        "quality_customer_return_reasons",
    ),
    SearchCase(
        "quality_process_capability",
        "Use the permitted spec endpoints and the spread and mean of the process to calculate the two capability indices.",
        "quality_control_chart_limits",
    ),
    SearchCase(
        "quality_line_changeover",
        "Time the gap between the last unit completed for one production run and the first unit completed for its replacement.",
        "quality_downtime_causes",
    ),
    SearchCase(
        "customer_churn_rate",
        "What percent of active subscriptions ended because the accounts canceled during this interval?",
        "customer_renewal_forecast",
    ),
    SearchCase(
        "customer_seat_utilization",
        "Of the user seats each client paid for, show the fraction that people actually use.",
        "customer_contract_entitlements",
    ),
    SearchCase(
        "customer_nps_score",
        "Take the share of customers inclined to recommend us and subtract the share of detractors.",
        "customer_health_score",
    ),
    SearchCase(
        "customer_onboarding_age",
        "How many calendar days elapsed from the day a new customer subscribed to the date they finished getting set up?",
        "customer_trial_activation",
    ),
    SearchCase(
        "retail_average_transaction_value",
        "How much money does the typical checkout basket bring in per sale at the register?",
        "retail_units_per_transaction",
    ),
    SearchCase(
        "retail_units_per_transaction",
        "Average the item quantities in till receipts to show how many pieces customers buy per checkout.",
        "retail_average_transaction_value",
    ),
    SearchCase(
        "retail_basket_affinity",
        "Which two different goods do shoppers often purchase together on one receipt?",
        "retail_units_per_transaction",
    ),
    SearchCase(
        "retail_cash_reconciliation",
        "At closing, compare the actual money in each register drawer with the amount the tills should have collected.",
        "retail_ticket_pricing_gaps",
    ),
    SearchCase(
        "communications_open_rate",
        "For email we delivered, calculate the proportion of recipients who opened it at least once.",
        "communications_click_through",
    ),
    SearchCase(
        "communications_click_through",
        "What share of delivered marketing emails got a recipient to follow one of the links inside?",
        "communications_open_rate",
    ),
    SearchCase(
        "communications_alt_text_gaps",
        "Flag pictures in the email newsletter that a screen reader can't describe because their alternative labels are empty.",
        "communications_link_inventory",
    ),
    SearchCase(
        "communications_optout_cleanup",
        "Filter my proposed distribution list against the unsubscribed contacts before it goes to the mailing team.",
        "communications_delivery_bounces",
    ),
)
