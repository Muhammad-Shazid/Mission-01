"""The keyword table (Rule Language §2): every fact a rule may read, with its meaning.

Plain words: a rule's English is linked to one of these names. The compiler shows these
meanings to the AI, and the engine computes the value of each name.
Anything not listed here is "missing" (Rule Language §1.5, §1.6 item 5).
"""
from __future__ import annotations

OUTGOING = "transfers, MFS cash-outs, card payments or bill payments (TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY)"
WIN = "whose time is in the {n} minutes before this event (both ends of the window included)"

EVENT_FIELDS: dict[str, str] = {
    "event.type": "The event type (LOGIN, DEVICE_CHANGE, SIM_SWAP, PASSWORD_RESET, BENEFICIARY_ADD, TRANSFER, MFS_CASHOUT, CARD_TXN, BILL_PAY, SALARY_CREDIT, REMITTANCE_IN, ANALYST_VERDICT).",
    "event.amount": "The amount in whole Taka (money events).",
    "event.account_id": "The customer's own account at the bank (money events).",
    "event.customer.id": "The customer.",
    "event.customer.segment": "The customer's segment: STUDENT, SALARIED, BUSINESS, ELDERLY, EXPAT_FAMILY or GENERAL.",
    "event.customer.age_band": "The customer's age band: 18-25, 26-35, 36-45, 46-59 or 60+.",
    "event.customer.account_age_days": "Days since the customer's account was opened.",
    "event.customer.last_active_days": "Days since the customer was last active before tonight.",
    "event.customer.avg_monthly_out": "The customer's average monthly outgoing amount in Taka.",
    "event.customer.home_geo": "The customer's usual city or district.",
    "event.geo": "Where this event was made (transfer, MFS cash-out, login).",
    "event.device_id": "The device used (transfer, login, password reset).",
    "event.rail": "The transfer rail: NPSB, BEFTN, RTGS or INTERNAL.",
    "event.memo": "Free text the customer wrote on a transfer or MFS cash-out; may be absent or null.",
    "event.counterparty.account_id": "The payee's account (transfer).",
    "event.counterparty.bank": "The payee's bank (transfer).",
    "event.counterparty.name": "The payee's name (transfer).",
    "event.counterparty.first_seen": "The date this customer first paid this payee, or null if never (transfer).",
    "event.agent_id": "The MFS agent who paid the cash out.",
    "event.card_id": "The card used (card payment).",
    "event.merchant.id": "The merchant (card payment).",
    "event.merchant.category": "What the merchant sells, e.g. GROCERY (card payment).",
    "event.merchant.country": "The merchant's country, e.g. BD (card payment).",
    "event.entry_mode": "How the card was used: ONLINE or POS.",
    "event.biller_category": "What kind of bill, e.g. ELECTRICITY (bill payment).",
    "event.source": "Who paid the salary (salary credit).",
    "event.source_country": "Where the remittance came from (incoming remittance).",
    "event.success": "Whether the login worked (login), boolean.",
    "event.old_device_id": "The device before the change (device change).",
    "event.new_device_id": "The device after the change (device change).",
    "event.method": "How the password was reset, e.g. SMS_OTP or CALL_CENTER (password reset).",
    "event.beneficiary.account_id": "The account saved as a payee (beneficiary add).",
    "event.beneficiary.bank": "The saved payee's bank (beneficiary add).",
    "event.beneficiary.name": "The saved payee's name (beneficiary add).",
    "event.ref_seq": "The seq of the earlier event the verdict is about (analyst verdict).",
    "event.verdict": "FRAUD or LEGIT (analyst verdict).",
}

BUILTINS: dict[str, str] = {
    "account.balance": "Integer. What the customer could still spend from the account just before this event (available balance).",
    "txn.hour": "Integer 0-23. The hour a clock in Dhaka showed when the event happened.",
    "txn.geo_is_home": "Boolean. Whether the event's geo is exactly the customer's home_geo (usual city or district).",
    "txn.amount_pct_of_monthly_avg": "Integer. floor(amount x 100 / max(1, avg_monthly_out)): the amount as a percentage of the customer's average monthly outgoing amount.",
    "counterparty.is_new": "Boolean. Whether this is a transfer to a payee this customer has never paid before (first_seen is null).",
    "counterparty.first_seen_days": "Integer. How many days ago, counted on a calendar in Dhaka, the customer first paid this payee. Missing if never paid.",
    "counterparty.confirmed_fraud": "Boolean. Whether the bank's analysts have confirmed this payee as a fraudster (a FRAUD verdict on an earlier transfer to it).",
    "counterparty.mins_since_beneficiary_add": "Integer. Full minutes since this customer last added this payee as a beneficiary. Missing if never.",
}

FEATURES: dict[str, str] = {
    "f.agents_90m": "Number of different MFS agents among the MFS cash-outs of the same account in the 90 minutes before this event; the current event also counts.",
    "f.bills_20m": "Number of earlier bill payments of the same account in the 20 minutes before this event; current event not counted.",
    "f.card_30m": "Number of earlier card payments of the same card in the 30 minutes before this event; current event not counted.",
    "f.card_cnt_5m": "Number of earlier card payments of the same card in the 5 minutes before this event; current event not counted.",
    "f.card_count_10m": "Number of earlier card payments of the same card in the 10 minutes before this event; current event not counted.",
    "f.card_max_120m": "Largest amount among the card payments of the same card in the 120 minutes before this event; the current event also counts. Missing if none.",
    "f.card_max_30m": "Largest amount among the earlier card payments of the same card in the 30 minutes before this event; current event not counted. Missing if none.",
    "f.card_txn_15m": "Number of earlier card payments of the same card in the 15 minutes before this event; current event not counted.",
    "f.cash_count_60m": "Number of earlier MFS cash-outs of the same customer in the 60 minutes before this event; current event not counted.",
    "f.cash_max_45m": "Largest amount among the earlier MFS cash-outs of the same account in the 45 minutes before this event; current event not counted. Missing if none.",
    "f.cashouts_10m": "Number of earlier MFS cash-outs of the same account in the 10 minutes before this event; current event not counted.",
    "f.cp_senders_30m": "Number of different sending accounts among the transfers to the same payee account in the 30 minutes before this event; the current event also counts.",
    "f.cust_amt_60m": "Sum of amounts over the earlier transfers or logins of the same customer in the 60 minutes before this event; current event not counted.",
    "f.dev_big_60m": "Number of earlier transfers or MFS cash-outs from the same device with amount at least 10000 in the 60 minutes before this event; current event not counted.",
    "f.dev_fail_30m": "Number of earlier failed logins (success false) on the same device in the 30 minutes before this event; current event not counted.",
    "f.dev_people_60m": "Number of different customers among the earlier logins or transfers on the same device in the 60 minutes before this event; current event not counted.",
    "f.devices_60m": "Number of different devices among the earlier logins of the same customer in the 60 minutes before this event; current event not counted.",
    "f.failed_25m": "Number of earlier failed logins (success false) of the same customer in the 25 minutes before this event; current event not counted.",
    "f.failed_logins_20m": "Number of earlier failed logins (success false) of the same customer in the 20 minutes before this event; current event not counted.",
    "f.failed_logins_30m": "Number of earlier failed logins (success false) of the same customer in the 30 minutes before this event; current event not counted.",
    "f.failed_logins_45m": "Number of earlier failed logins (success false) of the same customer in the 45 minutes before this event; current event not counted.",
    "f.failed_logins_60m": "Number of earlier failed logins (success false) of the same customer in the 60 minutes before this event; current event not counted.",
    "f.last_memo": "The memo of the latest earlier transfer of the same account. Missing if none or if it has no memo.",
    "f.last_out_memo": "The memo of the latest earlier transfer or MFS cash-out of the same account. Missing if none or if it has no memo.",
    "f.last_reset_method": "The method of the latest earlier password reset of the same customer. Missing if none.",
    "f.mins_since_device_change": "Whole minutes since the latest earlier device change of the same customer. Missing if none.",
    "f.mins_since_fail": "Whole minutes since the latest earlier failed login (success false) of the same customer. Missing if none.",
    "f.mins_since_login": "Whole minutes since the latest earlier successful login (success true) of the same customer. Missing if none.",
    "f.mins_since_out": f"Whole minutes since the latest earlier outgoing payment ({OUTGOING}) of the same account. Missing if none.",
    "f.mins_since_reset": "Whole minutes since the latest earlier password reset of the same customer. Missing if none.",
    "f.mins_since_sim_swap": "Whole minutes since the latest earlier SIM swap of the same customer. Missing if none.",
    "f.new_device": "The new device id of the latest earlier device change of the same customer. Missing if none.",
    "f.out_cnt_60m": f"Number of earlier outgoing payments ({OUTGOING}) of the same account in the 60 minutes before this event; current event not counted.",
    "f.out_new_sum_90m": "Sum of amounts over the earlier transfers of the same account to payees never paid before (first_seen missing or null) in the 90 minutes before this event; current event not counted.",
    "f.out_sum_30m_inc": f"Sum of amounts over the outgoing payments ({OUTGOING}) of the same account in the 30 minutes before this event; the current event ALSO counts.",
    "f.payers_60m": "Number of different sending accounts among the earlier transfers to the same payee account in the 60 minutes before this event; current event not counted.",
    "f.senders_15m": "Number of different sending accounts among the transfers to the same payee account in the 15 minutes before this event; the current event also counts.",
    "f.senders_to_cp_60m": "Number of different sending accounts among the transfers to the same payee account in the 60 minutes before this event; the current event also counts.",
    "f.small_card_10m": "Number of earlier card payments of the same card with amount at most 100 in the 10 minutes before this event; current event not counted.",
    "f.tr_max_60m": "Largest amount among the earlier transfers of the same account in the 60 minutes before this event; current event not counted. Missing if none.",
}
for _n in (10, 15, 20, 25, 30):
    FEATURES[f"f.out_count_{_n}m"] = (
        f"Number of earlier outgoing payments ({OUTGOING}) of the same account in the {_n} minutes before this event; current event not counted."
    )
for _n in (15, 30, 60, 90):
    FEATURES[f"f.out_sum_{_n}m"] = (
        f"Sum of amounts over the earlier outgoing payments ({OUTGOING}) of the same account in the {_n} minutes before this event; current event not counted."
    )

ALL_KEYWORDS: dict[str, str] = {**EVENT_FIELDS, **BUILTINS, **FEATURES}


def is_known(name: str) -> bool:
    """True if the name is a keyword of the table (an event field path, a built-in or a feature)."""
    if name in BUILTINS or name in FEATURES:
        return True
    return isinstance(name, str) and name.startswith("event.") and len(name) > len("event.")


def is_reportable(name: str) -> bool:
    """Facts that go into the response's `facts`: built-ins and features, never event.* fields."""
    return name in BUILTINS or name in FEATURES
