"""The bank's money book for one night (Problem Statement §10).

Plain words: every account has an "available" balance. Approved payments take money away,
holds put money aside (it is not available until an analyst decides), and money coming in
is always added. A frozen account cannot send money any more, but can still receive it.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from app.models import DHAKA


@dataclass
class Hold:
    """Money put aside by a HOLD decision, waiting for an analyst verdict."""

    account: str
    amount: int
    receiver: str | None  # the receiving A- account of an INTERNAL transfer, else None
    open: bool = True


class Ledger:
    def __init__(self, accounts: dict[str, int], hold_capacity_per_hour: int):
        self.available: dict[str, int] = dict(accounts)
        self.frozen: set[str] = set()
        self.holds: dict[int, Hold] = {}  # seq of the held event -> hold
        self.hold_capacity = hold_capacity_per_hour
        self.holds_used: dict[tuple, int] = {}  # (date, hour) on the Dhaka clock -> final HOLDs

    # --- balances -------------------------------------------------------------------
    def balance(self, account: str) -> int:
        return self.available.get(account, 0)

    def credit(self, account: str, amount: int) -> None:
        self.available[account] = self.available.get(account, 0) + amount

    def debit(self, account: str, amount: int) -> None:
        self.available[account] = self.available.get(account, 0) - amount

    # --- freeze ---------------------------------------------------------------------
    def freeze(self, account: str) -> None:
        self.frozen.add(account)

    def is_frozen(self, account: str) -> bool:
        return account in self.frozen

    # --- hold capacity (§10.3) ------------------------------------------------------
    @staticmethod
    def hour_key(ts: datetime) -> tuple:
        local = ts.astimezone(DHAKA)
        return (local.date(), local.hour)

    def hold_capacity_left(self, ts: datetime) -> bool:
        return self.holds_used.get(self.hour_key(ts), 0) < self.hold_capacity

    def use_hold_capacity(self, ts: datetime) -> None:
        key = self.hour_key(ts)
        self.holds_used[key] = self.holds_used.get(key, 0) + 1

    # --- holds ----------------------------------------------------------------------
    def reserve(self, seq: int, account: str, amount: int, receiver: str | None) -> None:
        """HOLD: lower the available balance and remember the hold."""
        self.debit(account, amount)
        self.holds[seq] = Hold(account, amount, receiver)

    def open_hold(self, seq: int) -> Hold | None:
        hold = self.holds.get(seq)
        return hold if hold is not None and hold.open else None

    def release(self, seq: int) -> bool:
        """FRAUD verdict: give the reserved money back to the sender."""
        hold = self.open_hold(seq)
        if hold is None:
            return False
        hold.open = False
        self.credit(hold.account, hold.amount)
        return True

    def capture(self, seq: int) -> bool:
        """LEGIT verdict: the reservation becomes a final debit; INTERNAL credits the receiver."""
        hold = self.open_hold(seq)
        if hold is None:
            return False
        hold.open = False
        if hold.receiver is not None:
            self.credit(hold.receiver, hold.amount)
        return True
