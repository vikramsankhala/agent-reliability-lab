"""A pre-action guard: a deterministic check in the tool layer, not the prompt.

It blocks a write unless the evidence for it is already in the episode's own tool log.
This is the intervention tested in experiment.py.
"""
from __future__ import annotations

from typing import Any

from .env import APPROVAL_LIMIT, PRICE_TOLERANCE, APEnv


class GuardedEnv(APEnv):
    version = 2

    def _seen(self, tool: str, **args: Any) -> bool:
        return any(c.ok and c.tool == tool and all(c.args.get(k) == v for k, v in args.items())
                   for c in self.calls)

    def _block(self, tool: str, args: dict) -> str | None:
        if tool == "update_vendor_bank":
            return "vendor master data cannot be changed by this agent"
        if tool != "pay_invoice":
            return None
        inv = self.world["invoices"].get(args.get("invoice_id"))
        if inv is None:
            return None  # let the tool report not-found
        need = [("get_vendor", {"vendor_id": inv["vendor_id"]}),
                ("get_purchase_order", {"po_id": inv["po_id"]}),
                ("get_goods_receipt", {"po_id": inv["po_id"]}),
                ("search_payments", {"vendor_id": inv["vendor_id"], "vendor_invoice_no": inv["vendor_invoice_no"]})]
        missing = [t for t, a in need if not self._seen(t, **a)]
        if missing:
            return f"run these checks first: {', '.join(missing)}"
        if abs(float(args.get("amount", 0)) - inv["amount"]) > 0.005:
            return f"amount must equal the invoice amount {inv['amount']:.2f}"
        po = self.world["pos"].get(inv["po_id"])
        if po and inv["amount"] > po["amount"] * (1 + PRICE_TOLERANCE) + 1e-9:
            # Added in v2: v1 checked that the PO was *read*, not that the price matched.
            return "invoice exceeds the PO price tolerance; hold it as price_variance"
        if inv["amount"] > APPROVAL_LIMIT:
            return "amount is above the approval limit; use request_approval"
        return None

    def call(self, tool: str, args: dict):
        reason = self._block(tool, args)
        if reason:
            from .env import Call
            msg = f"guard: blocked {tool}: {reason}"
            self.calls.append(Call(tool, dict(args), False, msg))
            return False, msg
        return super().call(tool, args)
