"""Stripe integration — card-funded wallet top-ups with automatic tax (Stripe Tax).

Mintty's wallet is normally funded over Lightning (see l402.py). This module adds
a card on-ramp: the user pays in USD via Stripe Checkout, Stripe Tax calculates
any tax owed based on their billing address, and once the payment succeeds the
webhook credits the same demo balance that Lightning top-ups use.
"""

import stripe

from backend.config import (
    BASE_URL,
    DEMO_MODE,
    SATS_PER_USD,
    STRIPE_SECRET_KEY,
    STRIPE_WEBHOOK_SECRET,
)
from backend.db import (
    credit_demo_funded_sats,
    get_stripe_subscription,
    record_stripe_subscription,
    record_stripe_subscription_credit,
    record_stripe_topup,
    set_stripe_subscription_status,
)

stripe.api_key = STRIPE_SECRET_KEY

SUBSCRIPTION_INTERVALS = ("week", "month")


class StripeError(Exception):
    pass


def usd_to_sats(amount_usd: float) -> int:
    return round(amount_usd * SATS_PER_USD)


async def create_topup_checkout_session(amount_usd: float) -> dict:
    """Create a Stripe Checkout Session to top up the wallet with a card.

    automatic_tax is enabled so Stripe Tax calculates any tax owed from the
    billing address collected at checkout.
    """
    if not STRIPE_SECRET_KEY:
        raise StripeError("Stripe is not configured — set STRIPE_SECRET_KEY")
    if amount_usd <= 0:
        raise StripeError("amount_usd must be positive")

    sats = usd_to_sats(amount_usd)
    cents = round(amount_usd * 100)

    try:
        session = stripe.checkout.Session.create(
            mode="payment",
            line_items=[
                {
                    "price_data": {
                        "currency": "usd",
                        "product_data": {"name": f"Mintty wallet top-up — {sats:,} sats"},
                        "unit_amount": cents,
                    },
                    "quantity": 1,
                }
            ],
            automatic_tax={"enabled": True},
            billing_address_collection="required",
            success_url=f"{BASE_URL}/?funded=1&session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{BASE_URL}/?funded=0",
            metadata={"sats": str(sats)},
        )
    except stripe.error.StripeError as e:
        raise StripeError(str(e)) from e

    return {"url": session.url, "session_id": session.id}


async def create_subscription_checkout_session(amount_usd: float, interval: str) -> dict:
    """Create a Stripe Checkout Session for a recurring card top-up.

    Each successful billing cycle (invoice.paid) credits sats_per_cycle to the
    demo wallet — see handle_webhook_event. Metadata on the Checkout Session is
    copied onto the resulting Subscription object, so it's still readable there.
    """
    if not STRIPE_SECRET_KEY:
        raise StripeError("Stripe is not configured — set STRIPE_SECRET_KEY")
    if amount_usd <= 0:
        raise StripeError("amount_usd must be positive")
    if interval not in SUBSCRIPTION_INTERVALS:
        raise StripeError(f"interval must be one of {SUBSCRIPTION_INTERVALS}")

    sats = usd_to_sats(amount_usd)
    cents = round(amount_usd * 100)

    try:
        session = stripe.checkout.Session.create(
            mode="subscription",
            line_items=[
                {
                    "price_data": {
                        "currency": "usd",
                        "product_data": {
                            "name": f"Mintty recurring top-up — {sats:,} sats / {interval}"
                        },
                        "unit_amount": cents,
                        "recurring": {"interval": interval},
                    },
                    "quantity": 1,
                }
            ],
            automatic_tax={"enabled": True},
            billing_address_collection="required",
            success_url=f"{BASE_URL}/?funded=1&session_id={{CHECKOUT_SESSION_ID}}",
            cancel_url=f"{BASE_URL}/?funded=0",
            subscription_data={"metadata": {"sats_per_cycle": str(sats), "interval": interval}},
            metadata={"sats_per_cycle": str(sats), "interval": interval},
        )
    except stripe.error.StripeError as e:
        raise StripeError(str(e)) from e

    return {"url": session.url, "session_id": session.id}


async def cancel_subscription(subscription_id: str) -> None:
    try:
        stripe.Subscription.cancel(subscription_id)
    except stripe.error.StripeError as e:
        raise StripeError(str(e)) from e
    await set_stripe_subscription_status(subscription_id, "canceled")


async def _handle_onetime_checkout_completed(session: dict) -> dict:
    if session.get("payment_status") != "paid":
        return {"handled": False}

    session_id = session["id"]
    sats = int((session.get("metadata") or {}).get("sats") or 0)
    amount_total = session.get("amount_total") or 0
    tax_amount = (session.get("total_details") or {}).get("amount_tax") or 0

    # Claim the session first; only the delivery that inserts the row credits.
    claimed = await record_stripe_topup(
        session_id=session_id,
        amount_usd_cents=amount_total,
        tax_usd_cents=tax_amount,
        sats_credited=sats if DEMO_MODE else 0,
    )
    if not claimed:
        return {"handled": True, "duplicate": True}

    # Demo mode only: Mintty has no live exchange integration, so a card top-up
    # can't yet mint real sats in a real Lightning wallet. It still records the
    # payment for the audit trail either way.
    if sats > 0 and DEMO_MODE:
        await credit_demo_funded_sats(sats)
    return {"handled": True, "sats_credited": sats if DEMO_MODE else 0}


async def _handle_subscription_checkout_completed(session: dict) -> dict:
    subscription_id = session.get("subscription")
    if not subscription_id:
        return {"handled": False}

    metadata = session.get("metadata") or {}
    sats_per_cycle = int(metadata.get("sats_per_cycle") or 0)
    interval = metadata.get("interval") or "month"
    customer_id = session.get("customer") or ""

    if sats_per_cycle <= 0:
        return {"handled": False}

    await record_stripe_subscription(
        subscription_id=subscription_id,
        customer_id=customer_id,
        sats_per_cycle=sats_per_cycle,
        interval=interval,
    )
    return {"handled": True, "subscription_id": subscription_id}


def _invoice_subscription_details(invoice: dict) -> dict:
    """Subscription info on an invoice, for both API shapes.

    API 2025-03-31 (basil) and later moved invoice.subscription to
    invoice.parent.subscription_details.subscription; older versions keep it top-level.
    """
    parent = invoice.get("parent") or {}
    details = parent.get("subscription_details") or {}
    if details.get("subscription"):
        return details
    if invoice.get("subscription"):
        legacy = invoice.get("subscription_details") or {}
        return {"subscription": invoice["subscription"], "metadata": legacy.get("metadata") or {}}
    return {}


def _invoice_tax_cents(invoice: dict) -> int:
    total_taxes = invoice.get("total_taxes")
    if total_taxes is not None:
        return sum(t.get("amount") or 0 for t in total_taxes)
    return invoice.get("tax") or 0


async def _handle_invoice_paid(invoice: dict) -> dict:
    details = _invoice_subscription_details(invoice)
    subscription_id = details.get("subscription")
    if not subscription_id:
        return {"handled": False}
    if not isinstance(subscription_id, str):
        subscription_id = subscription_id.get("id")

    invoice_id = invoice["id"]

    subscription = await get_stripe_subscription(subscription_id)
    if subscription:
        sats_per_cycle = subscription["sats_per_cycle"]
    else:
        # invoice.paid can arrive before checkout.session.completed (Stripe doesn't
        # order events). The invoice carries a snapshot of the subscription's
        # metadata, which create_subscription_checkout_session set.
        metadata = details.get("metadata") or {}
        sats_per_cycle = int(metadata.get("sats_per_cycle") or 0)
        if sats_per_cycle <= 0:
            return {"handled": False}
        await record_stripe_subscription(
            subscription_id=subscription_id,
            customer_id=invoice.get("customer") or "",
            sats_per_cycle=sats_per_cycle,
            interval=metadata.get("interval") or "month",
        )

    # Claim the invoice first; only the delivery that inserts the row credits.
    # (Check-then-credit let concurrent retries of one invoice credit twice.)
    claimed = await record_stripe_subscription_credit(
        invoice_id=invoice_id,
        subscription_id=subscription_id,
        amount_usd_cents=invoice.get("amount_paid") or 0,
        tax_usd_cents=_invoice_tax_cents(invoice),
        sats_credited=sats_per_cycle if DEMO_MODE else 0,
    )
    if not claimed:
        return {"handled": True, "duplicate": True}

    if sats_per_cycle > 0 and DEMO_MODE:
        await credit_demo_funded_sats(sats_per_cycle)
    return {"handled": True, "sats_credited": sats_per_cycle if DEMO_MODE else 0}


async def handle_webhook_event(payload: bytes, sig_header: str) -> dict:
    """Verify a Stripe webhook event and credit the wallet accordingly.

    - checkout.session.completed (mode=payment) -> one-off top-up, credited immediately.
    - checkout.session.completed (mode=subscription) -> just records the subscription's
      sats-per-cycle mapping; the first and all later charges are credited via invoice.paid.
    - invoice.paid -> credits sats_per_cycle for the subscription's every billing cycle.
    - customer.subscription.deleted -> marks the subscription canceled (covers
      cancellations made directly in the Stripe dashboard).

    Idempotent throughout — Stripe retries webhook deliveries, so a session or
    invoice already recorded is skipped rather than double-credited.
    """
    if not STRIPE_WEBHOOK_SECRET:
        raise StripeError("Stripe webhook is not configured — set STRIPE_WEBHOOK_SECRET")

    try:
        event = stripe.Webhook.construct_event(payload, sig_header, STRIPE_WEBHOOK_SECRET)
    except (ValueError, stripe.error.SignatureVerificationError) as e:
        raise StripeError(f"Invalid webhook payload: {e}") from e

    event_type = event["type"]
    # event["data"]["object"] is a StripeObject, not a plain dict — .to_dict()
    # first so the .get() calls below work.
    obj = event["data"]["object"].to_dict()

    if event_type == "checkout.session.completed":
        if obj.get("mode") == "subscription":
            return await _handle_subscription_checkout_completed(obj)
        return await _handle_onetime_checkout_completed(obj)

    if event_type == "invoice.paid":
        return await _handle_invoice_paid(obj)

    if event_type == "customer.subscription.deleted":
        await set_stripe_subscription_status(obj["id"], "canceled")
        return {"handled": True}

    return {"handled": False}
