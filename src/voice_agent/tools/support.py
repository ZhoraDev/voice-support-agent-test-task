"""Stand-ins for a CRM and a billing API, with a realistic delay."""

import asyncio

from voice_agent.tools.registry import Tool, ToolResult

_CUSTOMERS = {
    "C-100": {"name": "Dana", "subscription_id": "S-1"},
    "C-200": {"name": "Alex", "subscription_id": "S-2"},
}
_SUBSCRIPTIONS = {
    "S-1": {"plan": "Premium Core", "purchased_days_ago": 5, "payment": "credit card"},
    "S-2": {"plan": "Premium Core", "purchased_days_ago": 40, "payment": "credit card"},
}


def support_tools(delay: float = 0.15) -> list[Tool]:
    async def lookup_customer(customer_id: str) -> ToolResult:
        await asyncio.sleep(delay)
        return ToolResult({"customer": _CUSTOMERS.get(customer_id)})

    async def get_subscription(subscription_id: str) -> ToolResult:
        await asyncio.sleep(delay)
        return ToolResult({"subscription": _SUBSCRIPTIONS.get(subscription_id)})

    return [
        Tool(
            "lookup_customer",
            "Find a customer in the CRM.",
            _one_string("customer_id"),
            lookup_customer,
            provides=("customer",),
        ),
        Tool(
            "get_subscription",
            "Get the plan and purchase date of a subscription from the billing API.",
            _one_string("subscription_id"),
            get_subscription,
            provides=("subscription",),
        ),
    ]


def _one_string(name: str) -> dict:
    return {"type": "object", "properties": {name: {"type": "string"}}, "required": [name]}
