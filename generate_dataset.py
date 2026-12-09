"""Regenerate the project's synthetic, non-customer support-ticket examples."""
from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parent
RNG = random.Random(2026)

ISSUES = {
    "Billing": [
        "I was charged twice for my monthly subscription",
        "My invoice has the wrong tax amount",
        "Please explain an unexpected renewal charge",
        "My refund has not appeared on the card statement",
        "The payment failed but money was deducted",
        "I need to update the billing address on an invoice",
        "The discount code was not applied to checkout",
        "I cannot download the receipt for last month's payment",
    ],
    "Technical Issue": [
        "The dashboard shows a blank screen after I sign in",
        "The mobile app crashes whenever I upload a document",
        "Reports are loading very slowly this morning",
        "The export button returns an error instead of a file",
        "Notifications stopped arriving after the latest update",
        "I see a server error when saving my settings",
        "The integration is not syncing new records",
        "A page freezes when I open the analytics tab",
    ],
    "Account Access": [
        "I cannot sign in even after resetting my password",
        "My account is locked and the verification code never arrives",
        "Please help me change the email address on my profile",
        "Two factor authentication is rejecting my valid code",
        "I lost access to the phone used for account verification",
        "The password reset link says it has expired",
        "My new team member cannot accept the account invitation",
        "I need to recover access to my suspended account",
    ],
    "General Inquiry": [
        "Where can I find the setup guide for new users",
        "Does this plan include team collaboration features",
        "What are the supported file formats for uploads",
        "I would like information about your service plans",
        "Can you tell me how long onboarding usually takes",
        "Is there a way to export a monthly activity summary",
        "Where can I read the latest product documentation",
        "I have a question about the account usage limits",
    ],
}

URGENCY = {
    "High": [
        "This is blocking our entire team and needs urgent attention.",
        "We cannot serve customers until this is fixed; please escalate immediately.",
        "This is a critical outage affecting today's operations.",
        "Please treat this as a high priority because work has stopped.",
    ],
    "Medium": [
        "This is affecting my normal workflow; please investigate soon.",
        "Could you look into this during the next business day?",
        "It is not an outage, but I need help to continue my work.",
        "Please follow up when an agent is available today.",
    ],
    "Low": [
        "There is no immediate impact; please respond whenever convenient.",
        "This is a minor request and can wait until your team has time.",
        "No rush, I am just checking for a later update.",
        "Please add this to the normal queue; service is not blocked.",
    ],
}

OPENERS = ["Hello,", "Hi support,", "Good morning,", "", "Could you help?", "Please assist:"]
CLOSERS = ["Thank you.", "Thanks for your help.", "Please advise.", "", "I appreciate it."]


def main() -> None:
    rows = []
    for category, issues in ISSUES.items():
        for priority, urgency_notes in URGENCY.items():
            for i in range(24):
                issue = issues[i % len(issues)]
                urgency = urgency_notes[(i // len(issues)) % len(urgency_notes)]
                opener = OPENERS[i % len(OPENERS)]
                closer = CLOSERS[(i // 2) % len(CLOSERS)]
                details = [
                    f"Reference case REF-{category[:2].upper()}-{i + 1:03d}.",
                    "I have already tried again in a different browser.",
                    "The problem started after my last account update.",
                    "I can provide a screenshot if that would help.",
                    "This concerns my business workspace.",
                    "Please let me know what information you need.",
                ]
                # Deterministic, varied wording. The case ID is synthetic too.
                sentence = " ".join(x for x in [opener, issue + ".", urgency,
                                                  details[(i + len(category)) % len(details)], closer] if x)
                rows.append({"ticket_text": sentence, "category": category, "priority": priority})
    RNG.shuffle(rows)
    out = ROOT / "data" / "tickets.csv"
    out.parent.mkdir(exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"Wrote {len(rows)} synthetic examples to {out}")


if __name__ == "__main__":
    main()
