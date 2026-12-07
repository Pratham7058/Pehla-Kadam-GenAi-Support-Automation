
import json
import re
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from token_usage import save_token_usage

load_dotenv()
client = Groq()

MODEL = "openai/gpt-oss-120b"

SELECTED_IDS = [
    "M010", "M012", "M005", "M006", "M061",
    "M001", "M002", "M004", "M097", "M024"
]

STOP_REPLY = (
    "You have been unsubscribed and will no longer receive messages."
)

SCHEMA = {
    "type": "object",
    "properties": {
        "replies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string"},
                    "intent": {
                        "type": "string",
                        "enum": [
                            "payment_failed",
                            "refund_request",
                            "certificate_not_received",
                            "login_issue",
                            "course_access",
                            "price_question",
                            "job_guarantee_question",
                            "stop_messages"
                        ]
                    },
                    "facts": {
                        "type": "object",
                        "properties": {
                            "purchase_days_ago": {
                                "anyOf": [
                                    {"type": "integer"},
                                    {"type": "null"}
                                ]
                            },
                            "completion_percentage": {
                                "anyOf": [
                                    {"type": "number"},
                                    {"type": "null"}
                                ]
                            },
                            "payment_debited": {
                                "anyOf": [
                                    {"type": "boolean"},
                                    {"type": "null"}
                                ]
                            },
                            "upi_transaction_id": {
                                "anyOf": [
                                    {"type": "string"},
                                    {"type": "null"}
                                ]
                            },
                            "course_name": {
                                "anyOf": [
                                    {"type": "string"},
                                    {"type": "null"}
                                ]
                            },
                            "payment_confirmation_provided": {
                                "type": "boolean"
                            }
                        },
                        "required": [
                            "purchase_days_ago",
                            "completion_percentage",
                            "payment_debited",
                            "upi_transaction_id",
                            "course_name",
                            "payment_confirmation_provided"
                        ],
                        "additionalProperties": False
                    },
                    "draft_reply": {"type": "string"}
                },
                "required": [
                    "message_id",
                    "intent",
                    "facts",
                    "draft_reply"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["replies"],
    "additionalProperties": False
}


def get_missing_information(intent, facts):
    missing = []

    if intent == "refund_request":
        if facts["purchase_days_ago"] is None:
            missing.append("purchase_date")

        if facts["completion_percentage"] is None:
            missing.append("completion_percentage")

    elif intent == "payment_failed":
        if facts["payment_debited"] is None:
            missing.append("payment_debited_status")

        elif (
            facts["payment_debited"]
            and not facts["upi_transaction_id"]
        ):
            missing.append("upi_transaction_id")

    elif intent == "course_access":
        if not facts["course_name"]:
            missing.append("course_name")

        if not facts["payment_confirmation_provided"]:
            missing.append("payment_confirmation")

    return missing


def validate_replies(selected, replies):

    if set(replies["message_id"]) != set(SELECTED_IDS):
        raise ValueError("Missing or unexpected reply IDs.")

    if replies["message_id"].duplicated().any():
        raise ValueError("Duplicate reply IDs.")

    merged = selected.merge(
        replies,
        on="message_id",
        suffixes=("_input", "_output"),
        validate="one_to_one"
    )

    for row in merged.itertuples():

        reply = row.draft_reply
        lower_reply = reply.lower()
        facts = row.facts
        intent = row.intent_input

        if row.intent_output != intent:
            raise ValueError(
                f"Intent mismatch for {row.message_id}"
            )

        if not reply.strip():
            raise ValueError(
                f"Empty reply: {row.message_id}"
            )

        if len(reply.split()) >= 60:
            raise ValueError(
                f"Reply exceeds 60 words: {row.message_id}"
            )

        # STOP must always be deterministic
        if intent == "stop_messages":
            if reply != STOP_REPLY:
                raise ValueError("Invalid STOP response.")

        # Refund policy validation
        if intent == "refund_request":

            days = facts["purchase_days_ago"]
            watched = facts["completion_percentage"]

            purchase_ineligible = days is not None and days > 7
            viewing_ineligible = (
                watched is not None and watched >= 30
            )

            asks_purchase_date = bool(re.search(
                r"purchase date|date of purchase|kab purchase|"
                r"purchase kab|kharidne ki date",
                lower_reply
            ))

            asks_completion = bool(re.search(
                r"kitna.*(course|content)|completion percentage|"
                r"kitne percent|how much.*(watched|course)|"
                r"watch.*percentage",
                lower_reply
            ))

            if days is not None and asks_purchase_date:
                raise ValueError(
                    f"{row.message_id}: Asking for known purchase date."
                )

            if watched is not None and asks_completion:
                raise ValueError(
                    f"{row.message_id}: Asking for known completion."
                )

            # If either condition fails, offer a course switch.
            if purchase_ineligible or viewing_ineligible:
                if not re.search(
                    r"switch|change course|another course|"
                    r"course change|dusre course",
                    lower_reply
                ):
                    raise ValueError(
                        f"{row.message_id}: Ineligible refund "
                        "must offer a course switch."
                    )

            # Both conditions known and satisfied
            elif days is not None and watched is not None:
                if asks_purchase_date or asks_completion:
                    raise ValueError(
                        f"{row.message_id}: Asking for unnecessary "
                        "refund information."
                    )

        # Payment policy validation
        if intent == "payment_failed":

            if facts["payment_debited"] is True:

                # Normalize different dash characters
                normalized_reply = lower_reply.translate(
                    str.maketrans({
                        "\u2010": "-",
                        "\u2011": "-",
                        "\u2012": "-",
                        "\u2013": "-",
                        "\u2014": "-",
                        "\u2212": "-"
                    })
                )

                timeline_found = re.search(
                    r"(?:5\s*-\s*7|5\s+to\s+7|five\s+to\s+seven)\s+working\s+days",
                    normalized_reply
                )

                if not timeline_found:
                    raise ValueError(
                        f"{row.message_id}: Missing 5-7 working days timeline."
                    )

                if "working day" not in lower_reply:
                    raise ValueError(
                        f"{row.message_id}: Missing working days."
                    )

                if not facts["upi_transaction_id"]:
                    if "upi transaction id" not in lower_reply:
                        raise ValueError(
                            f"{row.message_id}: Must ask for UPI "
                            "transaction ID."
                        )

        # No job/placement guarantees
        if intent == "job_guarantee_question":
            if re.search(
                r"guaranteed job|guaranteed placement|"
                r"100% placement|job is guaranteed",
                lower_reply
            ):
                raise ValueError(
                    f"{row.message_id}: Unsupported job guarantee."
                )

    return merged


def generate_replies():

    messages = pd.read_csv("support_messages_200.csv")
    classified = pd.read_csv("classified_preview.csv")

    with open("reply_policy.txt", encoding="utf-8") as file:
        policy = file.read()

    data = messages.merge(
        classified[["message_id", "intent"]],
        on="message_id",
        validate="one_to_one"
    )

    selected = data[
        data["message_id"].isin(SELECTED_IDS)
    ].copy()

    if len(selected) != len(SELECTED_IDS):
        raise ValueError("Some selected messages are missing.")

    payload = selected[
        ["message_id", "received_at", "message", "intent"]
    ].to_dict(orient="records")

    prompt = f"""
You are a professional WhatsApp customer support agent.

COMPANY POLICY:
{policy}

TASK:
For every customer message, return:
1. Its original message_id.
2. Its intent.
3. Facts extracted from the message.
4. A suitable draft reply.

FACT EXTRACTION RULES:
- Extract only facts explicitly supported by the message.
- Use null when a fact is unknown.
- Never guess purchase dates or completion percentages.
- Convert relative dates like "yesterday" or "3 days ago"
  into purchase_days_ago when unambiguous.
- Use the received_at field as the reference date.
- completion_percentage must be between 0 and 100.
- payment_debited is true only when the customer says money
  was deducted/debited, false only when explicitly denied,
  otherwise null.
- Extract the exact UPI transaction ID if provided.
- payment_confirmation_provided MUST always be a boolean.
- Return true if the customer explicitly mentions payment
  confirmation or receipt.
- Otherwise return false.
- NEVER return null for this field.
- Do not invent a course name.

REPLY RULES:
1. Follow company policy exactly.
2. Keep replies below 60 words.
3. Use Hinglish if the customer writes in Hinglish.
4. Be polite, clear and natural. No emojis.
5. Do not invent procedures, troubleshooting steps or promises.
6. Never ask for information already present in the message.
7. Refund eligibility requires BOTH:
   purchase within 7 days AND less than 30% watched.
8. If refund information is missing, ask only for missing facts.
9. If either refund condition fails, offer a course switch.
10. If both refund conditions are satisfied, explain that
    the stated eligibility conditions are met. Do not invent
    a refund processing procedure.
11. For payment_failed with money debited, mention expected
    auto-reversal within 5-7 working days and ask for the
    UPI transaction ID if it was not provided.
12. Never promise jobs, placements or internships.
13. For stop_messages, use the exact one-line response:
    {STOP_REPLY}
14. Answer only what the customer asked. Avoid unrelated details.
15. Never suggest network checks, app restarts, clearing cache,
    reinstalling apps, or other troubleshooting unless explicitly
    permitted by company policy.

16. For certificate_not_received, say the certificate is
    issued within 24 hours after passing the final test.
    Never invent email or delivery procedures.

17. For course_access, request payment confirmation to check
    access. Do not speculate about the reason for the issue.

18. For payment_failed, describe auto-reversal as expected
    within 5-7 working days, not guaranteed.

19. Answer only the specific question asked.
    Do not add unrelated product information.

CUSTOMER MESSAGES:
{json.dumps(payload, ensure_ascii=False)}
"""

    response = client.chat.completions.create(
        model=MODEL,
        messages=[{"role": "user", "content": prompt}],
        response_format={
            "type": "json_schema",
            "json_schema": {
                "name": "structured_support_replies",
                "strict": True,
                "schema": SCHEMA
            }
        },
        reasoning_effort="low",
        max_completion_tokens=5000
    )
    save_token_usage(response, "reply_generation")

    result = json.loads(
        response.choices[0].message.content
    )

    replies = pd.DataFrame(result["replies"])

    # Deterministic STOP override
    stop_mask = replies["intent"] == "stop_messages"
    replies.loc[stop_mask, "draft_reply"] = STOP_REPLY

    # Derive missing information in Python
    replies["missing_information"] = replies.apply(
        lambda row: get_missing_information(
            row["intent"],
            row["facts"]
        ),
        axis=1
    )

    validated = validate_replies(selected, replies)

    # Save structured output for debugging and audit
    structured = replies.copy()
    structured["facts"] = structured["facts"].apply(
        lambda x: json.dumps(x, ensure_ascii=False)
    )
    structured["missing_information"] = (
        structured["missing_information"].apply(
            lambda x: ", ".join(x)
        )
    )

    structured.to_csv(
        "draft_replies_structured.csv",
        index=False
    )

    # Keep the assignment output simple
    final_output = replies[
        ["message_id", "intent", "draft_reply"]
    ]

    final_output.to_csv(
        "draft_replies.csv",
        index=False
    )

    print("\nStructured extraction:")
    print(
        replies[
            ["message_id", "intent", "facts",
             "missing_information"]
        ].to_string(index=False)
    )

    print("\nGenerated replies:")
    print(final_output.to_string(index=False))

    print("\nValidation: PASSED")
    print("Saved: draft_replies.csv")
    print("Saved: draft_replies_structured.csv")
    print("Input tokens:", response.usage.prompt_tokens)
    print("Output tokens:", response.usage.completion_tokens)


if __name__ == "__main__":
    generate_replies()
