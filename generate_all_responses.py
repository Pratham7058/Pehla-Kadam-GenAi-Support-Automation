
import json
import os
import time
import random

import pandas as pd
from groq import Groq
from dotenv import load_dotenv


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

load_dotenv()

MODEL = "openai/gpt-oss-120b"

INPUT_FILE = "support_messages_200.csv"
CLASSIFIED_FILE = "classified_preview.csv"
POLICY_FILE = "reply_policy.txt"

PROGRESS_FILE = "all_responses_progress.csv"
OUTPUT_FILE = "all_200_responses.csv"

BATCH_SIZE = 5
MAX_RETRIES = 6

client = Groq(api_key=os.getenv("GROQ_API_KEY"))

if not os.getenv("GROQ_API_KEY"):
    raise ValueError("GROQ_API_KEY not found. Check your .env file.")


# --------------------------------------------------
# JSON RESPONSE STRUCTURE
# --------------------------------------------------

SCHEMA = {
    "type": "object",
    "properties": {
        "replies": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string"},
                    "draft_reply": {"type": "string"},
                    "facts": {
                        "type": "object",
                        "properties": {
                            "purchase_days_ago": {
                                "type": ["integer", "null"]
                            },
                            "completion_percentage": {
                                "type": ["number", "null"]
                            },
                            "payment_debited": {
                                "type": ["boolean", "null"]
                            },
                            "upi_transaction_id": {
                                "type": ["string", "null"]
                            },
                            "course_name": {
                                "type": ["string", "null"]
                            },
                            "payment_confirmation_provided": {
                                "type": ["boolean", "null"]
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
                    }
                },
                "required": [
                    "message_id",
                    "draft_reply",
                    "facts"
                ],
                "additionalProperties": False
            }
        }
    },
    "required": ["replies"],
    "additionalProperties": False
}


# --------------------------------------------------
# PROMPT CREATION
# --------------------------------------------------

def build_prompt(batch, policy):

    messages_text = ""

    for _, row in batch.iterrows():
        messages_text += (
            f"\nMessage ID: {row['message_id']}\n"
            f"Intent: {row['intent']}\n"
            f"Customer Message: {row['message']}\n"
        )

    prompt = f"""
You are a customer support assistant for Pehla Kadam.

Your task is to generate one accurate, policy-compliant reply
for every customer message provided below.

COMPANY POLICY:
{policy}

INSTRUCTIONS:

1. Follow the company policy strictly.
2. Do not invent company policies, prices, timelines or commitments.
3. Keep every reply below 60 words.
4. Use Hinglish when the customer writes in Hinglish.
5. Use polite, simple and professional language.
6. Do not use emojis.
7. Do not combine different customers' messages.
8. Return exactly one reply for every message ID.
9. Preserve the original message IDs exactly.
10. If required information is missing, ask the customer for it.
11. Never claim that an action has been completed unless the
    customer message or policy supports that claim.

FACT EXTRACTION:

For each message, extract the following facts when available:

- purchase_days_ago
- completion_percentage
- payment_debited
- upi_transaction_id
- course_name
- payment_confirmation_provided

If a fact is not available, return null.
Do not guess missing values.

IMPORTANT POLICY RULES:

- Payment failure:
  If money was debited, mention the 5–7 working day
  auto-reversal timeline and ask for the UPI transaction ID
  if it has not been provided.
  Never promise an instant refund.

- Refund:
  Full refund is available within 7 days of purchase
  if less than 30% of the course has been watched.
  Otherwise, a refund is not available; offer a course switch.
  If purchase date or completion percentage is missing,
  ask for the missing information instead of deciding eligibility.

- Certificate:
  Certificate is issued within 24 hours after passing
  the final test.
  Name corrections take 48 hours.

- Job guarantee:
  Never promise a job, placement or internship.
  Explain the skills, certificate and practice provided.

- Pricing:
  Regular course price is Rs 249.
  Data Analytics Pro costs Rs 1,499.
  No discount codes are available.
  EMI is unavailable.

- STOP messages:
  Reply with one short line confirming unsubscribed.
  Do not add anything else.

CUSTOMER MESSAGES:
{messages_text}

Return valid JSON in the required structure.
"""
    return prompt


# --------------------------------------------------
# GROQ API CALL WITH RETRIES
# --------------------------------------------------

def call_groq_with_retry(prompt):

    for attempt in range(MAX_RETRIES):

        try:
            response = client.chat.completions.create(
                model=MODEL,
                messages=[
                    {
                        "role": "user",
                        "content": prompt
                    }
                ],
                response_format={
                    "type": "json_schema",
                    "json_schema": {
                        "name": "support_replies",
                        "strict": True,
                        "schema": SCHEMA
                    }
                },
                reasoning_effort="low",
                max_completion_tokens=5000
            )

            return response

        except Exception as error:

            status_code = getattr(error, "status_code", None)

            if status_code == 429:

                if attempt == MAX_RETRIES - 1:
                    raise

                retry_after = None

                response_obj = getattr(error, "response", None)

                if response_obj is not None:
                    retry_after = response_obj.headers.get(
                        "retry-after"
                    )

                if retry_after:
                    wait_time = float(retry_after)
                else:
                    wait_time = min(
                        60,
                        10 * (2 ** attempt)
                    )

                wait_time += random.uniform(0, 2)

                print(
                    f"Rate limit reached. "
                    f"Retrying in {wait_time:.1f} seconds..."
                )

                time.sleep(wait_time)

            else:
                raise

    raise RuntimeError("Groq API retries exhausted.")


# --------------------------------------------------
# GENERATE REPLIES FOR ONE BATCH
# --------------------------------------------------

def generate_batch(batch, policy):

    prompt = build_prompt(batch, policy)

    response = call_groq_with_retry(prompt)

    # Print token usage for this successful API call
    if response.usage:
        print(
            "Tokens used - "
            f"Input: {response.usage.prompt_tokens}, "
            f"Output: {response.usage.completion_tokens}"
        )

    result = json.loads(
        response.choices[0].message.content
    )

    replies = pd.DataFrame(result["replies"])

    expected_ids = set(batch["message_id"].astype(str))
    returned_ids = set(replies["message_id"].astype(str))

    # Validate IDs
    if expected_ids != returned_ids:
        raise ValueError(
            "Message ID mismatch. "
            f"Expected: {expected_ids}, "
            f"Received: {returned_ids}"
        )

    if replies["message_id"].duplicated().any():
        raise ValueError("Duplicate message IDs returned.")

    if replies["draft_reply"].isna().any():
        raise ValueError("Empty replies returned.")

    replies["draft_reply"] = (
        replies["draft_reply"].astype(str).str.strip()
    )

    if (replies["draft_reply"] == "").any():
        raise ValueError("Blank replies returned.")

    # Enforce the STOP policy deterministically
    stop_ids = set(
        batch.loc[
            batch["intent"] == "stop_messages",
            "message_id"
        ].astype(str)
    )

    stop_mask = replies["message_id"].astype(str).isin(stop_ids)

    replies.loc[
        stop_mask, "draft_reply"
    ] = "You have been unsubscribed successfully."

    # Validate reply length
    for _, row in replies.iterrows():
        word_count = len(row["draft_reply"].split())

        if word_count >= 60:
            raise ValueError(
                f"Reply for {row['message_id']} has "
                f"{word_count} words. Expected fewer than 60."
            )

    return replies[["message_id", "draft_reply"]]


# --------------------------------------------------
# LOAD OR CREATE CHECKPOINT
# --------------------------------------------------

def load_progress():

    columns = [
        "message_id",
        "message",
        "intent",
        "reply"
    ]

    if not os.path.exists(PROGRESS_FILE):
        return pd.DataFrame(columns=columns)

    progress = pd.read_csv(
        PROGRESS_FILE,
        dtype={"message_id": str}
    )

    # Keep only the required columns
    progress = progress[columns]

    # Avoid duplicate IDs in an existing checkpoint
    progress = progress.drop_duplicates(
        subset=["message_id"],
        keep="last"
    )

    return progress


# --------------------------------------------------
# MAIN FUNCTION
# --------------------------------------------------

def main():

    print("\nLoading input files...")

    messages = pd.read_csv(
        INPUT_FILE,
        dtype={"message_id": str}
    )

    classified = pd.read_csv(
        CLASSIFIED_FILE,
        dtype={"message_id": str}
    )

    with open(
        POLICY_FILE,
        "r",
        encoding="utf-8"
    ) as file:
        policy = file.read()

    # Merge original messages with classified intents
    data = messages[
        ["message_id", "message"]
    ].merge(
        classified[
            ["message_id", "intent"]
        ],
        on="message_id",
        how="inner",
        validate="one_to_one"
    )

    if len(data) != 200:
        raise ValueError(
            f"Expected 200 messages, found {len(data)}."
        )

    if data["message_id"].duplicated().any():
        raise ValueError("Duplicate message IDs in input.")

    if data["intent"].isna().any():
        raise ValueError("Some messages have no intent.")

    print("Total messages:", len(data))

    # Load previous successful batches
    progress = load_progress()

    completed_ids = set(
        progress["message_id"].astype(str)
    )

    remaining = data[
        ~data["message_id"].isin(completed_ids)
    ].copy()

    print("Already completed:", len(completed_ids))
    print("Remaining:", len(remaining))

    # Generate only the remaining replies
    for start in range(0, len(remaining), BATCH_SIZE):

        batch = remaining.iloc[
            start:start + BATCH_SIZE
        ].copy()

        print(
            f"\nGenerating batch "
            f"{start + 1}–{start + len(batch)} "
            f"of {len(remaining)} remaining messages"
        )

        replies = generate_batch(batch, policy)

        # Combine message, intent and generated reply
        new_rows = batch[
            ["message_id", "message", "intent"]
        ].merge(
            replies,
            on="message_id",
            how="inner",
            validate="one_to_one"
        )

        # Save checkpoint immediately after success
        progress = pd.concat(
            [progress, new_rows],
            ignore_index=True
        )

        progress = progress.drop_duplicates(
            subset=["message_id"],
            keep="last"
        )

        progress.to_csv(
            PROGRESS_FILE,
            index=False
        )

        print(
            f"Checkpoint saved: "
            f"{len(progress)} / 200"
        )

        # Small pause between successful batches
        time.sleep(2)

    # Final validation
    if len(progress) != 200:
        raise ValueError(
            f"Expected 200 replies, found {len(progress)}."
        )

    if progress["message_id"].duplicated().any():
        raise ValueError("Duplicate IDs in final replies.")

    if progress["reply"].isna().any():
        raise ValueError("Some replies are missing.")

    # Restore original input order
    final = data[
        ["message_id", "message", "intent"]
    ].merge(
        progress[
            ["message_id", "reply"]
        ],
        on="message_id",
        how="left",
        validate="one_to_one"
    )

    if final["reply"].isna().any():
        raise ValueError(
            "Some messages are missing generated replies."
        )

    final.to_csv(
        OUTPUT_FILE,
        index=False
    )

    print("\n================================")
    print("All 200 replies generated!")
    print("Saved:", OUTPUT_FILE)
    print("Checkpoint:", PROGRESS_FILE)
    print("================================")


if __name__ == "__main__":
    main()
