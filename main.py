
import json
import pandas as pd
from groq import Groq
from dotenv import load_dotenv
from token_usage import save_token_usage

load_dotenv()
client = Groq()

MODEL = "openai/gpt-oss-120b"

INTENTS = [
    "payment_failed",
    "refund_request",
    "certificate_not_received",
    "login_issue",
    "course_access",
    "price_question",
    "job_guarantee_question",
    "stop_messages",
]

SCHEMA = {
    "type": "object",
    "properties": {
        "classifications": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {
                    "message_id": {"type": "string"},
                    "intent": {"type": "string", "enum": INTENTS},
                    "reason": {"type": "string"}
                },
                "required": ["message_id", "intent", "reason"],
                "additionalProperties": False
            }
        }
    },
    "required": ["classifications"],
    "additionalProperties": False
}

SYSTEM_PROMPT = """
You are a customer-support intent classifier for Pehla Kadam.

Classify every message into exactly one of the eight allowed intents.

Rules:
- stop_messages: requests to stop, unsubscribe, or remove a number.
- payment_failed: failed/pending payment or money deducted without access.
- refund_request: asks to cancel, return money, or get a refund.
- certificate_not_received: certificate missing or certificate download issue.
- login_issue: OTP, password, user-not-found, or login/logout problems.
- course_access: purchased course, locked module, videos, or lesson problems.
- price_question: price, discount, or EMI questions.
- job_guarantee_question: asks about jobs, placements, or internships.

Distinguish payment problems from course access problems:
If payment is pending, failed, or money was deducted without access,
use payment_failed. If payment is already successful but a module,
video, or course feature does not work, use course_access.

If the user asks to stop messages, prioritize stop_messages.

Do not invent new categories. Return one classification per input message.
The reason should briefly explain the classification.

Output must be a valid JSON object only.
Do not use Markdown code fences.
Follow this exact structure:
{
  "classifications": [
    {
      "message_id": "M001",
      "intent": "price_question",
      "reason": "Brief explanation"
    }
  ]
}
Include every input message exactly once.
Use only the eight allowed intent labels.
"""

def classify_batch(batch):
    messages = [
        {"message_id": row.message_id, "message": row.message}
        for row in batch.itertuples(index=False)
    ]

    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(messages, ensure_ascii=False)}
        ],
        response_format={"type": "json_object"},
        reasoning_format="hidden",
        reasoning_effort="low",
        max_completion_tokens=4000
    )

    save_token_usage(response, "classification")

    result = json.loads(response.choices[0].message.content)
    classifications = result["classifications"]

    expected_ids = {m["message_id"] for m in messages}
    returned_ids = [item["message_id"] for item in classifications]

    if len(returned_ids) != len(set(returned_ids)):
        raise ValueError("Duplicate IDs in classification batch.")

    if set(returned_ids) != expected_ids:
        raise ValueError("Missing or unexpected IDs in classification batch.")

    for item in classifications:
        if item["intent"] not in INTENTS:
            raise ValueError(f"Invalid intent: {item['intent']}")

    return classifications, response.usage
    

def main():
    df = pd.read_csv("support_messages_200.csv")

    required = {"message_id", "message"}
    if not required.issubset(df.columns):
        raise ValueError(f"CSV must contain columns: {required}")

    results = []
    total_input_tokens = 0
    total_output_tokens = 0

    for start in range(0, len(df), 20):
        batch = df.iloc[start:start + 20]
        print(f"Classifying {start + 1}–{start + len(batch)}...")

        classifications, usage = classify_batch(batch)
        results.extend(classifications)

        total_input_tokens += usage.prompt_tokens
        total_output_tokens += usage.completion_tokens

    result_df = pd.DataFrame(results)

    # Validate IDs and labels before saving
    if result_df["message_id"].duplicated().any():
        raise ValueError("Duplicate message IDs returned by the model.")

    if set(result_df["message_id"]) != set(df["message_id"]):
        raise ValueError("Some message IDs are missing or unexpected.")

    if not set(result_df["intent"]).issubset(set(INTENTS)):
        raise ValueError("Unexpected intent detected.")

    result_df = df[["message_id"]].merge(
        result_df, on="message_id", how="left", validate="one_to_one"
    )

    result_df.to_csv("classified_preview.csv", index=False)

    print("\nClassification completed.")
    print(result_df["intent"].value_counts())
    print(f"\nInput tokens: {total_input_tokens}")
    print(f"Output tokens: {total_output_tokens}")
    print("Saved: classified_preview.csv")

if __name__ == "__main__":
    main()
