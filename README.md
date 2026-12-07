# Pehla Kadam – GenAI Support Automation

## 1. Project Overview

This project automates the first-pass processing of 200 fictional student support messages for Pehla Kadam.

It uses a Large Language Model (LLM) to classify incoming messages into predefined support categories and generate draft responses for a selected set of messages.

The objective is to reduce manual first-level support effort while keeping human review in the workflow.

## 2. Technology Stack

- Python
- Groq API
- GPT-OSS 120B (`openai/gpt-oss-120b`)
- Pandas
- JSON-based structured responses
- Python validation

## 3. Workflow Architecture

The workflow consists of three main stages:

**Stage 1 – Intent Classification (`main.py`)**

- Reads the 200 support messages from the input CSV.
- Processes messages in batches of 20.
- Classifies each message into exactly one of the eight predefined intents.
- Uses JSON Object Mode for model responses.
- Validates message IDs and intent labels using Python.
- Saves results to `classified_preview.csv`.

**Stage 2 – Reply Generation (`generate_replies.py`)**

- Selects 10 messages for draft response generation.
- Uses the supplied reply policy as context.
- Generates replies while considering the message intent and relevant customer details.
- Applies validation checks to the generated responses.
- Saves the results to `draft_replies.csv`.

**Stage 3 – Final Output (`final_output.py`)**

- Combines the original message IDs, classified intents and generated replies.
- Ensures that the final output contains exactly the required three columns.
- Checks row count, unique IDs, intent coverage and the number of populated replies.
- Generates `final_submission.csv`.

The complete workflow is executed through `run.py`.

## 4. Supported Intents

The system classifies messages into these eight categories:

1. `payment_failed`
2. `refund_request`
3. `certificate_not_received`
4. `login_issue`
5. `course_access`
6. `price_question`
7. `job_guarantee_question`
8. `stop_messages`

## 5. Output

The final CSV contains:

| Field | Description |
|---|---|
| message_id | Original support message ID |
| intent | Predicted support category |
| draft_reply | Generated response, where applicable |

**Processing summary:**
- Total messages processed: 200
- Intent categories: 8
- Draft replies generated: 10
- Blank draft replies: 190

## 6. Validation and Limitations

Python validation was used to check:
- Duplicate or missing message IDs.
- Unexpected intent labels.
- Missing classifications.
- Required output structure.
- Number of generated replies.
- Reply length and selected policy constraints.

The generated classifications and replies are model predictions and drafts, not guaranteed ground truth.

Some responses could be more context-aware or ask for more relevant information. For example, a course-access issue may require different follow-up information depending on whether payment has been confirmed.

The refund-related responses also depend on information such as purchase date and course completion percentage. When that information is unavailable, a response should request clarification rather than assume eligibility.

A human review step remains important before sending replies to actual customers.

## 7. API Cost Estimation

Recorded token usage for one successful workflow execution:

| Stage | Input tokens | Output tokens |
|---|---:|---:|
| Classification | 8,655 | 6,242 |
| Reply generation | 1,652 | 1,622 |
| **Total** | **10,307** | **7,864** |

Using the pricing assumptions of:
- Input: $0.15 per million tokens
- Output: $0.60 per million tokens

Estimated cost:

**200 messages:** $0.006264

**1,000 messages:** approximately $0.031322

These are estimates based on the recorded token usage and stated pricing assumptions. Actual costs may vary with token usage and provider pricing.

## 8. How to Run the Project

### Prerequisites
- Python
- uv package manager
- Groq API key

### Setup

Clone the repository and navigate to the project directory.

Install dependencies:

```bash
uv sync
```

Create a `.env` file in the project root:

```env
GROQ_API_KEY=your_groq_api_key
```

Ensure `.env` is excluded from version control.

Place the input files in the project directory:
- `support_messages_200.csv`
- `reply_policy.txt`

Run the complete workflow:

```bash
uv run python run.py
```

The final output will be generated as:

```text
final_submission.csv
```

## 9. Future Improvements

- Evaluate classification quality against a manually labelled dataset.
- Improve handling of ambiguous and multi-intent messages.
- Make reply generation more context-aware.
- Add stronger policy checks for refund eligibility and payment-related responses.
- Introduce confidence scores and human approval before sending replies.
- Add retry handling and logging for API failures.
- Monitor token usage and cost across larger datasets.

## 10. Project Philosophy

This implementation focuses on building a working, rerunnable GenAI automation workflow with clear validation and transparent limitations.

The generated output is intended to assist human support teams, not replace human judgement.