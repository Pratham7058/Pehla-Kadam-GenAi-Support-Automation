
import json
import os

FILE = "token_usage.json"

def reset_usage():
    with open(FILE, "w") as f:
        json.dump({}, f)

def save_token_usage(response, stage):
    usage = {
        "input_tokens": response.usage.prompt_tokens,
        "output_tokens": response.usage.completion_tokens
    }

    if os.path.exists(FILE):
        with open(FILE, "r") as f:
            data = json.load(f)
    else:
        data = {}

    if stage not in data:
        data[stage] = {
            "input_tokens": 0,
            "output_tokens": 0
        }

    data[stage]["input_tokens"] += usage["input_tokens"]
    data[stage]["output_tokens"] += usage["output_tokens"]

    with open(FILE, "w") as f:
        json.dump(data, f, indent=4)
