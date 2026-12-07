
import pandas as pd

messages = pd.read_csv("support_messages_200.csv")
classified = pd.read_csv("classified_preview.csv")
replies = pd.read_csv("draft_replies.csv")

# Keep only the required columns from each source
final = messages[["message_id"]].merge(
    classified[["message_id", "intent"]],
    on="message_id",
    validate="one_to_one"
)

final = final.merge(
    replies[["message_id", "draft_reply"]],
    on="message_id",
    how="left",
    validate="one_to_one"
)

# Validate assignment requirements
assert len(final) == 200
assert final["message_id"].is_unique
assert final["intent"].notna().all()
assert final["intent"].nunique() == 8
assert final["draft_reply"].notna().sum() == 10

final = final[["message_id", "intent", "draft_reply"]]
final.to_csv("final_submission.csv", index=False)

print("Final submission created successfully.")
print("Total messages:", len(final))
print("Draft replies:", final["draft_reply"].notna().sum())
print("Blank replies:", final["draft_reply"].isna().sum())
print(final["intent"].value_counts())
