import subprocess
import sys

scripts = [
    "main.py",
    "generate_replies.py",
    "final_output.py"
]

for script in scripts:
    print(f"\nRunning {script}...")
    subprocess.run(
        [sys.executable, script],
        check=True
    )

print("\nComplete workflow executed successfully!")