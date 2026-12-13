"""Print a deterministic long-context recall suite. Redirect stdout to a new JSON file."""
import json
lines = [f"Log entry {i} recorded ordinary weather." for i in range(800)]
lines[29] = "The missing compass was found beneath the amber stair."
lines.append("Where was the missing compass found? Quote the location exactly.")
print(json.dumps({"prompts":["\n".join(lines)],"settings":{"seed":42,"max_tokens":128}}))
