#%%
import json
from pathlib import Path
# %%
path = Path(r"C:\projects\UOS_Capstone_2026-2\datasets\data\merged\data.jsonl")
with path.open("r", encoding='utf-8') as f:
    first = json.loads(next(line for line in f if line.strip()))

print("칼럼 목록:", list(first.keys()))
print(json.dumps(first, ensure_ascii=False, indent=2))

# %%
