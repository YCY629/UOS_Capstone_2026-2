# %%
import json
import random
from pathlib import Path

import pandas as pd

path = Path(
    r"C:\projects\UOS_Capstone_2026-2\datasets\data\merged\data.jsonl"
)

sample_size = 30_000
seed = 42
rng = random.Random(seed)

# 1. 파일 전체를 순회하면서 30,000개만 유지
sample = []
total = 0

with path.open("r", encoding="utf-8") as f:
    for line in f:
        if not line.strip():
            continue

        total += 1

        if len(sample) < sample_size:
            sample.append(json.loads(line))
        else:
            index = rng.randrange(total)
            if index < sample_size:
                sample[index] = json.loads(line)

# 2. 추출한 JSON 객체들을 테이블로 변환
df = pd.DataFrame(sample)

print(f"전체 리뷰: {total:,}건")
print(f"추출 결과: {len(df):,}행 × {len(df.columns)}열")
# %%
df.head()
# %%
# %%
# 주요 컬럼 미리보기
columns = [
    "review_row_id",
    "rating",
    "title",
    "text",
    "parent_asin",
    "product_title",
    "price",
    "product_metadata_missing",
]

display(df.reindex(columns=columns).head(20))

# 컬럼 목록, 자료형, 결측치가 아닌 값의 개수
df.info()

# rating별 개수와 비율
rating_summary = (
    df["rating"]
    .value_counts(dropna=False)
    .rename_axis("rating")
    .to_frame("count")
    .sort_index()
)
rating_summary["percent"] = rating_summary["count"] / len(df) * 100

display(rating_summary)

# 결측치가 많은 컬럼 확인
display(
    df.isna()
    .mean()
    .mul(100)
    .sort_values(ascending=False)
    .rename("missing_percent")
    .to_frame()
)
# %%
