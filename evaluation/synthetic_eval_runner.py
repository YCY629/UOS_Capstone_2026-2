# Synthetic Eval 실행 모듈

import json
import pandas as pd
from pathlib import Path
from synthetic_eval import evaluation

out = Path.cwd()
train = pd.read_csv(out / "train.csv")
test = pd.read_csv(out / "test.csv")
synthetic = pd.read_csv(out / "synthetic.csv")

# 변수 구성: inference.py가 저장한 features.json (평점 실험·제품 실험마다 다름). 없으면 기존 평점 실험 구성
features_path = out / "features.json"
if features_path.is_file():
    features = json.loads(features_path.read_text(encoding="utf-8"))
    continuous_features = features["continuous_features"]
    categorical_features = features["categorical_features"]
    target = features.get("target", "rating")
    category_values = features.get("category_values", {})
else:
    category_values = {}
    continuous_features = ["helpful_vote", "review_length", "title_length", "image_count"]
    categorical_features = ["rating", "verified_purchase", "review_year", "review_month", "product_category"]
    target = "rating"

# 평가 입력의 문자열 범주형 변수(product_category, parent_asin 등)에 동일한 수치 인코딩 적용
# Train 범주를 정렬한 순서로 번호를 매긴다 (product_category: All Beauty → 0, Premium Beauty → 1, 기존과 같음)
for col in categorical_features:
    if pd.api.types.is_numeric_dtype(train[col]) or pd.api.types.is_bool_dtype(train[col]):
        continue                                    # 이미 숫자(rating, 연·월)이거나 True/False인 열은 그대로
    # 전체 범주 목록이 있으면 사용 (표본 평가에서 Train 표본에 없는 제품도 인코딩), 없으면 Train 범주
    values = category_values.get(col) or sorted(train[col].dropna().unique())
    category_mapping = {value: code for code, value in enumerate(values)}
    for df in (train, test, synthetic):
        df[col] = df[col].map(category_mapping)
        if df[col].isna().any():
            raise ValueError(f"{col}에 Train에 없는 값 또는 결측값이 있습니다.")
        df[col] = df[col].astype(int)

results = evaluation.evaluate(
    synthetic, train, test,
    target=target,
    continuous_features=continuous_features,
    categorical_features=categorical_features,
    device="cpu",
)
result_dict = results._asdict()
for name, value in result_dict.items():
    print(f"{name}: {value}")
result_path = out / "synthetic_eval_results.csv"
pd.DataFrame([result_dict]).to_csv(result_path, index=False, encoding="utf-8-sig")
print("Synthetic Eval 결과 저장 완료:", result_path)
