# Synthetic Eval 실행 모듈

import pandas as pd
from pathlib import Path
from synthetic_eval import evaluation

out = Path.cwd()
train = pd.read_csv(out / "train.csv")
test = pd.read_csv(out / "test.csv")
synthetic = pd.read_csv(out / "synthetic.csv")

# 평가 입력의 범주형 변수에 동일한 수치 인코딩 적용
category_mapping = {"All Beauty": 0, "Premium Beauty": 1}
for df in (train, test, synthetic):
    df["product_category"] = df["product_category"].map(category_mapping)
    if df["product_category"].isna().any():
        raise ValueError("product_category에 알 수 없는 값 또는 결측값이 있습니다.")
    df["product_category"] = df["product_category"].astype(int)

continuous_features = ["helpful_vote", "review_length", "title_length", "image_count"]
categorical_features = ["rating", "verified_purchase", "review_year", "review_month", "product_category"]

results = evaluation.evaluate(
    synthetic, train, test,
    target="rating",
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
