# Amazon Reviews 2023 실험 데이터

## 전체 다운로드와 30,000건 표본 저장

프로젝트 루트에서 `python datasets/download_data.py`를 실행합니다.
공식 Hugging Face 저장소의 전체 리뷰를 `data/All_Beauty.jsonl`로 저장한 뒤,
시드 42로 표본을 뽑아 `data/All_Beauty_sample_30000_seed42.csv`로 저장합니다.
이 CSV는 본문 원문이 아닌 파생 변수와 보조 식별자를 담은 실험용 표입니다.
같은 이름의 JSON 보고서에 전체 행 수, 결측 수, 변수 목록, 원본 SHA-256을 기록합니다.
다운로드가 완료된 원본은 재사용하고, 실패한 `.part` 다운로드는 다음 실행에서
처음부터 다시 받습니다. 표본과 보고서는 재실행 시 같은 이름으로 갱신합니다.
`--sample-size`, `--seed`로 표본 수와 시드를 변경할 수 있습니다.
원본과 결과 데이터는 Git에서 제외합니다. 상품 정보는 이 명령에서 받지 않습니다.

상품 다운로드와 결합까지 수행하려면 `python datasets/download_data.py --with-products`를
실행합니다. 기존 리뷰 원본을 재사용하며 상품 원본을 `data/meta_All_Beauty.jsonl`로
저장합니다. 동일 시드의 리뷰 표본에 매칭된 상품의 모든 필드를 붙여
`All_Beauty_sample_30000_seed42_with_products.csv`와 JSON 보고서를 생성합니다.
기존 리뷰 전용 표본 파일은 유지합니다. 보고서에는 상품 원본 해시와 매칭 건수도 기록합니다.

`data/All_Beauty.jsonl`에 원본 리뷰 파일을 놓습니다. 상품 정보를 사용할 때는
상품 원본 파일도 준비합니다. `.jsonl.gz`도 지원하며 자동 다운로드는 하지 않습니다.

프로젝트 루트에서:

```python
from datasets.raw_data import load_raw_data

config = {
    "dataset": "amazon",
    "review_path": "All_Beauty.jsonl",
    "sample_size": 30_000,
    "seed": 42,
    # "product_path": "meta_All_Beauty.jsonl",
}
data, continuous, categorical, integers, target = load_raw_data(config)
print(data.head())
print(data.attrs["raw_data_report"])
```

- 상대 경로는 실행 위치와 관계없이 `datasets/data` 기준입니다.
- 전체 리뷰 파일을 한 번 순회하는 reservoir sampling을 사용합니다. 표본만
  메모리에 보관하며, `sample_size=None`이면 전체를 메모리에 올립니다.
- 동일 파일·순서·시드·표본 수에서 같은 표본을 얻습니다. 파일이 표본 수보다
  작으면 모든 행을 반환합니다. 중복 행 제거와 평점 균형 표집은 하지 않습니다.
- 기본 입력 변수는 `helpful_vote`, `review_length`, `title_length`,
  `image_count`, `rating`, `verified_purchase`, `review_year`, `review_month`입니다.
- 길이는 유니코드 문자 수이며 결측 제목·본문·이미지는 길이도 결측으로 남깁니다.
  연월은 밀리초 Unix timestamp를 UTC로 해석합니다.
- `asin`, `parent_asin`, `user_id`, `timestamp`와 결측 표시 열은 보조 열로
  유지하며 기본 모델 변수 목록에는 포함하지 않습니다.
- 상품 파일을 지정하면 표본의 `parent_asin`에 해당하는 상품만 보관하고
  다대일 left join합니다. `price`, `product_category`를 모델 변수에 추가합니다.
  상품이 없으면 리뷰를 유지하며 `product_metadata_missing`으로 표시합니다.
  원본의 상품 필드는 공통 키 `parent_asin`을 제외하고 `product_` 접두사를
  붙입니다. 예: `product_title`, `product_average_rating`, `product_rating_number`,
  `product_store`, `product_categories`, `product_features`, `product_description`,
  `product_details`, `product_images`, `product_videos`, `product_bought_together`.
  원본에 추가 필드가 있으면 함께 보관합니다. 리스트·딕셔너리는 JSON 문자열로
  저장하므로 `json.loads()`로 복원할 수 있습니다. 원본 null은 결측으로 유지합니다.
  편집기 경고를 피하기 위해 중첩 JSON의 U+2028/U+2029는 JSON 이스케이프로
  저장하며 복원 시 원문을 유지합니다. 일반 문자열의 해당 구분 문자는 각각
  일반 줄바꿈과 두 번의 줄바꿈으로 바꿉니다. 다운로드한 원본 파일은 유지합니다.
  `product_price`는 원본 값을 보존하며, 모델용 `price`에서는 변환 불가능한
  가격과 음수 가격을 결측으로 처리합니다. `product_category`는 원본
  `product_main_category`의 별칭입니다. 추가 상품 필드는 기본 모델 목록에
  자동으로 넣지 않으며 전처리에서 사용할 변수를 선택합니다.
- 잘못된 JSON은 전체 스캔 중 오류로 보고하고, 리뷰 값 범위와 자료형은
  선택된 표본에서 검증합니다. 결측은 대체하지 않습니다.
- 학습/평가 분할, 학습 표본에 기반한 결측 대체·범주 매핑·상위 상품 선정,
  로그 변환·스케일링·역변환은 `preprocess.py`의 후속 구현 대상입니다.

## 학습 입력 준비 및 팀 모델과의 연결

프로젝트 루트에서 `python main.py`를 실행하면 전체 원본에서 동일한 시드로
30,000건을 다시 추출·상품 결합하고 전처리 결과를 `datasets/data/prepared`에 저장합니다.
기본값은 행 무작위 분할(학습 70%, 검증 10%, 평가 20%)입니다.
상품이 서로 겹치지 않는 평가에는 `--split-strategy group`을 사용합니다.
그룹 분할의 비율은 행 수 기준으로 근사값입니다.

- 수치형: 도움 투표 수, 본문 길이, 제목 길이, 이미지 수.
- 범주형: 평점, 구매 인증, 작성 연도·월, 상품 대분류.
- 가격은 높은 결측률로 기본 제외합니다. `--include-price`로 포함할 수 있습니다.
- `--without-products`는 상품 결합과 상품 대분류 입력을 제외합니다.
- 제목·설명·상품 ID 등 추가 보관 열은 기본 모델 입력에 포함하지 않습니다.
- 수치형 결측은 학습 중앙값으로 채우고 `log1p` 후 학습 평균·표준편차로
  표준화합니다. 범주형 결측은 학습 최빈값으로 채우고 정수 인코딩합니다.
- 범주 코드 0은 학습에서 보지 못한 값입니다. `num_categories`는 이 코드를
  포함합니다. 역변환에서 0은 결측이 됩니다. 대체 전 결측 패턴은 복원되지 않습니다.
- 분류 평가 목표인 `rating`도 합성할 열이므로 `x_cat`에 포함되어 있습니다.
  평점 예측기를 평가할 때는 입력 변수에서 rating을 빼고 목표값으로 사용해야 합니다.

저장 결과:

| 파일 | 내용 |
|---|---|
| `train.npz`, `validation.npz`, `test.npz` | `x_num`(float32), `x_cat`(int64), 원본 표의 `row_positions` |
| `preprocessor.joblib` | 학습 데이터로 적합한 변환기와 범주 매핑 |
| `sample_features.csv` | 분할 전 30,000행의 모델 변수와 그룹 식별자 |
| `metadata.json` | 변수 순서, 범주 수, 설정, 분할 크기 |

모델 팀의 사용 예:

```python
import json
import joblib
import numpy as np

root = "datasets/data/prepared/"
train = np.load(root + "train.npz")
x_num, x_cat = train["x_num"], train["x_cat"]
with open(root + "metadata.json", encoding="utf-8") as stream:
    info = json.load(stream)
# 모델별로 배열을 Tensor/Dataset 등 필요한 형태로 변환합니다.
processor = joblib.load(root + "preprocessor.joblib")
# restored = processor.inverse_transform(generated_x_num, generated_x_cat)
```

`main.py`는 현재 데이터 준비까지만 담당하며 `modules`를 호출하거나 수정하지
않습니다. 팀 모델의 학습 인터페이스가 완성되면 위 배열과 스키마를 연결합니다.
`--output-dir`로 결과 위치를 바꿀 수 있으며 같은 경로로 재실행하면 결과를 덮어씁니다.
