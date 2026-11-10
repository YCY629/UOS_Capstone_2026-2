# Amazon Reviews 2023 실험 데이터

## 공통 전체 결합 데이터 (기존 VAE 경로와 독립)

프로젝트 루트에서 `python -m datasets.build_merged_data`를 실행하면
`raw_data.build_merged_dataset()`이 전체 리뷰와 상품 정보를 `parent_asin`으로
다대일 left join하여 `datasets/data/merged/data.jsonl`에 저장합니다.
상품은 임시 SQLite 색인으로 조회하며 리뷰를 한 건씩 저장합니다.
제목·본문·이미지, 상품의 목록·딕셔너리는 원래 JSON 자료형으로 보존합니다.
새 의존성 없이 실행하기 위해 공통 저장 형식은 JSONL을 사용합니다.

리뷰 원본 칼럼에 길이·이미지 개수·결측 표시·UTC 작성 연월,
`review_row_id`(원본의 비어 있지 않은 리뷰 순번, 0부터),
`product_` 접두사의 상품 정보, `price`, `product_category`,
`product_metadata_missing`을 추가합니다. 결측 대체나 스케일링은 하지 않습니다.
상품 정보가 없는 리뷰도 유지하며 상품 키 중복은 오류입니다.
상품 결합 키 `parent_asin`은 리뷰에 이미 있으므로 별도 중복 저장하지 않습니다.

완료 시에만 `manifest.json`을 생성합니다. 기존 폴더는 덮어쓰지 않으며,
새 원본/재실행에는 `--output-dir`로 새 폴더를 지정합니다.
행 ID는 동일 원본 파일 내에서만 유효하며 서로 다른 원본 버전끼리 혼용하지 않습니다.
기존 `load_raw_data()`, `main.py`, `preprocess.py` 및 기존 CSV/NPZ는 그대로 유지합니다.

## 전체 데이터 / 표본 공용 임베딩 생성

`build_embeddings.py`는 공통 결합 데이터 `datasets/data/merged/data.jsonl`을
기본 입력으로 사용합니다. 전체 처리 중에는 한 배치만 메모리에 보관합니다.
`--sample-size 30000 --seed 42`를 추가하면 전체 원본에서 reservoir sampling으로
표본을 선택합니다. 표본 모드는 선택된 레코드만 메모리에 보관합니다.

### 실행 환경

이 컴퓨터에서는 기존 Anaconda의 numpy/pandas/CPU PyTorch를 읽어 쓰는 별도
`.venv-embeddings`를 생성하고, transformers 관련 패키지는 해당 환경에 설치했습니다.
기존 `.venv`와 VAE 환경은 수정하지 않았습니다. 일반적인 새 환경 설치 방법:

```powershell
python -m venv .venv-embeddings
.\.venv-embeddings\Scripts\python.exe -m pip install -r requirements-embeddings.txt
```

GPU 실행에는 사용하는 GPU/드라이버에 맞는 CUDA PyTorch가 추가로 필요합니다.
현재 이 컴퓨터의 PyTorch는 CPU 버전입니다. 아래 명령은 프로젝트 루트에서 실행합니다.

### 모델별 구현

| 옵션 | 기본 체크포인트 | 처리 방식 | 기본 차원 |
|---|---|---|---|
| `--model qwen` | `Qwen/Qwen3-Embedding-0.6B` | 왼쪽 padding, 마지막 유효 토큰, L2 정규화 | 1024 |
| `--model bert` | `google-bert/bert-base-uncased` | 오른쪽 padding, padding 제외 평균, L2 정규화 | 768 |
| `--model llama` | `meta-llama/Llama-3.2-1B` | 왼쪽 padding, 마지막 유효 토큰, L2 정규화 | 2048 |

`lama`는 `llama`의 별칭입니다. `QwenEncoder`, `BertEncoder`, `LlamaEncoder`를
`create_encoder()`로 선택합니다. Qwen은 전용 embedding 모델입니다.
BERT·Llama는 사전학습 backbone의 마지막 은닉벡터를 사용한 비교 실험이며,
문장 임베딩용으로 별도 학습된 모델은 아닙니다. BERT 평균에는 CLS/SEP 등 유효한
특수 토큰도 포함합니다. Llama는 채팅 템플릿이나 텍스트 생성을 사용하지 않습니다.

Qwen은 데이터 행을 document로 취급하여 기본적으로 instruction을 붙이지 않습니다.
필요하면 `--instruction "Represent the review for clustering."`로 공식
`Instruct: ...\nQuery:...` 형식을 적용할 수 있습니다 (Qwen만 지원).
세 모델 모두 추론 전용이며 gradient를 계산하거나 가중치를 학습하지 않습니다.

Llama 공식 저장소는 Hugging Face에서 사용자가 직접 접근 승인을 받고
로그인하거나 `HF_TOKEN`을 설정해야 합니다. 승인되지 않은 경우 오류를 표시하며
다른 모델로 자동 대체하지 않습니다. 토큰은 설정 파일/출력 metadata에 저장하지 않습니다.
승인된 로컬 가중치는 `--model llama --model-id LOCAL_MODEL_DIRECTORY`로 지정합니다.
기본 모델 외 체크포인트를 사용할 때는 같은 계열의 backbone이어야 합니다.

출처: [Qwen 공식 예제](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B),
[BERT 모델 카드](https://huggingface.co/google-bert/bert-base-uncased),
[Llama 공식 모델 카드](https://huggingface.co/meta-llama/Llama-3.2-1B).
BERT/Llama의 pooling은 이 프로젝트의 실험 설정입니다.

### 추론 확인 및 데이터 생성

```powershell
# 모델 로딩 및 실제 짧은 문장 2건 추론 검사 (데이터셋 결과를 저장하지 않음)
.\.venv-embeddings\Scripts\python.exe -m datasets.build_embeddings --model bert --smoke-test
.\.venv-embeddings\Scripts\python.exe -m datasets.build_embeddings --model qwen --smoke-test
.\.venv-embeddings\Scripts\python.exe -m datasets.build_embeddings --model llama --smoke-test

# 전체 데이터: 모델별 폴더에 저장
.\.venv-embeddings\Scripts\python.exe -m datasets.build_embeddings --model bert --output-dir datasets/data/embeddings/bert/full --fields title text product_title product_features --batch-size 8
# 표본: 같은 코드에 sample-size 추가 (나머지 모델도 --model만 변경)
.\.venv-embeddings\Scripts\python.exe -m datasets.build_embeddings --model qwen --output-dir datasets/data/embeddings/qwen/sample30000 --sample-size 30000 --seed 42 --fields title text product_title product_features --batch-size 8
```

기본 입력 칼럼은 `title text`이며 `--fields`로 명시적으로 바꿀 수 있습니다.
원하는 모델끼리 비교할 때 동일한 칼럼·표본 수·seed·원본을 사용하세요.
목록·딕셔너리는 JSON 문자열, 결측/없는 칼럼은 `unknown`으로 표현합니다.
선택한 칼럼 순서대로 연결하며 기본 `--max-length 512` 토큰을 넘으면 뒤를 자릅니다.
BERT는 최대 512토큰이므로 길이를 늘릴 수 없습니다. 다른 모델은 해당 체크포인트의
한도 내에서 설정할 수 있습니다. 토큰 수가 같아도 모델별 tokenizer가 달라 잘리는
텍스트 범위는 다를 수 있습니다. 기본 `--dtype float32`, `--device cpu`이며
메모리에 따라 배치 크기를 줄일 수 있습니다.

`--no-normalize`로 L2 정규화를 해제할 수 있으며, `--revision`으로 체크포인트
버전을 고정할 수 있습니다. 모델 캐시는 `datasets/data/model_cache`이며
`--cache-dir`로 변경합니다. `--local-files-only`는 다운로드 없이 로컬 파일만 읽습니다.
기존 공통 API도 유지합니다: `--model-id MODEL_ID --pooling mean|last`.
이 경우 모델별 설정이 자동 적용되지 않으며 normalize 기본값은 False입니다.

### 결과와 후속 연결

각 `part-XXXXXX.npz`에 `embeddings`(float32), `source_positions`(원본
`review_row_id`), `row_positions`(이번 선택 데이터 내 순번)을 저장합니다.
같은 원본·seed·sample_size라면 기존 `load_raw_data`의 표본 순서와 일치합니다.
원본 버전이 다른 ID끼리 혼용하면 안 됩니다. 원본 리뷰 JSONL 직접 입력도
`--input-path All_Beauty.jsonl`로 계속 사용할 수 있습니다.
상대 입력 경로는 `datasets/data` 기준, 상대 출력 경로는 실행 위치 기준입니다.

`config.json`에는 입력 파일과 칼럼·표본 설정, 실제 모델 계열·checkpoint ID·resolved
revision·라이브러리 버전·pooling·정규화·instruction 등 추론 설정을 기록합니다.
성공적으로 모든 배치를 저장한 경우에만 `manifest.json`을 생성합니다.
출력 폴더는 새 경로여야 하며 자동 덮어쓰기/중단 지점 재개는 지원하지 않습니다.

```python
from datasets.build_embeddings import create_encoder, build_embeddings, iter_embedding_shards

encoder = create_encoder("bert", device="cpu", max_length=512)
manifest = build_embeddings(
    "merged/data.jsonl", "datasets/data/embeddings/bert/custom_run", encoder,
    sample_size=None, fields=["title", "text", "product_title"],
    metadata=encoder.metadata,
)
for shard in iter_embedding_shards("datasets/data/embeddings/bert/custom_run"):
    vectors = shard["embeddings"]
    review_ids = shard["source_positions"]
```

직접 구현한 `encode(texts) -> [N,D]` 함수도 같은 인자에 전달할 수 있습니다.
PCA·분포 추정·VAE 연결은 이 파일에 포함하지 않습니다.

### 테스트

```powershell
.\.venv-embeddings\Scripts\python.exe -m unittest discover -s tests
```

`test_embedding_encoders.py`는 다운로드 없이 작은 임의 가중치의 실제
BERT/Qwen3/Llama 구조를 저장·재로딩하여 추론·padding·정규화·모델 설정을
검사합니다. 사전학습 모델의 품질 검증은 아닙니다.
실제 사전학습 가중치를 확인할 때는 위의 `--smoke-test`를 사용합니다.

2026-11-10 검증: 테스트 8개 통과. 공식 BERT와 Qwen 체크포인트로 각각
2문장 추론에 성공했습니다 (768/1024차원, 유한값, L2 정규화 확인).
Llama 공식 체크포인트는 현재 계정에서 401 접근 오류로 실제 가중치 추론을
검증하지 못했습니다. Llama 구조의 로컬 임의 가중치 테스트는 통과했습니다.
전체 701,528행의 모델 임베딩 생성은 아직 실행하지 않았습니다.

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
