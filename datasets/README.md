# Amazon Reviews 2023 실험 데이터

## 코드 정리 기준과 실행 명령

데이터 준비 코드는 역할별 네 모듈로 구분하고, 명령은 `python -m datasets`로 통일합니다.
분포 자체의 수학적 정의와 학습 중 KL 계산은 `modules/llm_prior.py`에 둡니다.

| 파일 | 담당 | 담당하지 않는 작업 |
|---|---|---|
| `raw_data.py` | 원본 다운로드, JSONL 읽기, 리뷰·제품 결합, 표본 추출·특성 생성 | 인코딩·스케일링 |
| `preprocess.py` | train/validation/test 분리, train 기준 전처리 | 임베딩 |
| `embeddings.py` | 텍스트 인코더, 리뷰 임베딩 생성·저장·결합 | 사전분포 생성 |
| `priors.py` | rating별 비율 선택, 범주 평균, 사전분포 준비·예비 검증 | 임베딩 모델 구현·학습 루프 |
| `__main__.py` | 아래 명령을 해당 모듈로 연결 | 데이터 처리 알고리즘 |

`__init__.py`는 패키지 표시용입니다. 수동 탐색 코드는
`notebooks/data_inspection/debug.py`에 두며, 데이터 결과는 계속 `datasets/data/`에 저장합니다.

```text
python -m datasets download --with-products    # 원본 받기
python -m datasets merge                       # 전체 리뷰·제품 결합
python -m datasets embed --help                # 실제 임베딩 / 임베딩 shard 결합
python -m datasets prior select --help         # 30,000개에서 rating별 % 선택
python -m datasets prior mock --help           # 모델 없이 가짜 벡터로 예비 검증
python -m datasets prior finalize --help       # 실제 임베딩으로 rating 사전분포 생성
python -m datasets categories --help           # 기존 train 전체 범주형 변수의 평균 임베딩
python main.py --prepare-only                  # 기존 모델용 테이블 전처리
```

기존 `datasets.build_embeddings` import는 `datasets.embeddings`로,
`datasets.build_category_embeddings`와 `datasets.rating_prior_pipeline` import는
`datasets.priors`로 변경했습니다. 이전 파일명으로 실행하던 명령은 위 명령으로 바꿔야 합니다.
기존 `category_embeddings`와 rating 전용 사전분포 준비 경로는 모두 `priors.py`에 보존합니다.
아래의 전체 표본 임베딩 예시와 rating별 일부 임베딩 예시는 서로 다른 실험 경로입니다.

## 공유받은 사람이 실행할 순서 (Qwen 30,000개, Linux/Bash)

`git pull`은 코드만 받습니다. `datasets/data/` 전체가 `.gitignore`에 포함되어 있어
원본·병합 데이터·모델 캐시·임베딩 결과는 별도로 전송받거나 아래 명령으로 생성해야 합니다.
기존 결과를 그대로 받으려면 임베딩 출력 폴더의 NPZ와 `config.json`, `manifest.json`을
모두 복사하고, 원본 행 연결에 사용할 `merged/`도 함께 받으세요.
다음은 데이터가 없는 환경에서 직접 생성하는 순서입니다. 프로젝트 루트에서 실행하세요.

### 1. 코드 갱신과 환경 준비

```bash
cd ~/UOS_Capstone_2026-2
git pull
# capstone 환경이 없을 때만 생성
conda create -n capstone python=3.11 -y
conda activate capstone
python -m pip install -r requirements-embeddings.txt
```

이후 명령도 `(capstone)` 환경에서 실행합니다. HPC에서는 계산 작업을 로그인 노드가 아닌
할당받은 계산 노드에서 실행하세요. CPU 작업과 GPU 작업은 별도 할당해도 됩니다.
다운로드에는 외부 인터넷 연결이 필요합니다. GPU 파티션·자원 요청 방식은 서버마다 다릅니다.

### 2. 원본 다운로드와 전체 병합

```bash
python -m datasets download --with-products
python -m datasets merge
```

다운로드 폴더는 자동 생성됩니다. 이미 받은 원본은 재사용하며 샘플 CSV는 만들지 않습니다.
병합 출력 폴더가 이미 있으면 덮어쓰지 않습니다. 완성된 `merged/manifest.json`이 있으면
기존 결과를 사용하고 병합 명령을 건너뛰세요. 중단된 결과는 보관 경로를 바꾸거나 정리한 뒤 재실행하세요.

### 3. GPU 확인과 실제 임베딩

GPU를 할당받은 터미널에서 환경과 프로젝트 위치를 확인한 뒤 실행합니다.

```bash
conda activate capstone
cd ~/UOS_Capstone_2026-2
python -m datasets embed --model qwen --device cuda --smoke-test
python -m datasets embed --input-path merged/data.jsonl --model qwen --sample-size 30000 --seed 42 --fields product_title title text --output-dir datasets/data/embeddings/qwen/sample30000_seed42 --batch-size 8 --device cuda
```

`smoke-test`에서 `shape: [2, 1024]`, `finite: true`를 확인합니다.
실제 임베딩은 제품명 → 리뷰 제목 → 본문을 연결해 리뷰당 벡터 하나를 만듭니다.
기본 입력 길이 제한은 512토큰이며 뒤쪽 텍스트는 잘릴 수 있습니다.
모델이 캐시에 없으면 자동 다운로드합니다. `--revision`을 생략하면 체크포인트의 기본 버전을 받습니다.
기존 검증 결과와 같은 모델 버전을 쓰려면 위 두 명령에
`--revision 97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3`를 추가하세요.
동일 원본·순서·seed는 같은 리뷰를 선택하지만 환경 차이로 벡터 수치까지 완전히 같다는 보장은 없습니다.

`--batch-size 8`은 추론 단위이며, 기본 `--shard-size 30000`은 파일 저장 단위입니다.
따라서 이번 명령은 처음부터 NPZ 하나를 생성하며 별도로 합칠 필요가 없습니다.
출력 폴더가 이미 있으면 새 폴더명을 지정하세요. 자동 덮어쓰기·중단 지점 재개는 지원하지 않습니다.

### 4. 생성되어야 하는 결과

```text
datasets/data/
├── All_Beauty.jsonl                        # 전체 리뷰 원본, 약 312MiB
├── meta_All_Beauty.jsonl                   # 전체 제품 원본, 약 204MiB
├── merged/
│   ├── data.jsonl                         # 전체 병합, 약 2.1GiB
│   ├── config.json
│   └── manifest.json                      # 병합 정상 완료 기록
└── embeddings/qwen/sample30000_seed42/
    ├── part-000000.npz                    # 새 코드: 30,000행을 한 파일에 저장
    ├── config.json                        # 모델·입력·샘플링 설정
    └── manifest.json                      # 임베딩 정상 완료 기록
```

현재 원본 기준 병합 결과는 701,528행, 제품 메타데이터는 112,590건입니다.
새 NPZ에는 다음 배열이 저장됩니다 (총 약 118MiB).

| 배열 | 크기 / 자료형 | 의미 |
|---|---|---|
| `embeddings` | `[30000, 1024]`, float32 | Qwen 벡터 |
| `source_positions` | `[30000]`, int64 | 병합 데이터의 `review_row_id` |
| `row_positions` | `[30000]`, int64 | 이번 결과 내 순번 0~29999 |

벡터는 기본 L2 정규화되어 길이가 약 1입니다. NPZ에는 원문·평점·가격을 복사하지 않습니다.
원본 행 연결을 위해 `merged/`를 보관하세요. 완료 확인:

```bash
python - <<'CHECK'
import json
from pathlib import Path
import numpy as np
root = Path("datasets/data/embeddings/qwen/sample30000_seed42")
m = json.loads((root / "manifest.json").read_text())
assert m["rows"] == 30000 and m["dimension"] == 1024
assert m["fields"] == ["product_title", "title", "text"]
assert m["seed"] == 42 and len(m["shards"]) == 1
with np.load(root / m["shards"][0]["file"], allow_pickle=False) as d:
    v = d["embeddings"]
    assert v.shape == (30000, 1024) and v.dtype == np.float32
    assert np.isfinite(v).all()
    assert np.allclose(np.linalg.norm(v, axis=1), 1, atol=1e-5)
    assert d["source_positions"].shape == (30000,)
    assert len(np.unique(d["source_positions"])) == 30000
    assert np.array_equal(d["row_positions"], np.arange(30000))
print("OK: 30,000 embeddings, 1,024 dimensions, IDs and normalization verified")
CHECK
```

이 단계에서는 PCA·사전분포 추정을 수행하지 않습니다. 현재 `llm_prior.py`는 리뷰 임베딩과
직접 연결되지 않으며, 설계 논의 후 수정할 예정입니다.

### 5. 현재 서버에 있는 기존 데이터의 삭제 기준


아래 표는 **현재 서버에 이미 존재하는 결과 기준**입니다. 새 환경의 결과를 삭제하라는 뜻이 아닙니다.
현재는 기존 3,750개 파일을 합친 결과가 원본과 완전히 같은지 전체 검증까지 완료했습니다.

| 경로 (`datasets/data/` 기준) | 현재 처리 |
|---|---|
| `embeddings/qwen/sample30000_seed42/` | 기존 3,750개 분할 파일 폴더. 검증된 combined 폴더를 유지하면 삭제 가능 |
| `embeddings/qwen/sample30000_seed42_combined/` | 현재 사용할 최종 결과. `embeddings.npz`, `config.json`, `manifest.json` 세 파일 모두 유지 |
| `All_Beauty_sample_30000_seed42_with_products.csv` 및 같은 이름의 `.json` | 이전 실험용 샘플. 이미 삭제했으며 새 다운로더는 만들지 않음 |
| `merged/` | 원본 행 ID와 리뷰·제품 정보를 연결하기 위해 유지 권장 |
| `All_Beauty.jsonl`, `meta_All_Beauty.jsonl` | 병합 재생성·기존 VAE 경로 실행을 위해 유지 권장 |
| `model_cache/` | 삭제 가능하지만 다음 추론에서 모델 재다운로드 필요 |

새 환경에서는 `sample30000_seed42/` 자체가 NPZ 하나인 최종 결과이므로 그대로 유지합니다.
현재 서버의 combined 폴더와 새 코드의 출력은 파일명만 다르며 같은 배열 형식입니다.
후속 코드에는 실제 보관한 폴더 경로를 전달하면 됩니다. 원본 결과를 삭제하기 전 기존에
그 경로를 참조하는 분석 코드가 있다면 보관할 최종 결과 경로로 변경하세요.

## 공통 전체 결합 데이터 (기존 VAE 경로와 독립)

프로젝트 루트에서 `python -m datasets merge`를 실행하면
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

`embeddings.py`는 공통 결합 데이터 `datasets/data/merged/data.jsonl`을
기본 입력으로 사용합니다. 모델 추론은 배치 단위로 수행하고, 저장할 벡터는 최대 `--shard-size`행씩 메모리에 모읍니다.
`--sample-size 30000 --seed 42`를 추가하면 전체 원본에서 reservoir sampling으로
표본을 선택합니다. 표본 모드는 선택된 레코드만 메모리에 보관합니다.

### 실행 환경

Linux/Conda 환경은 위의 공유 실행 절차를 따르세요. Windows에서는 다음처럼
별도 환경을 만들 수도 있습니다.

```powershell
python -m venv .venv-embeddings
.\.venv-embeddings\Scripts\python.exe -m pip install -r requirements-embeddings.txt
```

GPU 실행은 CUDA를 지원하는 PyTorch와 호환 GPU/드라이버가 필요합니다.
아래 명령은 프로젝트 루트에서 실행합니다.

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
.\.venv-embeddings\Scripts\python.exe -m datasets embed --model bert --smoke-test
.\.venv-embeddings\Scripts\python.exe -m datasets embed --model qwen --smoke-test
.\.venv-embeddings\Scripts\python.exe -m datasets embed --model llama --smoke-test

# 전체 데이터: 모델별 폴더에 저장
.\.venv-embeddings\Scripts\python.exe -m datasets embed --model bert --output-dir datasets/data/embeddings/bert/full --fields title text product_title product_features --batch-size 8
# 표본: 같은 코드에 sample-size 추가 (나머지 모델도 --model만 변경)
.\.venv-embeddings\Scripts\python.exe -m datasets embed --model qwen --output-dir datasets/data/embeddings/qwen/sample30000 --sample-size 30000 --seed 42 --fields title text product_title product_features --batch-size 8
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

추론 단위 `--batch-size`와 저장 단위 `--shard-size`는 별개입니다.
기본 저장 단위는 30,000행이므로 30,000개 표본은 NPZ 하나에 저장됩니다.
메모리가 부족하면 `--shard-size`를 줄일 수 있습니다.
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

작은 분할 파일을 재임베딩 없이 하나로 합치려면 다음을 실행합니다 (GPU 불필요).

```bash
python -m datasets embed --merge-from datasets/data/embeddings/qwen/sample30000_seed42 --output-dir datasets/data/embeddings/qwen/sample30000_seed42_combined
```

새 폴더에 `embeddings.npz`, `config.json`, `manifest.json`을 저장합니다.
원본 분할 파일은 유지하고, 저장한 벡터·원본 행 ID·결과 순번이 같은지 검증한 뒤
완료 기록을 생성합니다. 모델·샘플링 설정을 보존하며, 기존 `iter_embedding_shards`에
새 폴더 경로를 전달하면 합친 파일도 읽을 수 있습니다. 전체 벡터를 메모리에 모으므로
30,000행 기준 CPU 메모리 2GB 정도를 확보하세요. 사전분포 생성은 수행하지 않습니다.

```python
from datasets.embeddings import create_encoder, build_embeddings, iter_embedding_shards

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

## 전체 다운로드 → 전체 병합 → 임베딩 시 표본 추출

프로젝트 루트에서 다음 순서로 실행합니다.

```bash
# 원본 리뷰와 상품 메타데이터 전체 다운로드 (표본 생성 없음)
python -m datasets download --with-products
# 본문을 보존한 전체 병합 파일 datasets/data/merged/data.jsonl 생성
python -m datasets merge
# 전체 병합 파일에서 seed 42로 30,000건을 추출하고 임베딩
python -m datasets embed --input-path merged/data.jsonl --model qwen --output-dir datasets/data/embeddings/qwen/sample30000 --sample-size 30000 --seed 42 --fields product_title title text --batch-size 8 --device cuda
```

다운로더는 `datasets/data/All_Beauty.jsonl`을 저장하고, `--with-products`를
지정하면 `datasets/data/meta_All_Beauty.jsonl`도 저장합니다.
완료된 원본은 재사용하고 실패한 `.part` 다운로드는 다음 실행에서 처음부터 다시 받습니다.
다운로더의 `--sample-size`, `--seed` 옵션과 샘플 CSV/JSON 보고서 생성은 제거했습니다.
표본 크기와 시드는 `build_embeddings`에 지정합니다. 이 단계에서 전체 병합 파일을
reservoir sampling하며 리뷰 원문과 제품 정보를 함께 유지합니다.
별도의 샘플 CSV/JSONL은 생성하지 않고 선택한 행의 임베딩과 원본 행 ID를 저장합니다.
`--sample-size`를 생략하면 전체 데이터를 임베딩합니다. `--device cuda`는 GPU 할당 후 사용합니다.
원본과 결과 데이터는 Git에서 제외합니다.

기존 `All_Beauty_sample_30000_seed42_with_products.csv`와 같은 이름의 JSON 보고서는
이 흐름에서 사용하지 않으므로 삭제할 수 있습니다. 원본 두 파일과 `merged/`는 유지하세요.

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
# 기존 평점 경로와 제품 군집 경로의 병행 유지

기존 저카디널리티 평점 실험은 비교·재현용으로 유지합니다. 제품 군집 실험은
별도 함수·명령 분기로 추가하며, 기존 평점 동작과 기본 설정을 교체하지 않습니다.

| 구분 | 기존 평점 경로 | 제품 군집 경로 |
|---|---|---|
| 데이터 명령 | `prior select`, `prior mock`, `prior finalize` | `prior select-products` |
| 선정 함수 | `select_reviews()` | `select_product_reviews()` |
| 임베딩 단위 | 선정 리뷰 | 제품 ID당 제품명 한 번 |
| 준비 결과 | rating별 선택·사전분포 | 제품 목록·선정 리뷰·학습 배열 |
| 학습용 prior | `build_variable_prior(variable="rating")` | `build_product_cluster_prior()`로 별도 생성; 제품 군집 모델 연결은 후속 단계 |

- `CategoryPCAPrior`, 기존 `build_variable_prior()`와
  `Model_GMVAE_LLM`의 평점 경로를 보존합니다.
- 기존 기본값 `d_token=4`, `sigma=0.25`(표준편차)와 기본
  `llm_rating_prior.pt` 경로는 유지합니다. 새 제품 실험의 `d_token=32`는 별도 설정이며
  전역 기본값으로 덮어쓰지 않습니다. 제품 사전분포의 σ와 정규화는 평점 경로와 같게
  맞춥니다(표준편차 0.25, 범주마다 같은 비중으로 중심화 + 열별 분산 평균).
- 평점과 제품 실험의 임베딩·전처리기·사전분포·체크포인트는 서로 다른 폴더에
  보관합니다. 기존 평점 사전분포 파일을 제품 군집 파일로 덮어쓰지 않습니다.

# 리뷰 30,000건에서 제품 일부를 선정하는 실험

병합된 `merged/data.jsonl`에서 먼저 리뷰 30,000건을 seed 42로 reservoir
추출합니다. 이 표본 안의 고유 `parent_asin` 중 제품명이 있는 2,000개를
단순무작위추출하고, **처음 뽑은 30,000건 안에서** 선정 제품의 리뷰를 모두
유지합니다. 원본 전체로 돌아가 해당 제품의 추가 리뷰를 가져오지 않습니다.
따라서 학습 리뷰 수는 30,000건보다 작아집니다. 제품별 리뷰 최소 수나 상한은
없으며 원본 내용이 완전히 같은 리뷰만 제거합니다(원본 행 ID는 내용 비교에서 제외).

```powershell
python -m datasets prior select-products --input-path merged/data.jsonl --sample-size 30000 --n-products 2000 --seed 42 --selection-dir datasets/data/product_sample_30000_products2000_seed42
```

**표본 안의 제품 전부 사용 (`--all-products`)**: 제품 2,000개를 뽑지 않고, 30,000건 안에서
제품명이 있는 고유 제품을 모두 남깁니다(무작위 선택 없음, `--n-products`는 무시).
같은 제품의 리뷰는 제품명이 같으므로 임베딩은 리뷰 30,000건이 아니라 **고유 제품당 한 번**입니다.
완전히 같은 중복 리뷰와 제품명이 없는 리뷰만 빠지고 나머지 리뷰는 모두 학습 데이터로 남습니다.
`selection.json`과 `prepared/metadata.json`에 `all_products: true`와 실제 제품 수(`n_products`)가 기록됩니다.

```bash
python -m datasets prior select-products --input-path merged/data.jsonl --sample-size 30000 --all-products --seed 42 --selection-dir datasets/data/product_sample_30000_allproducts_seed42
```

현재 seed 42 표본 기준 고유 제품은 약 17,500개(74%가 리뷰 1건)입니다. 리뷰 1건 제품은 Train에만
들어가므로 Validation/Test는 리뷰 2건 이상 제품에서만 나옵니다. 제품 수가 2,000개보다 훨씬 많으므로
`cluster-products`의 `--min-cluster-size`는 결과(`clustering.json`의 군집 수·미배정 비율)를 보고 조정하세요.
현재 기본값은 `--min-cluster-size 50 --min-samples 1`입니다. seed 42 전체 제품(17,563개)에서 train 제품 임베딩만으로
5개 설정을 비교해 최초 미배정 비율이 가장 낮은 설정을 골랐습니다(모델 결과를 보기 전에 결정).

| min_cluster_size | min_samples | 군집 수 | 최초 미배정 | 최대 군집의 Train 리뷰 비중 |
|---|---|---|---|---|
| 50 | 10 | 41 | 63.3% | 12.0% |
| 50 | 5 | 44 | 57.1% | 9.6% |
| **50** | **1** | **53** | **49.1%** | **6.3%** |
| 30 | 5 | 64 | 58.1% | 8.7% |
| 20 | 5 | 84 | 57.5% | 6.9% |
| 15 | 3 | 112 | 52.8% | 4.6% |

선정 폴더가 이미 있으면 덮어쓰지 않습니다. 출력은 다음과 같습니다.

- `selected_reviews.jsonl`: 선정된 제품의 리뷰, 원본 `review_row_id`, 초기 표본 위치.
- `products.jsonl`: 제품당 한 행. `product_index`, `parent_asin`, `product_title`,
  표본 내 리뷰 수와 Train 리뷰 수. 같은 이름이라도 ID가 다르면 별도 제품입니다.
- `prepared/`: `train.npz`, `validation.npz`, `test.npz`, `preprocessor.joblib`,
  `sample_features.csv`, `metadata.json`. 제품 ID를 모델의 범주형 입력에 포함합니다.
- `selection.json`: 실제 선정 개수, 분할 크기, 원본 정보와 출력 해시. 모든 준비가
  완료된 경우에만 기록합니다.

리뷰 1건짜리 제품은 Train에, 2건짜리는 Train/Test에 한 건씩 배정합니다.
3건 이상은 Validation/Test에 최소 한 건씩 확보하며 약 70/10/20으로 분할합니다.
전처리기는 Train에만 적합합니다. 분할 NPZ의 `row_positions`는
`sample_features.csv`의 위치이고 `source_review_ids`는 원본 리뷰 ID입니다.
선정 제품은 모두 Train에 등장하므로 제품 목록 전체가 Train 제품 목록과 같습니다.

제품명만 임베딩할 때는 **리뷰 파일 대신 `products.jsonl`**을 입력으로 지정합니다.
아래 명령에는 `--sample-size`를 추가하지 않습니다. 제품 선정을 다시 하지 않고
저장된 제품 전부를 제품당 한 번 임베딩합니다.

```powershell
python -m datasets embed --input-path datasets/data/product_sample_30000_products2000_seed42/products.jsonl --model qwen --fields product_title --batch-size 8 --device cpu --output-dir datasets/data/product_sample_30000_products2000_seed42/embeddings
```

임베딩 `source_positions`와 `row_positions`는 `products.jsonl`의 `product_index`에
대응하며 리뷰 ID가 아닙니다. `parent_asin`은 제품 파일로 연결합니다.
PCA·군집화·제품 코드→군집 매핑은 아래 `cluster-products` 명령으로 준비합니다.
제품 군집 사전분포는 아래 `build-product-prior` 명령으로 구성합니다. GMVAE 모델
연결은 후속 단계이며, 기존 rating 사전분포 생성 함수에 이 제품 임베딩을 바로 넣지 않습니다.

기본 VAE/GMVAE 학습은 기존 `main.py`에서 `--skip-prepare`와 위 `prepared/`를
`--output-dir`로 지정해 사용할 수 있습니다. 실험별 `--checkpoint-dir`도 따로
지정하세요. 기존 `inference.py`는 기본 prepared 경로를 사용하므로 이 실험의
생성·평가를 연결할 때 해당 경로를 전달하도록 수정해야 합니다.

# 제품명 임베딩의 PCA·HDBSCAN·미배정 처리

기존 평점 경로와 독립적인 명령입니다. 저장된 제품명 임베딩을 읽으며 모델 다운로드나
LLM 재추론은 하지 않습니다.

```powershell
python -m datasets prior cluster-products --selection-dir datasets/data/product_sample_30000_products2000_seed42 --embeddings-dir datasets/data/product_sample_30000_products2000_seed42/embeddings --output-dir datasets/data/product_sample_30000_products2000_seed42/clustering_pca32_hdbscan50_1 --pca-dim 32 --min-cluster-size 50 --min-samples 1 --report
```

- 제품 목록 해시·임베딩 입력·행 순서·전처리기 제품 코드·Train 리뷰 수를 검사합니다.
- 고유 Train 제품마다 동일 비중으로 PCA를 적합합니다. Full SVD를 사용하고 whitening은
  하지 않습니다. PCA 차원과 군집 개수는 서로 다른 값입니다.
- `sklearn.cluster.HDBSCAN`의 Euclidean 거리, EOM, epsilon 0을 사용합니다.
- 최초 군집의 **단순 평균 중심**을 구한 뒤 미배정 제품을 가장 가까운 중심에 한 번에
  배정합니다. 재배정 도중 중심을 갱신하거나 리뷰 수로 배정 가중치를 주지 않습니다.
- 원래 군집은 0부터 시작하며 미배정은 -1입니다. 제품 코드→군집 연결표의 코드 0은
  unknown이므로 -1로 남깁니다. 알려진 제품은 모두 최종 군집을 갖습니다.
- 최초 미배정 표시와 소속 강도를 보존합니다. 재배정은 의미적 소속이 확실하다는
  판단이 아닙니다. 이 최종 배정은 이후 단순 평균·가중 평균 prior가 공통으로 사용합니다.
- 기존 출력 폴더를 덮어쓰지 않습니다. 군집이 하나도 발견되지 않으면 재배정하지 않고
  오류를 반환합니다. `--report`는 matplotlib를 사용해 PNG·HTML을 추가합니다.

출력은 `pca_products.npz`, `pca.joblib`, `hdbscan.joblib`,
`cluster_assignments.npz`, `product_clusters.jsonl`, `clustering.json`입니다.
`--report` 사용 시 `cluster_results.png`와 전체 제품을 펼쳐 볼 수 있는 `report.html`도
저장합니다. 이 단계는 사전분포 정규화·분산 할당·GMVAE 학습을 실행하지 않습니다.

# 단순 평균 중심의 제품 군집 사전분포

확정된 군집과 미배정 재배정 결과를 유지한 채, 각 군집의 PCA 제품 벡터를
제품당 동일 비중으로 평균합니다. 임베딩·PCA·군집화를 다시 실행하지 않습니다.

```powershell
python -m datasets prior build-product-prior --selection-dir datasets/data/product_sample_30000_products2000_seed42 --clustering-dir datasets/data/product_sample_30000_products2000_seed42/clustering_pca32_hdbscan50_1 --output-dir datasets/data/product_sample_30000_products2000_seed42/prior_uniform_sigma025 --prior-sigma 0.25
```

`modules/llm_prior.py`의 별도 함수 `build_product_cluster_prior()`를 사용하며 기존
`CategoryPCAPrior`와 `build_variable_prior()`의 평점 동작·기본값을 유지합니다.

- 군집 중심은 해당 군집의 모든 제품(재배정 제품 포함)의 **단순 평균**입니다.
- 혼합비 π는 해당 군집의 Train 리뷰 수 / 전체 Train 리뷰 수로 계산해 고정합니다.
- 좌표 크기 조정은 평점 경로(`CategoryPCAPrior.fit`)와 같은 공통 이동·스칼라 나눗셈입니다.
  군집마다 같은 비중으로 `b = (1/G) Σ_g c_g`, 열별 불편분산의 평균 `s² = (1/d) Σ_k Var_g(c_gk)`,
  `μ_g = (c_g-b)/s`를 사용합니다. 혼합비 π나 리뷰 수로 가중하지 않으며 PCA whitening도 아닙니다.
- 제품 토큰의 공통 **표준편차 σ는 0.25(분산 0.0625)**로 평점 경로와 같습니다.
  `--prior-sigma`는 표준편차입니다. 중심·분산·혼합비는 고정하고
  다른 변수 토큰의 사전분포는 이후 모델에서 학습하도록 설정을 저장합니다.
- 제품 목록·Train 배열·고정 군집 연결표를 검증하고, 중심이 모두 같아 크기 조정이
  정의되지 않으면 오류로 종료합니다. 기존 출력 폴더는 덮어쓰지 않습니다.

출력은 `product_cluster_prior.pt`, `prior_parameters.npz`, `prior_summary.json`입니다.
PT에는 0부터 시작하는 군집 순서의 `means [G,d]`, `frequencies [G]`, 명시적인
`variance`/`std`, `code_to_cluster [제품 수+1]`와 전처리기 제품 코드 순서를 저장합니다.
제품 코드 0은 unknown이므로 연결표에서 -1입니다.

이 파일은 **평점 prior와 다른 스키마**입니다. 기존 `Model_GMVAE_LLM`은 범주 하나를
성분 하나에 연결하므로 이 파일을 직접 넣으면 명시적으로 오류를 반환합니다.
다음 단계에서 제품 코드→군집 연결과 고정 혼합비를 지원하는 모델 경로를 추가해야 하며,
이 명령은 GMVAE 학습·리뷰 데이터 생성을 수행하지 않습니다. 가짜 임베딩으로 만든
검증용 결과에는 `mock_embeddings=true`, `usable_for_training=false`를 기록합니다.

# Rating별 일부 리뷰로 사전분포 만들기

`python -m datasets prior select`는 전체에서 30,000건을 reservoir 추출(seed 42)한 다음,
각 rating 세그먼트 내부의 지정 비율만 임베딩 대상으로 선택합니다.
`--percentages`의 다섯 값은 1~5점 순서이며 합이 100일 필요가 없습니다.
선택 건수는 세그먼트 건수 × 비율을 올림합니다. 아래 10%는 점검용 예시입니다.

```powershell
python -m datasets prior select --selection-dir datasets/data/rating_preview_30000_seed42 --percentages 10 10 10 10 10
python -m datasets prior mock --selection-dir datasets/data/rating_preview_30000_seed42 --output-dir datasets/data/rating_preview_30000_seed42/mock_prior
```

`selected.jsonl`은 실제 추출 리뷰이며 `selection.json`에 원본 정보·비율·개수·해시를 기록합니다.
mock은 모델 다운로드 없이 결정적인 가짜 16차원 벡터로 평균/PCA/사전분포/KL/샘플링만 검증합니다.
mock 결과는 의미 품질이나 학습 성능 검증에 사용할 수 없습니다.
실제 임베딩이 가능해지면 같은 선택 파일에 대해 다음을 실행합니다.

```powershell
python -m datasets embed --input-path datasets/data/rating_preview_30000_seed42/selected.jsonl --model qwen --output-dir datasets/data/rating_preview_30000_seed42/real_embeddings
python -m datasets prior finalize --selection-dir datasets/data/rating_preview_30000_seed42 --embeddings-dir datasets/data/rating_preview_30000_seed42/real_embeddings --output-dir datasets/data/rating_preview_30000_seed42/real_prior
```

출력의 `category_embeddings.npz`는 rating별 평균 리뷰 임베딩입니다.
`rating_prior.npz`는 rating별 PCA 평균과 고정 표준편차 0.25,
`rating_prior.pt`는 기존 CategoryPCAPrior의 state_dict입니다. 기존 출력은 덮어쓰지 않습니다.
이 경로는 rating 토큰 전용이며, 모든 범주형 변수를 요구하는 기존 학습 입력을 대체하지 않습니다.
현재는 전체 표본으로 흐름을 확인하는 탐색용 경로입니다. 평가 실험에 사용할 때는
train/test를 먼저 나누고 train 안에서만 임베딩 대상과 사전분포를 만들어야 합니다.
