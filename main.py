# 1. 다른 파일의 함수 불러오기
from datasets.raw_data import load_raw_data
from datasets.preprocess import preprocess_data

from modules.gaussain_vae import GaussianVAE
from modules.train import train_model

def main():

    config = {}

    # 2. 원본 데이터 로딩
    data = load_raw_data(config)

    # 3. 데이터 전처리
    train_data = preprocess_data(data, config)

    # 4. 모형 생성
    model = GaussianVAE(config)

    # 5. 모형 학습
    train_model(model, train_data, config)

if __name__ == "__main__":
    main()