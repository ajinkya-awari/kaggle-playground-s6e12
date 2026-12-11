# Kaggle Playground Series S6E12

My baseline for [playground-series-s6e12](https://www.kaggle.com/competitions/playground-series-s6e12).

Competition data is not included. Accept the rules on Kaggle, then:

```bash
pip install -r requirements.txt
kaggle competitions download -c playground-series-s6e12 -p data
unzip data/playground-series-s6e12.zip -d data
python baseline.py --data data                  # LightGBM
python baseline.py --data data --model xgboost
python test_baseline.py                         # smoke test, no data needed
```

The script is not yet scored on the competition data.
