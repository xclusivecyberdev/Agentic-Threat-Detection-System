"""
scripts/download_data.py — Instructions + helper for CICIDS2017 dataset.
The full dataset requires manual registration at:
  https://www.unb.ca/cic/datasets/ids-2017.html
"""
print("""
CICIDS 2017 Dataset Download Instructions
==========================================
1. Visit: https://www.unb.ca/cic/datasets/ids-2017.html
2. Download the 'GeneratedLabelledFlows.zip' (~400MB)
3. Unzip and place all CSV files into: data/raw/
4. Run: python scripts/preprocess.py

Alternatively, a sample subset is available on Kaggle:
  https://www.kaggle.com/datasets/cicdataset/cicids2017
""")
