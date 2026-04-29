import pandas as pd

POSITIVE_PATH = "data/positive.csv"   
NEGATIVE_PATH = "data/negative.csv"   

positive = pd.read_csv(POSITIVE_PATH)
positive = positive[['ttext', 'ttype']]  

negative = pd.read_csv(NEGATIVE_PATH)
negative = negative[['ttext', 'ttype']]
negative['ttype'] = negative['ttype'].replace(-1, 0)   

df = pd.concat([positive, negative], ignore_index=True)

df.rename(columns={'ttext': 'text', 'ttype': 'label'}, inplace=True)

df = df.sample(frac=1, random_state=42).reset_index(drop=True)

df.to_csv("data/binary_dataset.csv", index=False)