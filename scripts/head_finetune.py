import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.models.bert_model import BERTClassifier

model = BERTClassifier(
    model_name_or_path="cointegrated/rubert-tiny2",
    hidden_dropout_prob=0.03
)

model.train_head(
    csv_path="data/binary_dataset.csv",
    text_column="text",
    label_column="label",
    output_dir="models/head_model",
    max_length=64,          
    learning_rate=2e-5,    
    batch_size=16,         
    epochs=2,               
    weight_decay=0.05,      
    train_pooler=True       
)