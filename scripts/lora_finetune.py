import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from lib.models.bert_model import BERTClassifier

model = BERTClassifier(model_name_or_path="cointegrated/rubert-tiny2")

model.train_lora(
    csv_path="data/binary_dataset.csv",
    text_column="text",        
    label_column="label",
    output_dir="models/lora_model",
    max_length=64,          
    learning_rate=2e-4,         
    batch_size=16,
    epochs=3,
    weight_decay=0.05
)