import torch
from transformers import (AutoTokenizer, AutoConfig, 
                          AutoModelForSequenceClassification, 
                          Trainer, TrainingArguments, 
                          DataCollatorWithPadding)
from typing import List, Dict, Optional
from datasets import Dataset
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from peft import LoraConfig, get_peft_model, TaskType

class BERTClassifier:
    """Класс для работы с BERT моделью для бинарной классификации текста"""
    
    def __init__(self, model_name_or_path: str = "cointegrated/rubert-tiny2", 
                 device: Optional[str] = None,
                 hidden_dropout_prob: float = 0.03):
        self.model_name = model_name_or_path
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.hidden_dropout_prob = hidden_dropout_prob
        self._load_model()

    def _load_model(self) -> None:
        print(f"Загрузка модели из {self.model_name}...")
        
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name, use_fast=True)
        
        config = AutoConfig.from_pretrained(self.model_name)
        config.num_labels = 2
        config.hidden_dropout_prob = self.hidden_dropout_prob
        config.attention_probs_dropout_prob = self.hidden_dropout_prob
        
        self.model = AutoModelForSequenceClassification.from_pretrained(
            self.model_name,
            config=config
        )
        self.model.to(self.device)
        self.model.eval()

    def predict(self, text: str, max_length: int = 64) -> Dict[str, float]:
        """Предсказание для одного текста"""
        inputs = self.tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding='max_length',
            max_length=max_length
        )
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        
        with torch.no_grad():
            outputs = self.model(**inputs)
            logits = outputs.logits
            probabilities = torch.nn.functional.softmax(logits, dim=-1)
            probability = probabilities[0][1].item()
            predicted_class = 1 if probability >= 0.5 else 0
        
        return {"label": predicted_class, "score": probability}
    
    def predict_batch(self, texts: List[str], max_length: int = 64) -> List[Dict[str, float]]:
        """Предсказание для списка текстов"""
        return [self.predict(t, max_length) for t in texts]

    def train_head(self, csv_path: str, text_column: str, label_column: str, 
                   output_dir: str = "./head_model",
                   max_length: int = 64,
                   learning_rate: float = 2e-5,
                   batch_size: int = 16,
                   epochs: int = 2,
                   weight_decay: float = 0.05,
                   train_pooler: bool = True):
 
        df = pd.read_csv(csv_path)
        df[label_column] = df[label_column].astype(int)
        dataset = Dataset.from_pandas(df[[text_column, label_column]])
        
        def tokenize_function(examples):
            return self.tokenizer(
                examples[text_column],
                truncation=True,
                padding='max_length',   
                max_length=max_length
            )
        
        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        tokenized_dataset = tokenized_dataset.rename_column(label_column, "labels")
        
        cols_to_remove = [text_column, '__index_level_0__', 'token_type_ids']
        existing_cols = [c for c in cols_to_remove if c in tokenized_dataset.column_names]
        tokenized_dataset = tokenized_dataset.remove_columns(existing_cols)
        
        split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]
        
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)
        
        for name, param in self.model.base_model.named_parameters():
            param.requires_grad = False
        
        if train_pooler:
            for name, param in self.model.base_model.named_parameters():
                if 'pooler' in name:
                    param.requires_grad = True
                    print(f"Разморожен слой: {name}")
        
        for name, param in self.model.named_parameters():
            if 'classifier' in name:
                param.requires_grad = True
        
        trainable_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"Обучаемых параметров: {trainable_params} из {total_params} ({100*trainable_params/total_params:.2f}%)")
        
        training_args = TrainingArguments(
            output_dir=output_dir,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=weight_decay,
            logging_dir="./logs",
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
        )
        
        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self._compute_metrics,
        )
        
        trainer.train()
        
        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"Модель сохранена в {output_dir}")
        self.model.eval()
    
    @staticmethod
    def _compute_metrics(eval_pred):
        predictions, labels = eval_pred
        preds = predictions.argmax(axis=-1)
        acc = accuracy_score(labels, preds)
        f1 = f1_score(labels, preds)
        return {"accuracy": acc, "f1": f1}

    def train_lora(self, csv_path: str, text_column: str, label_column: str,
                output_dir: str = "./lora_model",
                max_length: int = 64,
                learning_rate: float = 2e-4,
                batch_size: int = 16,
                epochs: int = 3,
                weight_decay: float = 0.05):
     
        df = pd.read_csv(csv_path)
        df[label_column] = df[label_column].astype(int)
        dataset = Dataset.from_pandas(df[[text_column, label_column]])

        def tokenize_function(examples):
            return self.tokenizer(
                examples[text_column],
                truncation=True,
                padding='max_length',   
                max_length=max_length
            )

        tokenized_dataset = dataset.map(tokenize_function, batched=True)
        tokenized_dataset = tokenized_dataset.rename_column(label_column, "labels")

        cols_to_remove = [text_column, '__index_level_0__', 'token_type_ids']
        existing_cols = [c for c in cols_to_remove if c in tokenized_dataset.column_names]
        tokenized_dataset = tokenized_dataset.remove_columns(existing_cols)

        split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
        train_dataset = split_dataset["train"]
        eval_dataset = split_dataset["test"]
        data_collator = DataCollatorWithPadding(tokenizer=self.tokenizer)

        lora_config = LoraConfig(
            task_type=TaskType.SEQ_CLS,
            r=4,                    
            lora_alpha=32,        
            lora_dropout=0.01,      
            target_modules=["query", "value"]  
        )

        self.model = get_peft_model(self.model, lora_config)
        self.model.print_trainable_parameters()  

        training_args = TrainingArguments(
            output_dir=output_dir,
            eval_strategy="epoch",
            save_strategy="epoch",
            learning_rate=learning_rate,
            per_device_train_batch_size=batch_size,
            per_device_eval_batch_size=batch_size,
            num_train_epochs=epochs,
            weight_decay=weight_decay,
            logging_dir="./logs",
            logging_steps=50,
            load_best_model_at_end=True,
            metric_for_best_model="accuracy",
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=eval_dataset,
            data_collator=data_collator,
            compute_metrics=self._compute_metrics,
        )

        trainer.train()

        self.model.save_pretrained(output_dir)
        self.tokenizer.save_pretrained(output_dir)
        print(f"LoRA модель сохранена в {output_dir}")
        self.model.eval()