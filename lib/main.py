from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import time
from typing import Optional

from lib.dto import TextClassificationRequest, TextClassificationResponse
from lib.models.bert_model import BERTClassifier

# Инициализация FastAPI приложения
app = FastAPI(
    title="BERT Binary Classification API",
    description="API для бинарной классификации текста на основе BERT модели",
    version="1.0.0"
)

# Настройка CORS
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Инициализация модели (можно вынести в отдельную функцию для ленивой загрузки)
bert_model: Optional[BERTClassifier] = None


@app.on_event("startup")
async def startup_event():
    """Инициализация модели при запуске приложения"""
    global bert_model
    # Здесь можно указать конкретную модель
    # Например: "cointegrated/rubert-base-cased-nli-threeway" для русских текстов
    # или "distilbert-base-uncased-finetuned-sst-2-english" для английских
    model_path = "models/head_model"   
    bert_model = BERTClassifier(model_name_or_path=model_path)   

@app.get("/health")
async def health_check():
    """Проверка здоровья API"""
    return {"status": "healthy", "model_loaded": bert_model is not None}


@app.post("/classify", response_model=TextClassificationResponse)
async def classify_text(request: TextClassificationRequest):
    """
    Эндпоинт для бинарной классификации текста
    
    Args:
        request: Запрос с текстом для классификации
        
    Returns:
        Результаты бинарной классификации
    """
    if bert_model is None:
        raise HTTPException(status_code=503, detail="Model is not loaded")
    
    try:
        start_time = time.time()
        
        # Получение предсказания (бинарная классификация)
        prediction = bert_model.predict(request.text)
        
        processing_time = time.time() - start_time
        
        # Формирование ответа
        response = TextClassificationResponse(
            text=request.text,
            predictions=[
                {"label": str(prediction["label"]), "score": prediction["score"]}
            ],
            processing_time=processing_time
        )
        
        return response
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Error during classification: {str(e)}")


@app.get("/")
async def root():
    """Корневой эндпоинт"""
    return {
        "message": "BERT Binary Classification API",
        "docs": "/docs",
        "health": "/health"
    }

