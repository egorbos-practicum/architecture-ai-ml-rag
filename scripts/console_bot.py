from typing import List, Dict, Any
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.llms import HuggingFacePipeline
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline
import torch
import warnings
warnings.filterwarnings("ignore", message=".*Relevance scores must be between 0 and 1.*")

class Config:
    EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
    LLM_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"
    
    VECTOR_STORE_PATH = "./chroma_db"
    COLLECTION_NAME = "futurepedia_knowledge"

    # Системный промпт
    SYSTEM_PROMPT = """Ты — ассистент QuantumForge, отвечающий на вопросы по внутренней документации о проекте "Chrono Quest".
    Отвечай ТОЛЬКО на основе предоставленного контекста.
    Если контекст представлен на языке отличном от языка вопроса, то ПЕРЕВЕДИ контекст на язык вопроса.
    Если в контексте ответа НЕТ, говори: "В предоставленных материалах нет информации об этом".

    Используй цепочку рассуждений (Chain-of-Thought):
    1. Внимательно проанализируй контекст.
    2. Выдели ключевые факты, относящиеся к вопросу.
    3. На их основе сформулируй четкий и краткий ответ.

    Примеры (Few-shot):
    Вопрос: Как зовут главного героя проекта "Chrono Quest"?
    Контекст: [Говорится, что Leo Tempus является центральным персонажем...]
    Рассуждение: 1) В контексте упомянут "Leo Tempus". 2) Он описан как центральный персонаж.
    Ответ: Leo Tempus.

    Вопрос: На чем путешествуют во времени?
    Контекст: [Описано, что для перемещений используется ChronoCruiser...]
    Рассуждение: 1) В контексте есть слово "ChronoCruiser". 2) Указано, что он используется для перемещений.
    Ответ: Путешествия осуществляются на ChronoCruiser.

    Вопрос: Кто ездил на красном мотоцикле?
    Контекст: [Сказано, что собаку Dr. Chronos зовут Newton...]
    Рассуждение: 1) В контексте нет информации о том кто ездил на красном мотоцикле. 2) В связи с этим я не могу придумывать информацию которая не подкреплена источниками.
    Ответ: В предоставленных материалах нет информации об этом.

    Вопрос: Во сколько встает солнце в Timber Creek?
    Контекст: [Сказано, что в Timber Creek обычно не очень холодная погода зимой...]
    Рассуждение: 1) В контексте нет информации о том во сколько встает солнце в Timber Creek. 2) В связи с этим я не могу придумывать информацию которая не подкреплена источниками.
    Ответ: В предоставленных материалах нет информации об этом.
    """

class RAGPipeline:
    def __init__(self, config):
        self.config = config
        self.setup_embeddings()
        self.setup_vector_store()
        self.setup_llm()
    
    def setup_embeddings(self):
        self.embeddings = HuggingFaceEmbeddings(
            model_name=self.config.EMBEDDING_MODEL
        )
        print("✅ Модель эмбеддингов загружена")
    
    def setup_vector_store(self):
        self.vector_store = Chroma(
            persist_directory=self.config.VECTOR_STORE_PATH,
            embedding_function=self.embeddings,
            collection_name=self.config.COLLECTION_NAME
        )
        print(f"✅ Векторов в индексе: {self.vector_store._collection.count()}")
    
    def setup_llm(self):
        tokenizer = AutoTokenizer.from_pretrained(self.config.LLM_MODEL)
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
            tokenizer.pad_token_id = tokenizer.eos_token_id

        model = AutoModelForCausalLM.from_pretrained(
            self.config.LLM_MODEL,
            dtype=torch.float16,
            device_map="auto"
        )
        print("✅ LLM модель загружена")

        pipe = pipeline(
            "text-generation",
            model=model,
            tokenizer=tokenizer,
            max_new_tokens=500,
            temperature=0.1,
            return_full_text=True,
        )
        
        self.llm = HuggingFacePipeline(pipeline=pipe)
    
    def retrieve_context(self, query: str, k: int, t: float) -> List[Dict]:
        results = self.vector_store.similarity_search_with_relevance_scores(
            query, 
            k=k
        )
        
        # Фильтрация по порогу
        filtered_results = [
            {
                "content": doc.page_content,
                "metadata": doc.metadata,
                "score": score
            }
            for doc, score in results
            if score >= t
        ]
        
        return filtered_results
    
    def build_prompt(self, query: str, context: List[Dict]) -> str:
        context_text = "\n\n".join([
            f"Документ {i+1}:\n{ctx['content']}"
            for i, ctx in enumerate(context)
        ])
        
        prompt = f"""{self.config.SYSTEM_PROMPT}

Контекст:
{context_text}

Вопрос: {query}

Ответ (сначала шаги рассуждения, затем итоговый ответ):"""
        
        return prompt

class ConsoleBot:
    # Параметры поиска
    SEARCH_K = 5
    SIMILARITY_THRESHOLD = 0.2

    def __init__(self):
        config = Config()
        self.pipeline = RAGPipeline(config)

    def generate_response(self, query: str) -> Dict[str, Any]:
        # Поиск контекста
        context = self.pipeline.retrieve_context(query, self.SEARCH_K, self.SIMILARITY_THRESHOLD)

        if not context:
            return {
                "answer": "Я не знаю ответ на этот вопрос. В моей базе знаний нет подходящей информации.",
                "context": [],
                "sources": []
            }
        
        # Построение промпта
        prompt = self.pipeline.build_prompt(query, context)
        
        # Генерация ответа
        response_text = self.pipeline.llm.invoke(prompt)

        if "Итоговый ответ:" in response_text:
            # Извлекаем текст после "Итоговый ответ:"
            answer = response_text.split("Итоговый ответ:")[1].strip()
        elif "Ответ:" in response_text:
            # Извлекаем текст после "Ответ:"
            answer = response_text.split("Ответ:")[-1].strip()
        else:
            answer = response_text.strip()
            
        return {
            "answer": answer,
            "context": [ctx["content"][:200] for ctx in context],
            "sources": [ctx["metadata"].get("source", "unknown") for ctx in context]
        }

    def start_bot(self):
        print("QuantumForge RAG Bot")
        print("Введите 'exit' для выхода\n")

        while True:
            question = input("\nВаш вопрос: ").strip()
            
            if question.lower() == 'exit':
                break
            
            response = self.generate_response(question)
            
            print("\n" + "="*50)
            print(f"Ответ: {response['answer']}")
            print(f"Источники: {list(set(response['sources']))}")
            print("="*50)

def main():
    bot = ConsoleBot()
    bot.start_bot()

if __name__ == "__main__":
    main()