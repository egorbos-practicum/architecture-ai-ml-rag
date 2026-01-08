import os
import sys
from pathlib import Path
from langchain.document_loaders import TextLoader, DirectoryLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.vectorstores import Chroma
from langchain_huggingface import HuggingFaceEmbeddings
import shutil
import torch

def create_index():
    print("=" * 60)
    print("СОЗДАНИЕ ВЕКТОРНОГО ИНДЕКСА")
    print("=" * 60)
    
    # 1. Настройки
    KNOWLEDGE_BASE_PATH = "./knowledge_base"
    PERSIST_DIRECTORY = "./chroma_db"
    EMBEDDING_MODEL = "sentence-transformers/all-mpnet-base-v2"
    COLLECTION_NAME = "futurepedia_knowledge"
    
    # 2. Проверка исходных данных
    print("1. Проверка исходных данных...")
    if not os.path.exists(KNOWLEDGE_BASE_PATH):
        print(f"❌ Папка {KNOWLEDGE_BASE_PATH} не существует!")
        return False
    
    files = list(Path(KNOWLEDGE_BASE_PATH).glob("*.txt"))
    if not files:
        print(f"❌ В папке {KNOWLEDGE_BASE_PATH} нет .txt файлов!")
        return False
    
    print(f"✅ Найдено файлов: {len(files)}")
    
    # Показываем первые 3 файла
    print("\nПримеры файлов:")
    for i, file in enumerate(files[:3]):
        print(f"  {i+1}. {file.name}")    
    
    # 3. Загрузка документов
    print("\n3. Загрузка документов...")
    documents = []
    
    for file_path in files:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            
            if len(content.strip()) < 10:  # Пропускаем пустые файлы
                print(f"  ⚠️  Пропущен (пустой): {file_path.name}")
                continue
                
            from langchain.schema import Document
            doc = Document(
                page_content=content,
                metadata={
                    "source": str(file_path.name),
                    "title": file_path.stem
                }
            )
            documents.append(doc)
            print(f"  ✓ Загружен: {file_path.name} ({len(content)} символов)")
            
        except Exception as e:
            print(f"  ✗ Ошибка загрузки {file_path.name}: {e}")
    
    if not documents:
        print("❌ Нет документов для обработки!")
        return False
    
    print(f"✅ Загружено документов: {len(documents)}")
    
    # 4. Разбивка на чанки
    print("\n4. Разбивка на чанки...")
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=100,
        length_function=len,
        separators=["\n\n", "\n", ". ", "! ", "? ", "; ", ", ", " ", ""]
    )
    
    chunks = text_splitter.split_documents(documents)
    print(f"✅ Создано чанков: {len(chunks)}")
    
    if not chunks:
        print("❌ Нет чанков для индексации!")
        return False
    
    # 5. Создание эмбеддингов
    print("\n5. Инициализация модели эмбеддингов...")
    try:
        if torch.backends.mps.is_available():
            device = 'mps'
            print("Использование MPS для ускорения")
        else:
            device = 'cpu'
            print("MPS не доступен, используем CPU")
        
        embeddings = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={'device': device},
            encode_kwargs={
                'normalize_embeddings': True
            }
        )
        print("✅ Модель эмбеддингов загружена")
    except Exception as e:
        print(f"❌ Ошибка загрузки модели: {e}")
        return False
    
    # 6. Создание индекса
    print("\n6. Создание векторного индекса...")
    try:
        vector_store = Chroma.from_documents(
            documents=chunks,
            embedding=embeddings,
            persist_directory=PERSIST_DIRECTORY,
            collection_name=COLLECTION_NAME
        )
        
        print(f"✅ Индекс создан и сохранен в: {PERSIST_DIRECTORY}")
        
    except Exception as e:
        print(f"❌ Ошибка создания индекса: {e}")
        import traceback
        traceback.print_exc()
        return False
    
    # 7. Проверка индекса
    print("\n7. Проверка созданного индекса...")
    try:
        # Простая проверка - загружаем и считаем
        from chromadb import PersistentClient
        
        client = PersistentClient(path=PERSIST_DIRECTORY)
        collection = client.get_collection(COLLECTION_NAME)
        count = collection.count()
        
        print(f"✅ В индексе векторов: {count}")
        
        if count == 0:
            print("❌ Индекс создан, но пуст!")
            return False
        
        # Простой тестовый поиск
        print("\n8. Тестовый поиск...")
        
        # Создаем простую функцию поиска
        test_embeddings = embeddings.embed_query("test")
        
        results = collection.query(
            query_embeddings=[test_embeddings],
            n_results=50
        )
        
        if results and results['documents']:
            print("✅ Поиск работает!")
            print(f"  Найдено документов: {len(results['documents'][0])}")
            
            # Ищем по ключевым словам
            print("\nПоиск по ключевым словам:")
            keywords = ["Tempus", "Chronos", "Quantum", "ChronoCruiser"]
            
            for keyword in keywords:
                # Простой текстовый поиск
                all_docs = collection.get()
                found = False
                
                if all_docs and 'documents' in all_docs:
                    for doc in all_docs['documents']:
                        if keyword.lower() in doc.lower():
                            found = True
                            break
                
                if found:
                    print(f"  ✅ '{keyword}' найден в индексе")
                else:
                    print(f"  ❌ '{keyword}' не найден")
        
        return True
        
    except Exception as e:
        print(f"❌ Ошибка проверки: {e}")
        # Все равно возвращаем True, если индекс создан
        return True

if __name__ == "__main__":
    success = create_index()
    
    print("\n" + "=" * 60)
    if success:
        print("✅ ИНДЕКС СОЗДАН!")
    else:
        print("❌ СОЗДАНИЕ ИНДЕКСА ПРОВАЛИЛОСЬ")
    print("=" * 60)