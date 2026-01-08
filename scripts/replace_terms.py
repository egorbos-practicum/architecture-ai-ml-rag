import json
import os

def load_and_replace(docs_path, terms_map_path):
    with open(docs_path, 'r', encoding='utf-8') as f:
        documents = json.load(f)
    with open(terms_map_path, 'r', encoding='utf-8') as f:
        replacements = json.load(f)

    # Сортируем замены по длине (от длинных к коротким), чтобы избежать вложенных замен
    sorted_replacements = sorted(replacements.items(), key=lambda x: len(x[0]), reverse=True)

    for doc in documents:
        original_content = doc["content"]
        modified_content = original_content
        for original, new in sorted_replacements:
            modified_content = modified_content.replace(original, new)
        doc["content"] = modified_content

    # Сохраняем обработанную базу знаний
    os.makedirs('./knowledge_base', exist_ok=True)
    for doc in documents:
        # Создаем безопасное имя файла
        safe_title = "".join(c if c.isalnum() else "_" for c in doc["title"])
        filepath = f"./knowledge_base/{safe_title}.txt"
        with open(filepath, 'w', encoding='utf-8') as f:
            f.write(doc["content"])

    print(f"Обработано и сохранено документов: {len(documents)}")
    return documents

if __name__ == "__main__":
    load_and_replace('./raw_data/futurepedia_raw.json', './terms_map.json')