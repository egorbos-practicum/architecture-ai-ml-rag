import requests
from bs4 import BeautifulSoup
import json
import time
import os

# Базовый URL вики
BASE_URL = "https://backtothefuture.fandom.com/wiki"

# Список ключевых статей для скачивания
PAGES_TO_FETCH = [
    "Marty_McFly",
    "Emmett_Brown",
    "DeLorean_time_machine",
    "Twin_Pines_Mall",
    "Hill_Valley",
    "Biff_Tannen",
    "George_McFly",
    "Lorraine_Baines",
    "Jennifer_Parker",
    "1955",
    "1985",
    "2015",
    "1885",
    "Flux_capacitor",
    "Hoverboard",
    "Mr._Fusion",
    "Pepsi_Perfect",
    "Cafe_80s",
    "Time_travel",
    "Clock_Tower",
    "Libyan_terrorists",        
    "Hill_Valley_High_School",
    "Gray's_Sports_Almanac",
    "Needles",        
    "Pizza_Hut",        
    "Ronald_Reagan",
    "Einstein",
    "Flying_car",
    "JVC_camcorder",
    "Minute_by_minute_in_Back_to_the_Future",
    "Matchbook",
    "Twin_Pines_Ranch",
    "Ripple_effect"
]

def fetch_page(title):
    """Скачивает и очищает текст статьи."""
    try:
        url = f"{BASE_URL}/{title.replace(' ', '_')}"
        headers = {'User-Agent': 'Mozilla/5.0'}
        resp = requests.get(url, headers=headers, timeout=10)
        resp.raise_for_status()

        soup = BeautifulSoup(resp.content, 'html.parser')
        # Удаляем ненужные элементы: навигация, шаблоны, категории
        for elem in soup.find_all(['nav', 'aside', 'table', 'script', 'style', 'sup']):
            elem.decompose()

        main_content = soup.find('div', {'id': 'mw-content-text'})
        if main_content:
            # Получаем текст, убираем лишние пустые строки
            text = main_content.get_text(separator='\n', strip=True)
            return {'title': title, 'content': text, 'url': url}
        return None
    except Exception as e:
        print(f"Ошибка при загрузке {title}: {e}")
        return None

def main():
    all_documents = []
    for page_title in PAGES_TO_FETCH:
        print(f"Загружаю: {page_title}")
        doc = fetch_page(page_title)
        if doc:
            all_documents.append(doc)
        time.sleep(1)  # Пауза, чтобы не перегружать сервер

    # Сохраняем сырые данные
    os.makedirs('./raw_data', exist_ok=True)
    with open('./raw_data/futurepedia_raw.json', 'w', encoding='utf-8') as f:
        json.dump(all_documents, f, ensure_ascii=False, indent=2)
    print(f"Загружено документов: {len(all_documents)}")
    return all_documents

if __name__ == "__main__":
    main()