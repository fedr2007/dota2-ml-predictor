"""
Максимально устойчивая версия скрипта для OpenDota
"""

import csv
import os
import time
import random
import requests
from tqdm import tqdm
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

INPUT_CSV = "datdota-export (1).csv"
OUTPUT_FOLDER = "replays"
BASE_DELAY = 4.5        # Базовая задержка между запросами
MAX_RETRIES = 5


def create_session():
    session = requests.Session()
    retry_strategy = Retry(
        total=MAX_RETRIES,
        backoff_factor=2,
        status_forcelist=[429, 500, 502, 503, 504],
        allowed_methods=["GET"]
    )
    adapter = HTTPAdapter(max_retries=retry_strategy, pool_connections=5, pool_maxsize=10)
    session.mount("https://", adapter)
    session.headers.update({
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
        "Accept": "application/json",
        "Connection": "keep-alive"
    })
    return session


def get_replay_url(session, match_id):
    url = f"https://api.opendota.com/api/matches/{match_id}"
    try:
        response = session.get(url, timeout=25)
        if response.status_code == 200:
            return response.json().get("replay_url")
        elif response.status_code == 429:
            sleep_time = random.uniform(15, 25)
            print(f"[{match_id}] Rate limit. Спим {sleep_time:.1f}s")
            time.sleep(sleep_time)
    except Exception as e:
        print(f"[{match_id}] Ошибка: {str(e)[:80]}")
    return None


def download_replay(session, match_id, replay_url):
    if not replay_url:
        return False

    filepath = os.path.join(OUTPUT_FOLDER, f"{match_id}.dem")
    if os.path.exists(filepath):
        return True

    try:
        r = session.get(replay_url, stream=True, timeout=90)
        if r.status_code == 200:
            with open(filepath, "wb") as f:
                for chunk in r.iter_content(chunk_size=16384):
                    f.write(chunk)
            return True
    except Exception as e:
        print(f"[{match_id}] Ошибка скачивания: {e}")
    return False


def main():
    os.makedirs(OUTPUT_FOLDER, exist_ok=True)
    session = create_session()

    match_ids = []
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        for row in csv.reader(f):
            if row and row[0].isdigit():
                match_ids.append(int(row[0]))

    print(f"Найдено {len(match_ids)} Match ID\n")

    success = 0
    for match_id in tqdm(match_ids, desc="Обработка"):
        replay_url = get_replay_url(session, match_id)
        if replay_url:
            if download_replay(session, match_id, replay_url):
                success += 1

        # Случайная задержка + базовая
        delay = BASE_DELAY + random.uniform(0, 3)
        time.sleep(delay)

    print(f"\nГотово! Успешно обработано: {success}/{len(match_ids)}")


if __name__ == "__main__":
    main()
