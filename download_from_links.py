"""
Быстрое скачивание .dem файлов по списку ссылок
С параллельностью, повторными попытками, лимитом и распаковкой
"""

import os
import bz2
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from tqdm import tqdm

CHUNK_SIZE = 8192 * 16
WORKERS = 8
RETRIES = 3
TIMEOUT = 60


def download_file(url: str, filepath: str, match_id: str) -> tuple[str, bool, str | None]:
    """Скачивает файл с повторными попытками."""
    if os.path.exists(filepath):
        return match_id, True, filepath

    for attempt in range(RETRIES):
        try:
            with requests.get(url, stream=True, timeout=TIMEOUT) as r:
                if r.status_code != 200:
                    continue

                total = int(r.headers.get("content-length", 0))

                with open(filepath, "wb") as f, tqdm(
                    desc=f"⬇ {match_id}",
                    total=total,
                    unit="B",
                    unit_scale=True,
                    unit_divisor=1024,
                    leave=False,
                ) as bar:
                    for chunk in r.iter_content(chunk_size=CHUNK_SIZE):
                        if chunk:
                            f.write(chunk)
                            bar.update(len(chunk))

                return match_id, True, filepath

        except Exception:
            if os.path.exists(filepath):
                os.remove(filepath)
            continue

    return match_id, False, None


def decompress_bz2(filepath: str, keep_original: bool = False) -> bool:
    """Распаковывает .bz2 файл."""
    if not filepath.endswith(".bz2"):
        return True

    output_path = filepath[:-4]  # убираем .bz2

    if os.path.exists(output_path):
        return True

    try:
        with bz2.open(filepath, "rb") as f_in:
            with open(output_path, "wb") as f_out:
                # Читаем и пишем чанками для больших файлов
                while True:
                    chunk = f_in.read(CHUNK_SIZE)
                    if not chunk:
                        break
                    f_out.write(chunk)

        if not keep_original:
            os.remove(filepath)

        return True

    except Exception as e:
        print(f"❌ Ошибка распаковки {filepath}: {e}")
        if os.path.exists(output_path):
            os.remove(output_path)
        return False


def download_and_extract(
    url: str, 
    filepath: str, 
    match_id: str, 
    extract: bool,
    keep_bz2: bool
) -> tuple[str, bool]:
    """Скачивает и опционально распаковывает файл."""
    
    match_id, ok, path = download_file(url, filepath, match_id)
    
    if not ok or not path:
        return match_id, False

    if extract:
        if not decompress_bz2(path, keep_original=keep_bz2):
            return match_id, False

    return match_id, True


def main():
    parser = argparse.ArgumentParser(description="Скачивание .dem реплеев")
    parser.add_argument("-i", "--input", default="replay_links.txt", help="Входной файл")
    parser.add_argument("-o", "--output", default="replays", help="Папка для сохранения")
    parser.add_argument("-l", "--limit", type=int, default=None, help="Сколько файлов скачать")
    parser.add_argument("-s", "--skip", type=int, default=0, help="Сколько пропустить")
    parser.add_argument("-w", "--workers", type=int, default=WORKERS, help="Потоков")
    parser.add_argument("-x", "--extract", action="store_true", help="Распаковать .bz2")
    parser.add_argument("-k", "--keep", action="store_true", help="Оставить .bz2 после распаковки")
    args = parser.parse_args()

    os.makedirs(args.output, exist_ok=True)

    # Читаем ссылки
    if not os.path.exists(args.input):
        print(f"❌ Файл {args.input} не найден!")
        return

    with open(args.input, "r", encoding="utf-8") as f:
        lines = [line.strip() for line in f if line.strip() and not line.startswith("#")]

    # Применяем skip и limit
    lines = lines[args.skip:]
    if args.limit:
        lines = lines[:args.limit]

    print(f"📦 Файлов: {len(lines)} | Потоков: {args.workers} | Распаковка: {'да' if args.extract else 'нет'}\n")

    # Подготавливаем задачи
    tasks = []
    for line in lines:
        try:
            match_id, url = line.split(",", 1)
            filepath = os.path.join(args.output, f"{match_id.strip()}.dem.bz2")
            tasks.append((url.strip(), filepath, match_id.strip()))
        except ValueError:
            print(f"⚠ Неверный формат: {line}")

    # Параллельное скачивание
    success = 0
    failed = []

    with ThreadPoolExecutor(max_workers=args.workers) as executor:
        futures = {
            executor.submit(
                download_and_extract, 
                url, path, mid, 
                args.extract, args.keep
            ): mid
            for url, path, mid in tasks
        }

        with tqdm(total=len(futures), desc="📥 Прогресс", unit="файл") as pbar:
            for future in as_completed(futures):
                match_id, ok = future.result()
                if ok:
                    success += 1
                else:
                    failed.append(match_id)
                pbar.update(1)

    # Итоги
    print(f"\n{'='*50}")
    print(f"✅ Успешно: {success}/{len(tasks)}")

    if failed:
        print(f"❌ Ошибки ({len(failed)}): {', '.join(failed[:10])}", end="")
        if len(failed) > 10:
            print(f" и ещё {len(failed) - 10}...")
        else:
            print()

    print(f"📁 Папка: {os.path.abspath(args.output)}")
    print(f"{'='*50}")


if __name__ == "__main__":
    main()