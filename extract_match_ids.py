"""
Простой скрипт для извлечения Match ID из CSV
"""

import csv

INPUT_CSV = "datdota-export (1).csv"
OUTPUT_FILE = "match_ids.txt"

def main():
    match_ids = []
    
    with open(INPUT_CSV, "r", encoding="utf-8") as f:
        reader = csv.reader(f)
        for row in reader:
            if row and row[0].isdigit():
                match_ids.append(row[0])
    
    # Убираем дубликаты, сохраняя порядок
    seen = set()
    unique_ids = []
    for mid in match_ids:
        if mid not in seen:
            seen.add(mid)
            unique_ids.append(mid)
    
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for mid in unique_ids:
            f.write(mid + "\n")
    
    print(f"Извлечено {len(unique_ids)} уникальных Match ID")
    print(f"Сохранено в {OUTPUT_FILE}")

if __name__ == "__main__":
    main()
