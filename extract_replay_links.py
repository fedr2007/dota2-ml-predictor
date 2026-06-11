"""
Последовательная версия извлечения ссылок на .dem с OpenDota (1 окно, медленно)
"""

import asyncio
import csv
from playwright.async_api import async_playwright
from tqdm import tqdm


async def get_replay_link(page, match_id: int):
    url = f"https://www.opendota.com/matches/{match_id}"
    try:
        await page.goto(url, timeout=60000, wait_until="domcontentloaded")
        
        # Увеличенное ожидание для полной загрузки страницы
        await page.wait_for_timeout(5000)

        links = await page.eval_on_selector_all("a", "els => els.map(e => e.href)")
        for link in links:
            if ".dem.bz2" in link:
                return match_id, link

    except Exception as e:
        print(f"\n[{match_id}] Ошибка: {e}")

    return match_id, None


async def main():
    with open("datdota-export (1).csv", "r", encoding="utf-8") as f:
        match_ids = [int(row[0]) for row in csv.reader(f) if row and row[0].isdigit()]

    print(f"Найдено {len(match_ids)} Match ID")

    results = []

    async with async_playwright() as p:
        browser = await p.chromium.launch(headless=False)
        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
                       "(KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            viewport={"width": 1366, "height": 768}
        )

        # Одна страница на всё время работы
        page = await context.new_page()

        for match_id in tqdm(match_ids[:2500], desc="Обработка"):
            result = await get_replay_link(page, match_id)
            results.append(result)

            mid, link = result
            if link:
                tqdm.write(f"[{mid}] Найдена ссылка: {link}")
            else:
                tqdm.write(f"[{mid}] Ссылка не найдена")

            # Пауза между запросами чтобы не нагружать сайт
            await asyncio.sleep(3)

        await page.close()
        await browser.close()

    # Сохранение результатов
    with open("replay_links.txt", "w", encoding="utf-8") as f:
        for mid, link in results:
            if link:
                f.write(f"{mid},{link}\n")

    found = len([r for r in results if r[1]])
    print(f"\nСохранено {found} ссылок из {len(results)} обработанных")


if __name__ == "__main__":
    asyncio.run(main())