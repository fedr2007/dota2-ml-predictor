"""
Улучшенный скрипт сбора Match ID с DatDota (с защитой от ботов)
"""

import asyncio
import random
from playwright.async_api import async_playwright
import re


async def scrape_pro_match_ids():
    async with async_playwright() as p:
        browser = await p.chromium.launch(
            headless=False,
            args=[
                "--disable-blink-features=AutomationControlled",
                "--no-sandbox",
                "--disable-setuid-sandbox",
            ]
        )

        context = await browser.new_context(
            user_agent="Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36",
            viewport={"width": 1920, "height": 1080},
            locale="en-US",
        )

        page = await context.new_page()

        print("Открываем страницу DatDota pro matches...")

        await page.goto("https://datdota.com/matches#pro", timeout=90000)

        # Случайная задержка, имитирующая человека
        await page.wait_for_timeout(random.randint(4000, 8000))

        print("Ожидаем загрузку таблицы...")

        try:
            await page.wait_for_selector("table", timeout=45000)
        except:
            print("Таблица не найдена. Возможно, сработала защита.")
            await browser.close()
            return []

        # Дополнительная задержка
        await page.wait_for_timeout(random.randint(3000, 6000))

        content = await page.content()

        # Ищем Match ID
        match_ids = re.findall(r'/matches/(\d+)', content)
        match_ids = list(set(match_ids))

        print(f"Найдено {len(match_ids)} уникальных Match ID")

        with open("pro_match_ids.txt", "w") as f:
            for mid in match_ids:
                f.write(mid + "\n")

        print("Match ID сохранены в pro_match_ids.txt")

        await browser.close()
        return match_ids


if __name__ == "__main__":
    asyncio.run(scrape_pro_match_ids())
