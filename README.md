# Dota 2 ML Predictor — Инструкция

## Структура проекта

```
dota2_dataset/
├── CombatLogDataset.java   ← Java парсер реплеев
├── train.py                ← обучение модели
├── gsi_server.py           ← live сервер (GSI)
├── predict.py              ← анализ .dem файла
├── merge.py                ← слияние CSV файлов
├── fetch_hero_stats.py     ← скачать hero_meta.csv (разовый)
├── hero_meta.csv           ← роли/атрибуты героев
├── hero2idx.pkl            ← словарь героев (авто)
├── scaler.pkl              ← нормализатор (авто)
├── best_model.pth          ← обученная LSTM модель (авто)
├── xgb_model.pkl           ← XGBoost модель (авто)
├── clarity/                ← Clarity 4.0.1 JAR
└── replays/                ← .dem файлы + _dataset.csv + full_dataset.csv
```

---

## Быстрый старт

### 1. Live предсказание через GSI

```bash
python gsi_server.py
```

Открыть браузер: `http://127.0.0.1:5000/status`

Требования:
- CFG файл в `D:\STEAM\steamapps\common\dota 2 beta\game\dota\cfg\gamestate_integration\`
- Dota 2 запущена с параметром `-gamestateintegration`

### 2. Анализ конкретного реплея

```bash
python predict.py replays/8657450979.dem
```

### 3. Парсинг новых реплеев

```bash
# Один файл
javac -cp "clarity/build/libs/clarity-4.0.1-all.jar" CombatLogDataset.java
java -Xmx4g -cp "clarity/build/libs/clarity-4.0.1-all.jar;." CombatLogDataset replays 30

# Объединить все CSV
python merge.py
```

### 4. Переобучение модели

```bash
python train.py
```

После переобучения перезапустить `gsi_server.py`.

---

## Параметры модели (train.py)

| Параметр | Значение | Описание |
|---|---|---|
| MAX_GAME_TIME | 600 | Кап данных (10 мин) |
| MIN_MATCH_DUR | 900 | Минимальная длина матча (15 мин) |
| HIDDEN | 128 | Размер LSTM |
| LAYERS | 1 | Слои LSTM |
| DROPOUT | 0.4 | Регуляризация |
| EMBED_DIM | 8 | Размер hero embedding |
| EPOCHS | 150 | Максимум эпох |
| PATIENCE | 25 | Early stopping |

---

## Параметры сервера (gsi_server.py)

| Параметр | Значение | Описание |
|---|---|---|
| ANALYSIS_CAP | 600 | До какой минуты анализ (10 мин) |
| SNAP_INTERVAL | 30 | Интервал снепшотов (сек) |
| PORT | 5000 | Порт сервера |

После ANALYSIS_CAP модель продолжает работать с пометкой "extrapolating".

---

## Фичи модели

### Статистика игроков (на команду, × 3 = rad/dire/diff)
- `health_pct`, `mana_pct` — здоровье и мана
- `level`, `kills`, `deaths`, `assists` — боевые показатели
- `last_hits`, `denies` — фарм крипов
- `net_worth`, `total_earned_gold`, `reliable_gold`, `unreliable_gold` — золото
- `xp`, `gpm`, `xpm` — опыт и темп
- `hero_damage`, `tower_damage`, `healing_done` — урон
- `observer_wards`, `sentry_wards` — варды
- `roshans_killed`, `smokes_used`, `tp_used`, `buybacks` — действия
- `respawn_time` — время возрождения

### Роли героев (на команду, × 3 = rad/dire/diff)
- `is_carry`, `is_support`, `is_initiator`, `is_pusher` — роли
- `is_nuker`, `is_escape`, `is_durable`, `is_jungler` — роли
- `late_game_score`, `early_game_score` — фаза силы героя
- `attr_int` — основной атрибут (0=agi, 1=str, 2=int, 3=all)

### Hero Embeddings
- 10 героев (5 Radiant + 5 Dire) × 8 dims → обучаемые векторы

---

## Архитектура модели

```
Hero Embeddings (10 × 8) → Linear(80, 64) → ReLU → hero_vec(64)
Stat Sequence (T × 108)  → LSTM(128)       → stat_vec(128)
Concat [stat_vec, hero_vec] → Linear(192, 64) → ReLU → Linear(64, 32) → ReLU → Linear(32, 1) → Sigmoid
```

---

## Результаты обучения

| Метрика | Значение |
|---|---|
| Датасет | 1534 матча (>15 мин), cap 10 мин |
| После аугментации | 3068 матчей |
| LSTM accuracy | 88.5% |
| XGBoost accuracy | 88.1% |
| Net worth baseline | 86.6% |
| Train/Test split | 85% / 15% (по match_id) |

---

## Известные ограничения

1. **Все матчи из патча 7.39** — нет вариативности по патчам
2. **Модель обучена на про матчах** — comebacks в про матчах чаще чем в пабликах
3. **GSI не даёт все данные** — `smokes_used`, `tp_used`, `roshans_killed` = 0 в live режиме
4. **После 10 минут** — модель экстраполирует, точность снижается

---

## Команды компиляции Java

```bash
# Компиляция
javac -cp "clarity/build/libs/clarity-4.0.1-all.jar" CombatLogDataset.java

# Парсинг папки replays с интервалом 30 сек
java -Xmx16g -cp "clarity/build/libs/clarity-4.0.1-all.jar;." CombatLogDataset replays 30

# Парсинг одного файла
java -Xmx16g -cp "clarity/build/libs/clarity-4.0.1-all.jar;." CombatLogDataset replays/8584125715.dem 30
```
