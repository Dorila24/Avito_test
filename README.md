# Ранжирование объявлений в поиске Авито

[features.py](features.py) рассчитывает признаки для каждого объявления. В [solve.py](solve.py) функция `predict` обучает три модели LightGBM и усредняет их прогнозы, а `save_predictions` формирует CSV и вызывает упаковщик организаторов.

## Как запустить

Запуск проверен на Python 3.13. Положите в одну папку четыре файла организаторов — `train.csv.gz`, `test.csv.gz`, `sample_submission.csv` и `pack_submission.py`. Оставьте оба файла `.gz` в сжатом виде.

Из корня репозитория выполните команды ниже. Вместо `./data` укажите путь к папке с этими файлами.

```bash
python -m pip install -r requirements.txt
python solve.py "./data" --output-dir result
```

Скрипт выведет NDCG@10 на днях 3–4, заново обучит модели на днях 0–4 и создаст два файла.

- `result/submission.csv` — прогнозы для всех тестовых пар с колонками `search_id,item_id,score`.
- `result/submission-top10.txt` — упакованный ответ. Скопируйте его содержимое целиком в поле ответа на Stepik.
