[![Review Assignment Due Date](https://classroom.github.com/assets/deadline-readme-button-22041afd0340ce965d47ae6ef1cefeee28c7c493a6346c4f15d667ab976d596c.svg)](https://classroom.github.com/a/kOqwghv0)
# ML Project — Генерация описания товара

**Студент:** Голуб Владислав Витальевич  
**Группа:** БИВ231

## Коротко о проекте

- Задача: генерация `DESCRIPTION` по `TITLE`.
- Датасет: [Ateeqq/Amazon-Product-Description](https://huggingface.co/datasets/Ateeqq/Amazon-Product-Description).
- Метрики CP1: BLEU, ROUGE-L.

## Структура репозитория

```text
.
├── data/
│   ├── raw/                         # исходные данные
│   └── processed/                   # результаты preprocessing и экспериментов
├── models/                          # локальные кэши моделей
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_baseline.ipynb
│   └── 03_experiments.ipynb
├── report/
│   ├── report.md
│   └── images/
├── src/
│   ├── preprocessing.py
│   └── modeling.py
├── tests/
│   └── test.py
├── requirements.txt
├── run_cp1.py
└── README.md
```

## Как запускать

```bash
pip install -r requirements.txt
```

Запуск через ноутбуки (интерактивно):

1. `notebooks/01_eda.ipynb`
2. `notebooks/02_baseline.ipynb`
3. `notebooks/03_experiments.ipynb`

Неинтерактивный запуск через CLI:

```bash
python run_cp1.py --sample-size 12000 --num-train-epochs 1 --max-train-samples 1200 --max-val-samples 400 --max-test-samples 400
```

Флаги `run_cp1.py`:

- `--sample-size` — размер исходной выборки из датасета.
- `--num-train-epochs` — количество эпох обучения.
- `--max-train-samples` — лимит примеров для train.
- `--max-val-samples` — лимит примеров для validation.
- `--max-test-samples` — лимит примеров для test.
- `--models` — список моделей для запуска (например: `--models flan_t5_small t5_small`).
- `--disable-lora` — отключить LoRA и использовать полный fine-tuning.
- `--output-dir` — директория сохранения артефактов.
- `--local-data-path` — путь к локальному CSV (если нужен нестандартный путь).

## Примечание

Если нужно ускорить проверку на слабой машине, уменьшайте `sample_size` и `max_*_samples` в первой код-ячейке ноутбуков `02_baseline.ipynb` и `03_experiments.ipynb`.
