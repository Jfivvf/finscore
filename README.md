# FinScore
Мультиагентная система скоринга финансовых активов (MOEX) на GigaChat + LangGraph.

## Запуск
```bash
pip install -r requirements.txt
pip install pypdf                 # только если кладёте PDF-отчёты в data/reports
streamlit run app.py              # ключ GigaChat вводится в боковой панели
```
Ключ (Authorization key из кабинета developers.sber.ru) хранится только в памяти сессии. `AUTH_KEY` в `.env`
нужен лишь для разработки и CLI (`main.py`, `eval/run_pipeline.py`). Шаблон: `.env.example`.

## Данные
- **Рынок:** `src/market.py` — дневные свечи MOEX (`period="1D"`), RSI/SMA/волатильность/просадка. Один и тот же код
  использует quant-агент и график в `app.py`, поэтому цифры над графиком и график не расходятся.
- **Документы (RAG):** `src/rag.py` — чанкинг + BM25 по файлам `data/reports/*.txt|md|pdf`. Агент данных
  (`agents/data_agent.py`) возвращает куски дословно, с именем файла и страницей. Сейчас там демо-заглушка
  `_demo_stub.txt` — для защиты замените реальными отчётами МСФО.

## Метрики (воспроизведение)
| Метрика | Команда | Нужно |
|---|---|---|
| RAG Retrieval Precision@k, Hit rate, MRR | `python -m eval.run_rag` | ничего (офлайн) |
| Tool Call Execution Rate + сверка цены с MOEX ISS | `python -m eval.run_tools` | сеть |
| Faithfulness итогового ответа, точность маршрута, токены, время | `python -m eval.run_pipeline` | сеть + ключ |
| Качество судьи (accuracy, воспроизводимость, faithfulness) | `python -m eval.run_eval --runs 5` | сеть + ключ |

Отчёты пишутся в `eval/*_report.md`. Тесты: `pytest`.

## Известные ограничения
- RAG-замер в репозитории сделан на синтетическом корпусе (`eval/rag_corpus`) — он проверяет механизм, но не качество
  на реальных МСФО. Нужен размеченный набор по реальным отчётам.
- Поиск лексический (BM25): вопрос «сотрудники» не находит текст про «персонал».
