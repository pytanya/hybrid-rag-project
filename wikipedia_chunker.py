#!/usr/bin/env python3
"""
wikipedia_chunker.py -- очистка и чанкинг Wikipedia-статей.

Модуль для:
  - Парсинга сырых .txt файлов Wikipedia (удаление HTML/навигационного мусора)
  - Разбиения текста на перекрывающиеся чанки по словам
  - Сохранения результата в JSON для загрузки в ChromaDB
"""

import json
import os
import re
import sys
from typing import Dict, List, Set

# Настройка stdout для Windows cp1251
if sys.platform == "win32":
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")

# ═══════════════════════════════════════════════════════════════════════
# 1c. Маппинг filename -> entity_id
# ═══════════════════════════════════════════════════════════════════════

FILENAME_TO_ENTITY_ID: Dict[str, str] = {
    "einstein": "Эйнштейн_Альберт",
    "bor": "Бор_Нильс",
    "plank": "Планк_Макс",
    "newton": "Ньютон_Исаак",
    "galilei": "Галилей_Галилео",
    "curie": "Кюри_Мария",
    "mendeleev": "Менделеев_Дмитрий",
    "darwin": "Дарвин_Чарльз",
    "pavlov": "Павлов_Иван",
    "fleming": "Флеминг_Александр",
    "tesla": "Тесла_Никола",
    "landau": "Ландау_Лев",
    "kovalevskaya": "Ковалевская_Софья",
    "oppenheimer": "Оппенгеймер_Роберт",
    "heisenberg": "Гейзенберг_Вернер",
    "theory_of_relativity": "Теория_относительности",
    "quantum_mechanics": "Квантовая_механика",
    "newton_laws": "Законы_Ньютона",
    "periodic_table": "Периодическая_таблица",
    "radioactivity": "Радиоактивность",
    "penicillin": "Пенициллин",
    "evolution": "Теория_эволюции",
    "conditioned_reflex": "Условный_рефлекс",
    "nuclear_reaction": "Ядерная_реакция",
    "nobel_prize_physics": "Нобелевская_премия_по_физике",
}

# Множество entity_id, которые являются открытиями (не учёными)
DISCOVERY_IDS: Set[str] = {
    "Теория_относительности",
    "Квантовая_механика",
    "Законы_Ньютона",
    "Периодическая_таблица",
    "Радиоактивность",
    "Пенициллин",
    "Теория_эволюции",
    "Условный_рефлекс",
    "Ядерная_реакция",
    "Нобелевская_премия_по_физике",
}

# ═══════════════════════════════════════════════════════════════════════
# 1a. Очистка сырого Wikipedia-текста
# ═══════════════════════════════════════════════════════════════════════

# Паттерны для навигационных/служебных строк
NAV_PATTERNS: List[re.Pattern] = [
    re.compile(r"Персональные инструменты"),
    re.compile(r"Перейти к содержанию"),
    re.compile(r"- \[Пожертвовать"),
    re.compile(r"- \[Создать учётную запись"),
    re.compile(r"- \[Войти"),
]

# Точные совпадения для служебных строк (без префикса "- [")
SERVICE_LINES: Set[str] = {
    "[Поиск ]",
    "Найти ",
    "Найти",
}


def _is_language_entry(line: str) -> bool:
    """
    Проверяет, является ли строка элементом списка языков.

    Языковые строки имеют формат: "- [ИмяЯзыка ]" и НЕ содержат
    содержательного текста после закрывающей скобки.
    Строки вида "- [Эйнштейн ] - единица..." НЕ являются языковыми.
    """
    stripped = line.strip()
    if not stripped.startswith("- ["):
        return False

    # Всё после префикса "- ["
    after_prefix = stripped[3:]

    # Если нет закрывающей скобки -- не язык
    rbracket_pos = after_prefix.find("]")
    if rbracket_pos == -1:
        return False

    # Всё после первой закрывающей скобки
    after_bracket = after_prefix[rbracket_pos + 1:].strip()

    # Если после скобки ничего нет -- это пункт списка языков
    if not after_bracket:
        return True

    # Если после скобки только ещё одна "]" -- это язык (двойная скобка)
    if after_bracket == "]":
        return True

    # Если есть содержательный текст -- это контент, а не язык
    return False


def _is_line_all_digits(line: str) -> bool:
    """Проверяет, состоит ли строка только из цифр и пробелов."""
    return bool(re.fullmatch(r"\s*\d+\s*", line))


def _is_service_or_nav_line(line: str) -> bool:
    """Проверяет, является ли строка служебной (навигация/поиск)."""
    stripped = line.strip()

    # Проверка по точному совпадению
    if stripped in SERVICE_LINES:
        return True

    # Проверка по паттернам
    if any(pat.search(stripped) for pat in NAV_PATTERNS):
        return True

    return False


def parse_raw_wikipedia(filepath: str) -> str:
    """
    Очищает сырой Wikipedia-текст от навигационного мусора.

    Удаляет:
      - Блоки "Персональные инструменты", "Пожертвовать", "Создать учётную запись", "Войти"
      - Список языков (строки вида "- [Afrikaans]")
      - Навигационные строки ("Перейти к содержанию", "Поиск", "Найти")
      - Строки, состоящие только из цифр
      - Строки с [[Image: ...]] (вики-изображения)
      - Пустые строки-разделители в начале файла
      - Маркеры сносок вида [ 142 ]
      - Строку вида "N языка" (счётчик языков)

    Args:
        filepath: Путь к .txt файлу из raw_data/

    Returns:
        Очищенный текст
    """
    with open(filepath, "r", encoding="utf-8") as f:
        lines = f.readlines()

    cleaned_lines: List[str] = []
    header_seen = False  # Был ли уже заголовок статьи (# ...)
    first_content_after_header = False  # Был ли первый контент после заголовка
    # Флаг: находимся ли в блоке служебной информации ДО основного текста
    # (до того, как встретится не-мусорная строка после заголовка)
    in_preamble = True

    for line in lines:
        stripped = line.strip()

        # ---------------------------------------------------------------
        # Фаза 1: Пропуск всех служебных строк ДО заголовка
        # ---------------------------------------------------------------

        # Пропускаем пустые строки до заголовка
        if not stripped and not header_seen:
            continue

        # Служебные/навигационные строки (всегда)
        if _is_service_or_nav_line(line):
            continue

        # Строки с вики-изображениями (всегда)
        if "[[Image:" in line:
            continue

        # Строки, состоящие только из цифр (всегда)
        if _is_line_all_digits(line):
            continue

        # Строка с "NN языка" (счётчик языков) - всегда удаляем
        if re.match(r"^\s*\d+\s+язык", stripped):
            continue

        # Строка "NN языков" (счётчик языков) - всегда удаляем
        if re.match(r"^\s*\d+\s+языков", stripped):
            continue

        # Элемент списка языков вида "- [LangName ]" - всегда удаляем
        if _is_language_entry(line):
            continue

        # ---------------------------------------------------------------
        # Фаза 2: Заголовок статьи
        # ---------------------------------------------------------------

        if stripped.startswith("# ") and not header_seen:
            header_seen = True
            cleaned_lines.append(line)
            continue

        # ---------------------------------------------------------------
        # Фаза 3: Пропуск пустых строк между преамбулой и контентом
        # ---------------------------------------------------------------

        # Если мы всё ещё в преамбуле и встретили пустую строку после
        # заголовка, но до первого контента - пропускаем
        if not stripped and header_seen and not first_content_after_header:
            continue

        # ---------------------------------------------------------------
        # Фаза 4: Первый контент после заголовка
        # ---------------------------------------------------------------

        if header_seen and not first_content_after_header and stripped:
            first_content_after_header = True
            in_preamble = False
            cleaned_lines.append(line)
            continue

        # ---------------------------------------------------------------
        # Фаза 5: Обычная строка
        # ---------------------------------------------------------------

        if not in_preamble or header_seen:
            cleaned_lines.append(line)

    # ---------------------------------------------------------------
    # Фаза 5: Пост-обработка
    # ---------------------------------------------------------------

    # Схлопываем множественные пустые строки в одну
    result = _collapse_consecutive_empty_lines(cleaned_lines)

    # --- ШАГ 1: Удаляем сноски и числовые маркеры ДО того, как трогать скобки ---
    result = re.sub(r"\[\s*\d+\s*\]\s*\]", "", result)
    result = re.sub(r"\[\s*\d+\s*\]", "", result)

    # --- ШАГ 1.5: Удаляем известные wiki-фразы, которые могут остаться без скобок ---
    WIKI_PHRASES = [
        r"Править ссылки\s*",
        r"Стабильная версия[,\s]+",
        r"Материал из Википедии[ \s]*–[ \s]*свободной энциклопедии",
    ]
    for phrase in WIKI_PHRASES:
        result = re.sub(phrase, "", result)

    # --- ШАГ 2: Удаляем служебные wiki-метки ПОКА они ещё в квадратных скобках ---
    UI_PATTERNS = [
        r"\[Править ссылки\s*\]",
        r"\[Стабильная версия\s*\]",
        r"\[Показать\s*\]",
        r"\[скрыть\s*\]",
        r"\[править\s*\]",
        r"\[править\s*\|\s*править код\s*\]",
        r"\[англ\.\s*\]",
        r"\[англ\.\]",
        # [edit] и [ [edit] ] и [edit ] и другие вариации
        r"\[\s*\[?edit\]?\s*\]",
        r"\[edit\s*\]",
        r"\[edit\]",
    ]
    for pattern in UI_PATTERNS:
        result = re.sub(pattern, "", result)

    # --- ШАГ 3: Удаляем языковые маркеры [дат.], [фр.] ---
    result = re.sub(r"\[[а-яё]{2,5}\s*\.\s*\]", "", result)

    # --- ШАГ 4: Удаляем строку "Материал из Википедии ---
    result = re.sub(
        r"Материал из Википедии\s*[—–-]\s*свободной энциклопедии",
        "", result
    )

    # --- ШАГ 5: Обрабатываем квадратные скобки ---
    # Артефакт [[...] ] -> пусто
    result = re.sub(r"\[\[\.\.\.\]\s*\]", "", result)

    # [text ](url) -> оставляем text
    result = re.sub(r"\[([^\]]+?)\s*\]\s*\(\s*[^)]*\s*\)", r"\1", result)

    # [... ] -> пусто (многоточие в скобках)
    result = re.sub(r"\[\s*\.\.\.\s*\]", "", result)

    # Удаляем шаблоны [источник не указан N дней] ДО общего удаления скобок
    # (чтобы не стало "источник не указан 621 день" без скобок)
    result = re.sub(r"\*?\[источник не указан\s*\d+\s*дн\w+\s*\*?\]", "", result)
    result = re.sub(r"\*?\[источник не указан\s*\d+\s*дн\w+", "", result)
    result = re.sub(r"способом\s+й\]\s*\.?\s*", "способом. ", result)
    result = re.sub(r"любым\s+способом\.?\s*\]?", "любым способом", result)

    # Обычные wiki-ссылки [text ] -> text
    result = re.sub(r"\[([^\]]+?)\s*\]", r"\1", result)

    # Пустые скобки [ ]
    result = re.sub(r"\[\s*\]", "", result)
    result = re.sub(r"\]\s*\]", "", result)

    # --- ШАГ 6: Очистка от wiki-разметки ---
    # Пайпы
    result = re.sub(r"\s*\|\s*", " ", result)

    # Удаляем LaTeX-мусор: "Image: {\displaystyle ...}" и "{\displaystyle ...}"
    result = re.sub(r"Image:\s*\{\s*\\displaystyle\s*[^}]*\}", "", result)
    result = re.sub(r"\{\s*\\displaystyle\s*[^}]*\}", "", result)
    # Одиночные "Image:" без контекста
    result = re.sub(r"\s*Image:\s*", " ", result)
    # Остатки LaTeX-команд: {\displaystyle ... или \mathbf и т.д.
    result = re.sub(r"\{\s*\\\\?[a-zA-Z]+\w*", "", result)
    # Удаляем одиночные {\displaystyle без закрывающей скобки
    result = re.sub(r"\{\s*\\\\?displaystyle", "", result)

    # Двойные точки и висячие точки
    result = re.sub(r"\.\s+\.\s*", ". ", result)
    result = re.sub(r"\s{2,}", " ", result)

    # Удаляем висячие точки в скобках [...
    result = re.sub(r"\[\s*\.\.\.\s*", "", result)

    # Удаляем [править], [править код] которые могли остаться
    result = re.sub(r"\[править\s*код?\]", "", result)

    # Висячие скобки
    result = re.sub(r"\s+\]", "", result)

    # Удаляем строки, где после очистки остались только пробелы/тире
    result = re.sub(r"^\s*[-–—]\s*$", "", result, flags=re.MULTILINE)

    # Удаляем одиночные * и ** (wiki-форматирование)
    result = re.sub(r"\*{1,2}([^*]+?)\*{1,2}", r"\1", result)

    # Финальная очистка: не более одной пустой строки подряд
    result = re.sub(r"\n{3,}", "\n\n", result)

    # Схлопываем пробелы ещё раз после удаления строк
    result = re.sub(r" {2,}", " ", result)

    # Удаляем строки, которые после очистки стали пустыми
    # (но сохраняем пустые строки как разделители)
    final_lines: List[str] = []
    for line in result.split("\n"):
        if line.strip() == "":
            final_lines.append("")
        else:
            final_lines.append(line)
    result = "\n".join(final_lines)

    # Схлопываем пустые строки ещё раз (на случай, если появились новые)
    result = re.sub(r"\n{3,}", "\n\n", result)

    return result.strip()


def _collapse_consecutive_empty_lines(lines: List[str]) -> str:
    """Схлопывает последовательности пустых строк в максимум одну пустую строку."""
    result: List[str] = []
    prev_empty = False
    for line in lines:
        is_empty = line.strip() == ""
        if is_empty and prev_empty:
            continue
        result.append(line)
        prev_empty = is_empty
    return "".join(result)


# ═══════════════════════════════════════════════════════════════════════
# 1b. Чанкинг текста
# ═══════════════════════════════════════════════════════════════════════


def chunk_text(text: str, chunk_size_words: int = 500, overlap_words: int = 50) -> List[str]:
    """
    Разбивает текст на перекрывающиеся чанки по словам.

    Args:
        text: Входной текст
        chunk_size_words: Количество слов в чанке (по умолчанию 500, ~700 токенов)
        overlap_words: Количество слов перекрытия (по умолчанию 50, ~100 токенов)

    Returns:
        Список текстовых чанков
    """
    words = text.split()
    chunks: List[str] = []
    start = 0

    while start < len(words):
        end = min(start + chunk_size_words, len(words))
        chunk_words = words[start:end]

        # Фильтруем чанки короче 10 слов (пустые/мусорные)
        if len(chunk_words) >= 10:
            chunk = " ".join(chunk_words)
            chunks.append(chunk)

        # Если дошли до конца -- выходим
        if end >= len(words):
            break

        # Шаг со смещением (chunk_size - overlap)
        step = chunk_size_words - overlap_words
        if step <= 0:
            step = 1  # защита от бесконечного цикла
        start += step

    return chunks


# ═══════════════════════════════════════════════════════════════════════
# 1d. Загрузка всех сырых данных
# ═══════════════════════════════════════════════════════════════════════


def load_all_raw_data(raw_dir: str = "wikipedia_scientists/raw_data") -> List[Dict]:
    """
    Проходит по всем .txt файлам в raw_dir (кроме .gitkeep),
    для каждого читает, очищает, чанкует и возвращает структурированный список.

    Args:
        raw_dir: Путь к директории с сырыми .txt файлами

    Returns:
        Список словарей с полями id, text, metadata
    """
    all_chunks: List[Dict] = []

    # Получаем список .txt файлов
    all_files = sorted(os.listdir(raw_dir))
    txt_files = [
        f for f in all_files
        if f.endswith(".txt") and f != ".gitkeep"
    ]

    for filename in txt_files:
        # Извлекаем имя без расширения
        name_stem = filename[:-4]  # убираем .txt

        # Пропускаем файлы, не описанные в FILENAME_TO_ENTITY_ID
        # (например, einstein_test.txt)
        if name_stem not in FILENAME_TO_ENTITY_ID:
            print(f"  [SKIP] {filename}: не описан в FILENAME_TO_ENTITY_ID")
            continue

        # Определяем entity_id
        entity_id = FILENAME_TO_ENTITY_ID[name_stem]

        # Определяем тип
        chunk_type = "discovery" if entity_id in DISCOVERY_IDS else "scientist"

        # Читаем и очищаем
        filepath = os.path.join(raw_dir, filename)

        # Быстрая проверка: если файл начинается с "Error fetching" -- пропускаем
        with open(filepath, "r", encoding="utf-8") as f_check:
            first_line = f_check.readline().strip()
        if first_line.startswith("Error fetching"):
            print(f"  [SKIP] {filename}: файл содержит ошибку загрузки (HTTP 403)")
            continue

        try:
            clean_text = parse_raw_wikipedia(filepath)
        except Exception as e:
            print(f"  [ERR] {filename}: ошибка при обработке -- {e}")
            continue

        # Если после очистки текст пустой -- пропускаем
        if not clean_text.strip():
            print(f"  [SKIP] {filename}: после очистки текст пуст")
            continue

        # Чанкуем
        chunks = chunk_text(clean_text)

        # Формируем выходные записи
        for i, chunk_text_content in enumerate(chunks):
            all_chunks.append({
                "id": f"{entity_id}_chunk_{i}",
                "text": chunk_text_content,
                "metadata": {
                    "source": entity_id,
                    "chunk_index": i,
                    "type": chunk_type,
                },
            })

        print(f"  [OK] {filename:30s} -> {entity_id:35s}  ({len(chunks)} чанков)")

    return all_chunks


# ═══════════════════════════════════════════════════════════════════════
# 1e. Сохранение в JSON
# ═══════════════════════════════════════════════════════════════════════


def save_chunks_to_json(chunks: List[Dict], output_path: str = "data/chunks.json") -> str:
    """
    Сохраняет чанки в JSON-файл.

    Args:
        chunks: Список словарей с чанками
        output_path: Путь к выходному JSON-файлу

    Returns:
        Абсолютный путь к сохранённому файлу
    """
    # Создаём директорию, если её нет
    output_dir = os.path.dirname(output_path)
    if output_dir:
        os.makedirs(output_dir, exist_ok=True)

    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(chunks, f, ensure_ascii=False, indent=2)

    abs_path = os.path.abspath(output_path)
    print(f"\n  [OK] Чанки сохранены в {abs_path}")
    return abs_path


# ═══════════════════════════════════════════════════════════════════════
# 1f. Точка входа
# ═══════════════════════════════════════════════════════════════════════


if __name__ == "__main__":
    SEP = "=" * 70
    print(SEP)
    print("  Wikipedia Chunker - очистка и чанкинг Wikipedia-статей")
    print(SEP)

    # Загружаем все чанки
    print("\n>> Обработка файлов:")
    print("  " + "-" * 68)
    all_chunks = load_all_raw_data()

    # --- Статистика ---
    print("\n" + SEP)
    print("  СТАТИСТИКА")
    print(SEP)

    if not all_chunks:
        print("  [WARN] Нет чанков для сохранения!")
        sys.exit(1)

    # Количество уникальных источников
    unique_sources = len(set(c["metadata"]["source"] for c in all_chunks))
    print(f"  Файлов обработано:         {unique_sources}")

    # Количество чанков по типам
    scientist_chunks = [c for c in all_chunks if c["metadata"]["type"] == "scientist"]
    discovery_chunks = [c for c in all_chunks if c["metadata"]["type"] == "discovery"]
    print(f"  Всего чанков:              {len(all_chunks)}")
    print(f"    - учёные:                {len(scientist_chunks)}")
    print(f"    - открытия:              {len(discovery_chunks)}")

    # Длины чанков
    chunk_lengths = [len(c["text"].split()) for c in all_chunks]
    print(f"  Средняя длина чанка:       {sum(chunk_lengths) / len(chunk_lengths):.1f} слов")
    print(f"  Минимальная длина чанка:   {min(chunk_lengths)} слов")
    print(f"  Максимальная длина чанка:  {max(chunk_lengths)} слов")

    # Пример первого чанка
    print(f"\n  >> Пример первого чанка:")
    print(f"    ID: {all_chunks[0]['id']}")
    print(f"    Metadata: {all_chunks[0]['metadata']}")
    print(f"    Текст (первые 300 символов):")
    print(f"    {all_chunks[0]['text'][:300]}...")

    # --- Сохранение ---
    save_chunks_to_json(all_chunks)
    print("\n  [OK] Готово!")
