"""
Гибридный RAG: векторный поиск + графовый поиск
Тема: «Научные открытия и великие учёные»

Демонстрация домашнего задания по курсу «Графовая память и сложный контекст»
Запуск: python hybrid_rag_demo.py
"""

import os
import re
import json
import networkx as nx
from typing import List, Dict, Tuple, Optional

# pip install chromadb sentence-transformers openai python-dotenv rich
import chromadb
from sentence_transformers import SentenceTransformer
from openai import OpenAI
from rich.console import Console
from rich.panel import Panel
from rich.table import Table
from rich.rule import Rule
from dotenv import load_dotenv

load_dotenv()
console = Console()

# ──────────────────────────────────────────────
# 1. ПАРСИНГ ДАННЫХ ИЗ МАРКДАУН
# ──────────────────────────────────────────────

DATA_FILE = "data/scientists_data.md"


def parse_scientists_data(filepath: str) -> Tuple[Dict, List[Dict]]:
    """
    Парсит scientists_data.md, возвращает:
    - entities: dict {id: {"name": ..., "type": ..., "description": ..., "field": ..., "years": ...}}
    - relations: list of {"source": ..., "type": ..., "target": ...}
    """
    with open(filepath, "r", encoding="utf-8") as f:
        text = f.read()

    entities = {}
    relations = []
    seen_relations = set()  # для дедупликации

    # Разделяем на секции по "#### " (идентификаторы сущностей)
    sections = re.split(r'(?=^#### )', text, flags=re.MULTILINE)

    for section in sections:
        if not section.strip():
            continue

        # Пропускаем заголовки разделов (### ...), а не сущности
        section_header = section.strip().split('\n')[0].strip()
        if section_header.startswith('### ') and not section_header.startswith('#### '):
            continue

        # Извлекаем ID сущности (строка после ####)
        id_match = re.search(r'^####\s+(\S+)', section, re.MULTILINE)
        if not id_match:
            continue
        entity_id = id_match.group(1)

        # Извлекаем поля
        name_match = re.search(r'\*\*Имя:\*\*\s*(.+)', section)
        years_match = re.search(r'\*\*Годы?\s*(?:жизни|рождения):\*\*\s*(.+)', section)
        field_match = re.search(r'\*\*Сфера:\*\*\s*(.+)', section)
        desc_match = re.search(r'\*\*Описание:\*\*\s*(.+)', section)
        works_match = re.search(r'\*\*Ключевые труды:\*\*\s*(.+)', section)

        # Определяем тип: если есть "Автор/авторы" — это открытие
        has_author = bool(re.search(r'\*\*Автор/авторы:\*\*', section))
        entity_type = "Открытие" if has_author else "Учёный"

        name = name_match.group(1).strip() if name_match else entity_id
        years = years_match.group(1).strip() if years_match else ""
        field = field_match.group(1).strip() if field_match else ""
        description = desc_match.group(1).strip() if desc_match else ""
        works = works_match.group(1).strip() if works_match else ""

        entities[entity_id] = {
            "id": entity_id,
            "name": name,
            "type": entity_type,
            "field": field,
            "years": years,
            "description": description,
            "works": works,
        }

        # Извлекаем связи: ищем блок "Связи:" и парсим только строки под ним
        # до пустой строки или до следующего поля или конца секции
        in_links = False
        for line in section.split('\n'):
            stripped = line.strip()

            # Входим в блок связей
            if stripped.startswith('- **Связи:**'):
                in_links = True
                continue

            # Выходим из блока связей: пустая строка или строка, не начинающаяся с "- "
            if in_links:
                if not stripped or not stripped.startswith('- '):
                    break  # вышли из блока связей

                # Формат: "- тип -> Цель (комментарий)"
                link_match = re.match(r'- \s*(.+?)\s*[→\-]{1,2}\s*(\S+)', stripped)
                if link_match:
                    rel_type = link_match.group(1).strip()
                    target = link_match.group(2).strip()
                    rel_key = f"{entity_id}|{rel_type}|{target}"
                    if rel_key not in seen_relations:
                        seen_relations.add(rel_key)
                        relations.append({
                            "source": entity_id,
                            "type": rel_type,
                            "target": target,
                        })

    return entities, relations


# ──────────────────────────────────────────────
# 2. ВЕКТОРНОЕ ХРАНИЛИЩЕ (Chroma + sentence-transformers)
# ──────────────────────────────────────────────

class VectorStore:
    """Векторное хранилище на Chroma DB с sentence-transformers."""

    def __init__(self, persist_dir="./chroma_scientists"):
        # Первый запуск скачает модель (~80 MB) с HuggingFace
        console.print("[dim]Загрузка модели эмбеддингов all-MiniLM-L6-v2...[/dim]")
        self.embedder = SentenceTransformer("all-MiniLM-L6-v2")
        self.db = chromadb.PersistentClient(path=persist_dir)
        self.collection = self.db.get_or_create_collection(
            name="entity_descriptions",
            metadata={"hnsw:space": "cosine"},
        )

    def add_documents(self, entities: Dict, chunks_path: Optional[str] = None):
        """Загружает описания сущностей или чанки в векторную БД.

        Если chunks_path указан и файл существует — загружает чанки из JSON.
        Иначе использует текущую логику (полные описания сущностей).
        """
        try:
            # ── Загрузка из chunks.json ──
            if chunks_path and os.path.exists(chunks_path):
                with open(chunks_path, "r", encoding="utf-8") as f:
                    chunks = json.load(f)
                ids = [ch["id"] for ch in chunks]
                documents = [ch["text"] for ch in chunks]
                metadatas = [ch["metadata"] for ch in chunks]

                existing_ids = self.collection.get()["ids"]
                if existing_ids:
                    self.collection.delete(ids=existing_ids)
                embeddings = self.embedder.encode(documents).tolist()
                self.collection.add(
                    ids=ids,
                    documents=documents,
                    embeddings=embeddings,
                    metadatas=metadatas,
                )
                console.print(f"[green]Загружено {len(ids)} чанков из {chunks_path} в векторную БД[/green]")
                return

            # ── Старая логика (полные описания сущностей) ──
            ids = []
            documents = []
            metadatas = []

            for eid, entity in entities.items():
                ids.append(eid)
                doc = f"{entity['name']} ({entity['type']}, {entity['field']}): {entity['description']}"
                documents.append(doc)
                metadatas.append({
                    "type": entity["type"],
                    "field": entity["field"],
                    "name": entity["name"],
                })

            # Очищаем и загружаем (только если есть что удалять)
            existing_ids = self.collection.get()["ids"]
            if existing_ids:
                self.collection.delete(ids=existing_ids)
            embeddings = self.embedder.encode(documents).tolist()
            self.collection.add(
                ids=ids,
                documents=documents,
                embeddings=embeddings,
                metadatas=metadatas,
            )
            console.print(f"[green]Загружено {len(ids)} документов в векторную БД[/green]")
        except Exception as e:
            console.print(f"[red]Ошибка загрузки в векторную БД: {e}[/red]")
            import traceback
            console.print(f"[dim]{traceback.format_exc()}[/dim]")
            raise

    def search(self, query: str, k: int = 5) -> List[Dict]:
        """Векторный поиск по смыслу."""
        try:
            query_emb = self.embedder.encode([query]).tolist()
            results = self.collection.query(
                query_embeddings=query_emb,
                n_results=min(k, self.collection.count()),
            )

            items = []
            for i in range(len(results["ids"][0])):
                items.append({
                    "id": results["ids"][0][i],
                    "document": results["documents"][0][i],
                    "distance": results["distances"][0][i],
                    "metadata": results["metadatas"][0][i],
                })
            return items
        except Exception as e:
            console.print(f"[red]Ошибка векторного поиска: {e}[/red]")
            import traceback
            console.print(f"[dim]{traceback.format_exc()}[/dim]")
            return []

    def count(self):
        return self.collection.count()


# ──────────────────────────────────────────────
# 3. ГРАФОВОЕ ХРАНИЛИЩЕ (NetworkX)
# ──────────────────────────────────────────────

class GraphStore:
    """Граф связей на NetworkX."""

    def __init__(self):
        self.graph = nx.DiGraph()

    def build(self, entities: Dict, relations: List[Dict]):
        """Строит граф из сущностей и связей."""
        for eid, entity in entities.items():
            self.graph.add_node(eid, **entity)

        for rel in relations:
            if rel["source"] in self.graph and rel["target"] in self.graph:
                self.graph.add_edge(
                    rel["source"], rel["target"],
                    relation=rel["type"],
                )

        console.print(
            f"[green]Построен граф: {self.graph.number_of_nodes()} узлов, "
            f"{self.graph.number_of_edges()} рёбер[/green]"
        )

    def get_neighbors(self, entity_id: str, max_depth: int = 2) -> List[Dict]:
        """Обход графа в глубину (DFS) до указанной глубины возвращает соседей сущности."""
        if entity_id not in self.graph:
            return []

        visited = set()
        results = []

        def _traverse(current: str, depth: int, path: List[str]):
            if depth > max_depth or current in visited:
                return
            visited.add(current)

            for neighbor in self.graph.neighbors(current):
                edge_data = self.graph.get_edge_data(current, neighbor)
                rel_type = edge_data.get("relation", "связан") if edge_data else "связан"
                neighbor_data = dict(self.graph.nodes[neighbor])
                results.append({
                    "source": current,
                    "source_name": self.graph.nodes[current].get("name", current),
                    "relation": rel_type,
                    "target": neighbor,
                    "target_name": neighbor_data.get("name", neighbor),
                    "target_type": neighbor_data.get("type", ""),
                    "depth": depth,
                    "path": path + [neighbor],
                })
                _traverse(neighbor, depth + 1, path + [neighbor])

        _traverse(entity_id, 1, [entity_id])
        return results

    def find_path(self, source_id: str, target_id: str) -> List[Dict]:
        """Кратчайший путь между двумя сущностями."""
        if source_id not in self.graph or target_id not in self.graph:
            return []
        try:
            path = nx.shortest_path(self.graph, source_id, target_id)
            edges_info = []
            for i in range(len(path) - 1):
                s, t = path[i], path[i + 1]
                edge_data = self.graph.get_edge_data(s, t)
                rel_type = edge_data.get("relation", "связан") if edge_data else "связан"
                edges_info.append({
                    "source": s,
                    "source_name": self.graph.nodes[s].get("name", s),
                    "relation": rel_type,
                    "target": t,
                    "target_name": self.graph.nodes[t].get("name", t),
                })
            return edges_info
        except (nx.NetworkXNoPath, nx.NodeNotFound):
            return []

    def search_by_keywords(self, keywords: List[str]) -> List[str]:
        """Ищет узлы, чьи name/description содержат ключевые слова."""
        matches = set()
        for node, data in self.graph.nodes(data=True):
            for kw in keywords:
                kw_lower = kw.lower()
                if (kw_lower in data.get("name", "").lower() or
                    kw_lower in data.get("description", "").lower() or
                    kw_lower in data.get("field", "").lower()):
                    matches.add(node)
                    break
        return list(matches)

    def get_entity_info(self, entity_id: str) -> Optional[Dict]:
        if entity_id in self.graph:
            return dict(self.graph.nodes[entity_id])
        return None


# ──────────────────────────────────────────────
# 4. ГИБРИДНЫЙ ПОИСК
# ──────────────────────────────────────────────

class HybridSearch:
    """Объединяет векторный и графовый поиск."""

    def __init__(self, vector_store: VectorStore, graph_store: GraphStore):
        self.vector = vector_store
        self.graph = graph_store

    def extract_entity_ids(self, text: str) -> List[str]:
        """Извлекает ID сущностей из текста запроса с точным совпадением."""
        found = []
        for node in self.graph.graph.nodes:
            name = self.graph.graph.nodes[node].get("name", "")
            if not name:
                continue
            # Точное совпадение полного имени с границами слов
            if re.search(r'\b' + re.escape(name) + r'\b', text, re.IGNORECASE):
                found.append(node)
                continue
            # Совпадение фамилии (последнее слово) для кратких запросов
            surname = name.split()[-1] if ' ' in name else name
            if len(surname) > 2 and re.search(r'\b' + re.escape(surname) + r'\b', text, re.IGNORECASE):
                if node not in found:
                    found.append(node)
        return found

    def hybrid_search(self, query: str, top_k: int = 5, graph_depth: int = 2) -> Dict:
        """
        Гибридный поиск:
        1. Векторный поиск по смыслу
        2. Извлечение сущностей из запроса
        3. Графовый поиск связей этих сущностей
        4. Объединение контекста
        """
        # Шаг 1: Векторный поиск
        vector_results = self.vector.search(query, k=top_k)

        # Шаг 2: Извлечение сущностей из запроса
        mentioned_entities = self.extract_entity_ids(query)

        # Шаг 3: Графовый поиск
        graph_results = []
        seen_relations = set()
        for eid in mentioned_entities:
            neighbors = self.graph.get_neighbors(eid, max_depth=graph_depth)
            for n in neighbors:
                key = f"{n['source']}--{n['relation']}--{n['target']}"
                if key not in seen_relations:
                    seen_relations.add(key)
                    graph_results.append(n)

        # Шаг 4: Также ищем графовые связи для сущностей, найденных векторным поиском
        for vr in vector_results:
            # Векторные результаты — это чанки с ID вида "Кюри_Мария_chunk_0"
            # В графе узлы имеют ID вида "Кюри_Мария" — он лежит в metadata.source
            eid = vr["metadata"].get("source") or vr["id"]
            if eid in mentioned_entities:
                continue  # уже обработали
            if eid in self.graph.graph:
                neighbors = self.graph.get_neighbors(eid, max_depth=1)
                for n in neighbors:
                    key = f"{n['source']}--{n['relation']}--{n['target']}"
                    if key not in seen_relations:
                        seen_relations.add(key)
                        graph_results.append(n)

        return {
            "query": query,
            "vector_results": vector_results,
            "mentioned_entities": mentioned_entities,
            "graph_results": graph_results,
            "context": self._build_context(vector_results, graph_results),
        }

    def _build_context(self, vector_results: List[Dict], graph_results: List[Dict]) -> str:
        """Формирует текстовый контекст для LLM."""
        parts = []

        parts.append("=== ВЕКТОРНЫЙ ПОИСК (семантически релевантные описания) ===")
        for i, vr in enumerate(vector_results[:5], 1):
            meta = vr["metadata"]
            parts.append(
                f"[{i}] {meta.get('name', vr['id'])} ({meta.get('type', '')}, {meta.get('field', '')})\n"
                f"    -> {vr['document']}"
            )

        parts.append("\n=== ГРАФОВЫЙ ПОИСК (связи между объектами) ===")
        if graph_results:
            for gr in graph_results:
                parts.append(
                    f"  {gr['source_name']} --[{gr['relation']}]-> {gr['target_name']} ({gr['target_type']})"
                )
        else:
            parts.append("  (прямые связи не найдены)")

        return "\n".join(parts)

    def answer(self, query: str, llm_client: OpenAI, model: str = "gpt-4o-mini") -> str:
        """Полный пайплайн: гибридный поиск -> LLM -> ответ."""
        console.print(Rule(f"[bold cyan]ЗАПРОС: {query}", style="cyan"))

        # 1. Гибридный поиск
        result = self.hybrid_search(query)

        # 2. Вывод результатов поиска
        console.print(Panel(
            f"[bold]Упомянутые сущности:[/bold] "
            f"{', '.join(result['mentioned_entities']) if result['mentioned_entities'] else 'не обнаружено'}"
        ))

        # Таблица векторных результатов
        vt = Table(title="Векторный поиск — top-5")
        vt.add_column("Сущность")
        vt.add_column("Тип")
        vt.add_column("Сфера")
        vt.add_column("Релевантность")
        for vr in result["vector_results"][:5]:
            meta = vr["metadata"]
            score = 1.0 - vr["distance"]
            vt.add_row(
                meta.get("name", vr["id"]),
                meta.get("type", ""),
                meta.get("field", ""),
                f"{score:.3f}",
            )
        console.print(vt)

        # Таблица графовых результатов
        if result["graph_results"]:
            gt = Table(title=f"Графовый поиск — {len(result['graph_results'])} связей")
            gt.add_column("Источник")
            gt.add_column("Связь")
            gt.add_column("Цель")
            for gr in result["graph_results"][:15]:
                gt.add_row(gr["source_name"], gr["relation"], gr["target_name"])
            console.print(gt)

        # 3. Формируем промпт и отправляем в LLM
        context = result["context"]

        system_prompt = """Ты — ассистент по истории науки. Отвечай на вопросы, используя предоставленный контекст.

Контекст содержит два типа информации:
1. ВЕКТОРНЫЙ ПОИСК — семантически релевантные описания учёных и открытий
2. ГРАФОВЫЙ ПОИСК — связи между объектами (кто кого учил, кто что открыл и т.д.)

Используй ОБА типа контекста для полного ответа. Если контекста недостаточно — честно скажи об этом.
Отвечай развёрнуто, но по делу. На русском языке."""

        user_prompt = f"Контекст:\n{context}\n\nВопрос: {query}\n\nОтвет:"

        console.print(Panel("[bold]Формирую ответ LLM...[/bold]", style="yellow"))

        try:
            response = llm_client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                temperature=0.3,
            )
            # OpenRouter может возвращать reasoning в отдельном поле или content = None
            # Пробуем разные варианты извлечения ответа
            message = response.choices[0].message
            answer = None
            if message.content:
                answer = message.content
            elif hasattr(message, "reasoning") and message.reasoning:
                answer = message.reasoning
            elif hasattr(message, "delta") and message.delta:
                answer = message.delta

            if not answer:
                # Если ответ всё ещё пуст — пробуем весь response распарсить
                console.print("[yellow]LLM вернул пустой ответ, пробую альтернативные поля...[/yellow]")
                raw = response.model_dump() if hasattr(response, "model_dump") else str(response)
                console.print(f"[dim]Raw response: {raw[:500]}...[/dim]")
                answer = "[LLM вернул пустой ответ — см. логи сервера]"

            console.print(Panel(answer, title="[bold green]ОТВЕТ[/bold green]", border_style="green"))
            return answer
        except Exception as e:
            error_msg = str(e)
            console.print(f"[red]Ошибка LLM: {error_msg}[/red]")
            # Пробуем извлечь тело ошибки из ответа OpenRouter
            import traceback
            console.print(f"[dim]Traceback: {traceback.format_exc()}[/dim]")
            # Показываем контекст как fallback
            console.print(Panel(
                f"[bold]Контекст поиска (LLM недоступен):[/bold]\n\n{context}",
                title="[yellow]КОНТЕКСТ (без LLM)[/yellow]",
                border_style="yellow"
            ))
            return f"[LLM недоступен: {error_msg}]"


# ──────────────────────────────────────────────
# 5. ДЕМОНСТРАЦИЯ
# ──────────────────────────────────────────────

def demo():
    console.print(Rule("[bold magenta]ГИБРИДНЫЙ RAG: Научные открытия и великие учёные", style="magenta"))
    console.print("Загрузка и обработка данных...\n")

    # Парсим данные
    entities, relations = parse_scientists_data(DATA_FILE)
    console.print(f"[green]Спарсено {len(entities)} сущностей и {len(relations)} связей[/green]")

    # Инициализируем хранилища
    vector_store = VectorStore()
    vector_store.add_documents(entities, chunks_path="data/chunks.json")

    graph_store = GraphStore()
    graph_store.build(entities, relations)

    # Инициализируем гибридный поиск
    hybrid = HybridSearch(vector_store, graph_store)

    # LLM клиент (OpenAI-compatible)
    # Приоритет: ROUTERAI_* > OPENROUTER_* > LLM_*
    api_key = (
        os.getenv("ROUTERAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    base_url = (
        os.getenv("ROUTERAI_BASE_URL")
        or os.getenv("OPENROUTER_BASE_URL")
        or os.getenv("LLM_BASE_URL")
        or "https://routerai.ru/api/v1"
    )
    model = os.getenv("LLM_MODEL", "deepseek/deepseek-v4-flash")

    if not api_key or "your" in api_key.lower() or api_key.startswith("sk-your"):
        console.print("[yellow]API-ключ не найден в .env. Демо будет без LLM-ответов.[/yellow]")
        console.print("[dim]Настройте .env: ROUTERAI_API_KEY, ROUTERAI_BASE_URL, LLM_MODEL[/dim]")
        llm_client = None
    else:
        llm_client = OpenAI(api_key=api_key, base_url=base_url)
        console.print(f"[green]LLM подключён: {model} ({base_url})[/green]")

    # ─── Демо-пример 1: Векторный поиск + графовые связи ───
    console.print(Rule("[bold yellow]\nПример 1: Контекст учёного и его окружение", style="yellow"))
    q1 = "Кто такой Нильс Бор и с кем он работал?"
    if llm_client:
        hybrid.answer(q1, llm_client, model)
    else:
        result = hybrid.hybrid_search(q1)
        console.print(Panel(result["context"], title="Контекст поиска"))

    # ─── Демо-пример 2: Multi-hop через граф ───
    console.print(Rule("[bold yellow]\nПример 2: Косвенная связь (multi-hop)", style="yellow"))
    q2 = "Какое отношение Галилей имеет к теории относительности Эйнштейна?"
    if llm_client:
        hybrid.answer(q2, llm_client, model)
    else:
        result = hybrid.hybrid_search(q2)
        console.print(Panel(result["context"], title="Контекст поиска"))

    # ─── Демо-пример 3: Сложный вопрос ───
    console.print(Rule("[bold yellow]\nПример 3: Квантовая механика — кто создал?", style="yellow"))
    q3 = "Кто из учёных внёс вклад в создание квантовой механики и какие между ними были отношения?"
    if llm_client:
        hybrid.answer(q3, llm_client, model)
    else:
        result = hybrid.hybrid_search(q3)
        console.print(Panel(result["context"], title="Контекст поиска"))

    # ─── Демо-пример 4: Поиск пути ───
    console.print(Rule("[bold yellow]\nПример 4: Поиск пути в графе знаний", style="yellow"))
    console.print("[bold]Кратчайший путь: Ньютон -> Теория относительности[/bold]")
    path = graph_store.find_path("Ньютон_Исаак", "Теория_относительности")
    if path:
        pt = Table(title="Путь в графе")
        pt.add_column("Шаг")
        pt.add_column("Связь")
        for i, edge in enumerate(path, 1):
            pt.add_row(
                f"{edge['source_name']} -> {edge['target_name']}",
                edge['relation'],
            )
        console.print(pt)
    else:
        console.print("[yellow]Путь не найден[/yellow]")

    # ─── Итоговая статистика ───
    console.print(Rule("[bold magenta]ИТОГИ", style="magenta"))
    st = Table(title="Статистика системы")
    st.add_column("Параметр")
    st.add_column("Значение")
    st.add_row("Сущностей в графе", str(graph_store.graph.number_of_nodes()))
    st.add_row("Связей в графе", str(graph_store.graph.number_of_edges()))
    st.add_row("Документов в векторной БД", str(vector_store.count()))
    st.add_row("Тема", "Научные открытия и великие учёные")
    console.print(st)

    console.print("\n[green]✓ Демонстрация завершена[/green]")


if __name__ == "__main__":
    demo()
