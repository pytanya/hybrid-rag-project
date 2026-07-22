# -*- coding: utf-8 -*-
"""
server.py — FastAPI backend для landing page.

Собирает данные из data/scientists_data.md и data/chunks.json,
отдаёт через REST API для динамической загрузки на index.html.
Поддерживает живой гибридный RAG-поиск через /api/demo/search.

Запуск:
  uvicorn server:app --reload --port 8000
"""

import json
import os
import re
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Optional

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from openai import OpenAI
from dotenv import load_dotenv

# Импорт RAG-компонентов из основной демки
from hybrid_rag_demo import (
    VectorStore,
    GraphStore,
    HybridSearch,
    parse_scientists_data,
    DATA_FILE as RAG_DATA_FILE,
)

load_dotenv()

# ── Пути ──────────────────────────────────────────────────────────

BASE_DIR = Path(__file__).parent
DATA_DIR = BASE_DIR / "data"


# ── RAG-движок (инициализация при старте) ─────────────────────────

_rag_engine = None

def _init_rag_engine():
    """Выполняет полную инициализацию RAG: VectorStore + GraphStore + HybridSearch."""
    global _rag_engine
    rag_path = str(BASE_DIR / RAG_DATA_FILE)
    entities, relations = parse_scientists_data(rag_path)

    vs = VectorStore()
    vs.add_documents(entities, chunks_path=str(DATA_DIR / "chunks.json"))

    gs = GraphStore()
    gs.build(entities, relations)

    hs = HybridSearch(vs, gs)

    _rag_engine = {
        "vector_store": vs,
        "graph_store": gs,
        "hybrid_search": hs,
        "entities": entities,
        "relations": relations,
    }
    print("[RAG] Движок инициализирован успешно")

def get_rag_engine():
    """Возвращает глобальный экземпляр RAG-движка (гарантированно готов)."""
    return _rag_engine


@asynccontextmanager
async def lifespan(app: FastAPI):
    """Инициализация RAG-движка при старте сервера."""
    print("[RAG] Инициализация движка...")
    try:
        _init_rag_engine()
    except Exception as e:
        print(f"[RAG] Критическая ошибка инициализации: {e}")
        print("[RAG] Сервер запущен без RAG — эндпоинты /api/demo/* будут недоступны")
    yield


app = FastAPI(title="Hybrid RAG API", lifespan=lifespan)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# ── Парсинг data/scientists_data.md ────────────────────────────────

def parse_scientists_md(path: Path) -> dict:
    """Парсит scientists_data.md, возвращает структуру сущностей и связей."""
    text = path.read_text(encoding="utf-8")
    entities = {}
    edges = []
    _edge_keys = set()

    # Блоки сущностей: #### ID ... (до следующей #### или конца)
    blocks = re.split(r'\n(?=#### )', text)

    for block in blocks:
        if not block.startswith('#### '):
            continue

        lines = block.strip().split('\n')
        entity_id = lines[0].replace('#### ', '').strip()

        name = ""
        entity_type = ""
        field = ""
        desc = ""
        years = ""
        entity_relations = []

        for line in lines[1:]:
            stripped = line.strip()
            if stripped.startswith('- **Имя:**'):
                name = stripped.replace('- **Имя:**', '').strip()
            elif stripped.startswith('- **Годы жизни:**'):
                years = stripped.replace('- **Годы жизни:**', '').strip()
            elif stripped.startswith('- **Сфера:**') or stripped.startswith('- **Область:**'):
                field = stripped.split(':**', 1)[1].strip()
            elif stripped.startswith('- **Описание:**'):
                desc = stripped.replace('- **Описание:**', '').strip()
            elif stripped.startswith('- **Ключевые труды:**'):
                pass  # пропускаем
            elif stripped.startswith('- **Связи:**'):
                continue  # начинаем собирать связи
            elif stripped.startswith('- ') and ('→' in stripped or '➡' in stripped):
                rel_match = re.match(r'-\s+(.+?)\s*[→➡]\s*(.+)', stripped)
                if rel_match:
                    rel_type = rel_match.group(1).strip()
                    target = rel_match.group(2).strip()
                    # Убираем примечания в скобках из target
                    target_clean = re.sub(r'\s*\(.*?\)', '', target).strip()
                    entity_relations.append({
                        "type": rel_type,
                        "target": target_clean
                    })
                    # Дедупликация: нормализованная пара (source, target, relation)
                    # Для симметричных отношений (коллега, современник, взаимодействует)
                    # сортируем source/target, чтобы A→B и B→A считались одним ребром
                    sym_relations = {'коллега', 'современник', 'взаимодействует', 'взаимодействует_с'}
                    if rel_type in sym_relations:
                        sorted_pair = tuple(sorted([entity_id, target_clean]))
                        edge_key = (sorted_pair[0], sorted_pair[1], rel_type)
                    else:
                        edge_key = (entity_id, target_clean, rel_type)

                    if edge_key not in _edge_keys:
                        _edge_keys.add(edge_key)
                        edges.append({
                            "source": entity_id,
                            "target": target_clean,
                            "relation": rel_type,
                            "source_label": rel_type
                        })

        # Определяем тип сущности
        entity_type = "scientist" if years else "discovery"

        entities[entity_id] = {
            "id": entity_id,
            "name": name,
            "years": years,
            "type": entity_type,
            "field": field,
            "desc": desc,
            "relations": entity_relations,
        }

    return {"entities": entities, "edges": edges}


# ── Кеширование при старте ────────────────────────────────────────

_md_data = None

def get_md_data():
    global _md_data
    if _md_data is None:
        md_path = DATA_DIR / "scientists_data.md"
        if md_path.exists():
            _md_data = parse_scientists_md(md_path)
        else:
            _md_data = {"entities": {}, "edges": []}
    return _md_data


# ── API эндпоинты ─────────────────────────────────────────────────

@app.get("/api/stats")
def get_stats():
    """Возвращает статистику: количество сущностей, связей, чанков."""
    chunks_path = DATA_DIR / "chunks.json"
    data = get_md_data()

    entities_count = len(data["entities"])
    edges_count = len(data["edges"])

    # Подсчёт чанков
    chunks_count = 0
    if chunks_path.exists():
        try:
            chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
            chunks_count = len(chunks)
        except Exception:
            chunks_count = 0

    return {
        "entities": entities_count,
        "edges": edges_count,
        "chunks": chunks_count,
        "scientists": sum(1 for e in data["entities"].values() if e["type"] == "scientist"),
        "discoveries": sum(1 for e in data["entities"].values() if e["type"] == "discovery"),
    }


@app.get("/api/entities")
def get_entities():
    """Возвращает все сущности (учёные + открытия)."""
    data = get_md_data()
    return {"entities": list(data["entities"].values())}


@app.get("/api/entities/{entity_id:path}")
def get_entity(entity_id: str):
    """Возвращает одну сущность по ID."""
    data = get_md_data()
    entity = data["entities"].get(entity_id)
    if not entity:
        # Пробуем fuzzy match: сравниваем первые части до '_', а также полные id без суффиксов
        for eid, e in data["entities"].items():
            if (eid.lower() == entity_id.lower()
                or eid.split('_')[0].lower() == entity_id.lower()
                or eid.lower() == entity_id.split('_')[0].lower()
                or eid.split('_')[0].lower() == entity_id.split('_')[0].lower()):
                return e
        return {"error": "Entity not found"}
    return entity


@app.get("/api/graph")
def get_graph():
    """Возвращает узлы и рёбра графа для SVG-визуализации и модалок."""
    data = get_md_data()
    entities = data["entities"]
    edges = data["edges"]

    nodes = []
    for eid, entity in entities.items():
        short_id = eid.split('_')[0]
        node_type = "sci" if entity["type"] == "scientist" else "disc"
        nodes.append({
            "id": eid,
            "short_id": short_id,
            "name": entity["name"],
            "type": entity["type"],
            "node_type": node_type,
            "field": entity["field"],
            "desc": entity["desc"],
            "relations": entity.get("relations", []),
        })

    # Дедупликация рёбер
    unique_edges = []
    seen = set()
    for e in edges:
        key = (e["source"], e["target"], e["relation"])
        if key not in seen:
            seen.add(key)
            unique_edges.append(e)

    return {"nodes": nodes, "edges": unique_edges}


@app.get("/api/chunks/count")
def get_chunks_count():
    """Возвращает количество чанков в векторной БД."""
    chunks_path = DATA_DIR / "chunks.json"
    if not chunks_path.exists():
        return {"count": 0}
    try:
        chunks = json.loads(chunks_path.read_text(encoding="utf-8"))
        return {"count": len(chunks)}
    except Exception as e:
        return {"count": 0, "error": str(e)}


# ── API: Статус системы ────────────────────────────────────────────

@app.get("/api/status")
def get_status():
    """Возвращает статус всех компонентов RAG-системы."""
    engine = get_rag_engine()
    if engine is None:
        return {
            "vector_store": {"active": False, "chunks": 0},
            "graph_store": {"active": False, "nodes": 0, "edges": 0},
            "hybrid_search": {"active": False},
            "llm": {"active": False},
        }

    vs = engine["vector_store"]
    gs = engine["graph_store"]
    hs = engine["hybrid_search"]

    # Проверка LLM
    llm_active = False
    api_key = (
        os.getenv("ROUTERAI_API_KEY")
        or os.getenv("OPENROUTER_API_KEY")
        or os.getenv("LLM_API_KEY")
    )
    if api_key and "your" not in api_key.lower():
        llm_active = True

    return {
        "vector_store": {
            "active": True,
            "chunks": vs.count(),
        },
        "graph_store": {
            "active": True,
            "nodes": len(gs.graph.nodes),
            "edges": len(gs.graph.edges),
        },
        "hybrid_search": {
            "active": True,
        },
        "llm": {
            "active": llm_active,
        },
    }


# ── API: Живой RAG-поиск ──────────────────────────────────────────

class SearchRequest(BaseModel):
    query: str

@app.post("/api/demo/search")
def demo_search(req: SearchRequest):
    """Запускает гибридный поиск и возвращает результаты."""
    engine = get_rag_engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    hs = engine["hybrid_search"]
    result = hs.hybrid_search(req.query)

    return {
        "query": req.query,
        "vector_results": [
            {
                "id": vr["id"],
                "document": vr["document"],
                "distance": round(vr["distance"], 4),
                "metadata": vr["metadata"],
            }
            for vr in result["vector_results"][:5]
        ],
        "mentioned_entities": result["mentioned_entities"],
        "graph_results": result["graph_results"][:20],
        "context": result["context"],
    }


@app.post("/api/demo/answer")
def demo_answer(req: SearchRequest):
    """Гибридный поиск + LLM-ответ."""
    engine = get_rag_engine()
    if engine is None:
        raise HTTPException(status_code=503, detail="RAG engine not initialized")

    hs = engine["hybrid_search"]

    # LLM клиент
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

    # Всегда делаем гибридный поиск для контекста (даже если LLM упадёт)
    search_result = hs.hybrid_search(req.query)

    if not api_key or "your" in api_key.lower() or api_key.startswith("sk-your"):
        # LLM недоступен — возвращаем только контекст
        return {
            "query": req.query,
            "answer": None,
            "llm_available": False,
            "context": search_result["context"],
            "vector_results": [
                {
                    "id": vr["id"],
                    "document": vr["document"],
                    "distance": round(vr["distance"], 4),
                    "metadata": vr["metadata"],
                }
                for vr in search_result["vector_results"][:5]
            ],
            "mentioned_entities": search_result["mentioned_entities"],
            "graph_results": search_result["graph_results"][:20],
        }

    try:
        llm_client = OpenAI(api_key=api_key, base_url=base_url)
        answer_text = hs.answer(req.query, llm_client, model)
    except Exception as e:
        # OpenRouter и другие провайдеры могут падать с ошибками совместимости
        # Показываем контекст как fallback
        import traceback
        print(f"[server] LLM error: {e}")
        print(f"[server] Traceback: {traceback.format_exc()}")
        return {
            "query": req.query,
            "answer": f"[LLM недоступен: {e}]",
            "llm_available": False,
            "context": search_result["context"],
            "vector_results": [
                {
                    "id": vr["id"],
                    "document": vr["document"],
                    "distance": round(vr["distance"], 4),
                    "metadata": vr["metadata"],
                }
                for vr in search_result["vector_results"][:5]
            ],
            "mentioned_entities": search_result["mentioned_entities"],
            "graph_results": search_result["graph_results"][:20],
        }

    return {
        "query": req.query,
        "answer": answer_text,
        "llm_available": True,
        "context": search_result["context"],
        "vector_results": [
            {
                "id": vr["id"],
                "document": vr["document"],
                "distance": round(vr["distance"], 4),
                "metadata": vr["metadata"],
            }
            for vr in search_result["vector_results"][:5]
        ],
        "mentioned_entities": search_result["mentioned_entities"],
        "graph_results": search_result["graph_results"][:20],
    }


# ── Раздача статики ───────────────────────────────────────────────

# API роуты объявлены выше — статика монтируется ниже
# Важно: StaticFiles с html=True будет сам отдавать index.html для "/"
app.mount("/", StaticFiles(directory=str(BASE_DIR), html=True), name="static")


if __name__ == "__main__":
    import uvicorn
    print("🚀 Сервер запущен: http://localhost:8000")
    print("   Документация API: http://localhost:8000/docs")
    print("   Статистика:       http://localhost:8000/api/stats")
    print("   Сущности:         http://localhost:8000/api/entities")
    print("   Граф:             http://localhost:8000/api/graph")
    uvicorn.run(app, host="0.0.0.0", port=8000, log_level="info")
