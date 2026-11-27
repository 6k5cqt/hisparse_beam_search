"""Prepare BIRD prompts and grade model SQL using read-only SQLite."""
import csv
import json
import random
import re
import sqlite3
import time
from collections import Counter, defaultdict, deque
from pathlib import Path

ROOT = Path(".cache/bird/dev_20240627")
REVISION = "837584317bf7e3d86a3f6d257bd5553b7e03e171"
ARCHIVE_SHA256 = "cdd6d19faeb45a23970b98d3ef6c40a87987c95459c2cf12076897a60cf5a630"
ALLOWED = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION, sqlite3.SQLITE_RECURSIVE}


def database(name):
    return ROOT / "dev_databases" / name / f"{name}.sqlite"


def connect(name):
    conn = sqlite3.connect(database(name).absolute().as_uri() + "?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    return conn


def execute(name, sql):
    conn = connect(name)
    conn.set_authorizer(lambda action, p1, p2, db, source:
                        sqlite3.SQLITE_OK if action in ALLOWED and p2 != "load_extension"
                        else sqlite3.SQLITE_DENY)
    deadline = time.monotonic() + 3
    conn.set_progress_handler(lambda: int(time.monotonic() >= deadline), 10000)
    try:
        rows = conn.execute(sql).fetchmany(100001)
        if len(rows) > 100000:
            return None, "row limit"
        return frozenset(rows), None
    except (sqlite3.Error, OverflowError, ValueError) as exc:
        return None, str(exc)
    finally:
        conn.close()


def quote(name):
    return '"' + name.replace('"', '""') + '"'


def schema_context(name):
    conn = connect(name)
    root = database(name).parent / "database_description"
    with conn:
        tables = conn.execute(
            "SELECT name, sql FROM sqlite_schema WHERE type='table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        details, samples = [], []
        for table, ddl in tables:
            details.append(ddl)
            descriptions = root / f"{table}.csv"
            if descriptions.exists():
                text = descriptions.read_bytes()
                try:
                    decoded = text.decode("utf-8-sig")
                except UnicodeDecodeError:
                    decoded = text.decode("latin-1")
                for row in csv.DictReader(decoded.splitlines()):
                    fields = [str(v).strip()[:180] for v in row.values() if v and not isinstance(v, list)]
                    if fields:
                        details.append(" | ".join(fields))
            cursor = conn.execute(f"SELECT * FROM {quote(table)} LIMIT 100")
            column_names = [field[0] for field in cursor.description]
            rows = [json.dumps([str(v)[:90] if isinstance(v, (str, bytes)) else v for v in row],
                               ensure_ascii=False) for row in cursor.fetchall()]
            samples.append(deque([f"Examples for {table} with columns {column_names}:", *rows]))
    conn.close()
    examples = []
    while any(samples):
        for index, group in enumerate(samples):
            if group:
                examples.append(f"{tables[index][0]}: {group.popleft()}\n")
    return "\n".join(details), examples


def prepare(plan, tokenizer, make_prompt):
    by_level = defaultdict(lambda: defaultdict(list))
    rng = random.Random(plan["seed"])
    for row in json.loads((ROOT / "dev.json").read_text()):
        by_level[row["difficulty"]][row["db_id"]].append(row)
    tasks, prompts, contexts = [], [], {}
    per_level = plan["documents"] // len(by_level)
    assert per_level * len(by_level) == plan["documents"]
    for level, by_db in sorted(by_level.items()):
        db_ids = sorted(by_db)
        rng.shuffle(db_ids)
        for rows in by_db.values():
            rng.shuffle(rows)
        taken = 0
        while taken < per_level and any(by_db.values()):
            for db in db_ids:
                if not by_db[db]:
                    continue
                row = by_db[db].pop()
                if db not in contexts:
                    contexts[db] = schema_context(db)
                schema, samples = contexts[db]
                answer, error = execute(db, row["SQL"])
                if error is not None:
                    print(f"Gold failed {row['question_id']}: {error}", flush=True)
                    continue
                head = ("You are given a SQLite database. Write one read-only SELECT query that "
                        "answers the question. Return only SQL.\n\nDatabase schema and column descriptions:\n"
                        + schema + "\n\nExample database rows:\n")
                tail = (f"\n\nQuestion: {row['question']}\nEvidence: {row['evidence']}\n"
                        "Answer with a single SQL query.")
                try:
                    ids = make_prompt(tokenizer, head, tail, samples, plan["input_tokens"], 16)
                except ValueError:
                    print(f"Schema too long {row['question_id']}", flush=True)
                    continue
                task = {"id": row["question_id"], "database": db, "difficulty": level,
                        "gold_sql": row["SQL"], "gold_row_set_size": len(answer)}
                tasks.append(task)
                prompts.append(ids)
                taken += 1
                if taken == per_level:
                    break
        assert taken == per_level, (level, taken)
    return tasks, prompts


def grade(task, candidates):
    gold, error = execute(task["database"], task["gold_sql"])
    if error is not None:
        raise RuntimeError(f"Gold query for {task['id']} failed: {error}")
    votes, indices, seen = Counter(), {}, set()
    for index, candidate in enumerate(candidates):
        text = candidate["response"].strip()
        match = re.search(r"\x60{3}(?:sql)?\s*(.*?)\x60{3}", text, flags=re.I | re.S)
        sql = match.group(1).strip() if match else text
        result, error = execute(task["database"], sql)
        candidate.update(sql=sql, executable=error is None, execution_error=error,
                         correct=error is None and result == gold)
        normalized = sql.strip().rstrip(";")
        if error is None and normalized not in seen:
            seen.add(normalized)
            votes[result] += 1
            indices.setdefault(result, index)
    selected = indices[max(votes, key=lambda rows: (votes[rows], -indices[rows]))] if votes else 0
    return {"selected_candidate": selected, "top1_correct": candidates[0]["correct"],
            "correct": candidates[selected]["correct"],
            "any_correct": any(c["correct"] for c in candidates)}
