"""Prepare and score an official REPOCOD subset with local pinned snapshots."""
import ast
import json
import random
import re
import shutil
import subprocess
import tempfile
import textwrap
from pathlib import Path

import pyarrow.parquet as pq

ROOT = Path.cwd()
STATE = ROOT / ".tmp/background-repocod"
RUN = ROOT / "runs/background-repocod"


def snapshot(repo):
    return ROOT / "third_party" / f"REPOCOD-{repo}"


def workspace(repo):
    target = STATE / repo
    if not target.exists():
        shutil.copytree(snapshot(repo), target, ignore=shutil.ignore_patterns(".git", "__pycache__"))
    return target


def node_for(code, name):
    def search(nodes, parts):
        for node in nodes:
            if getattr(node, "name", None) != parts[0]:
                continue
            if len(parts) == 1 and isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                return node
            if isinstance(node, ast.ClassDef) and len(parts) > 1:
                found = search(node.body, parts[1:])
                if found is not None:
                    return found
        return None

    tree = ast.parse(code)
    parts = name.split(".")
    for i in range(len(parts)):
        node = search(tree.body, parts[i:])
        if node is not None:
            return node
    raise ValueError(f"No function {name}")


def body_start(node):
    first = node.body[0]
    if isinstance(first, ast.Expr) and isinstance(first.value, ast.Constant) and isinstance(first.value.value, str):
        assert len(node.body) > 1 and first.end_lineno < node.body[1].lineno
        return first.end_lineno
    return first.lineno - 1


def substitute(code, start, end, indent, body):
    insertion = textwrap.indent(textwrap.dedent(body).strip("\n"), " " * indent) + "\n"
    lines = code.splitlines(keepends=True)
    result = "".join(lines[:start]) + insertion + "".join(lines[end:])
    compile(result, "<candidate>", "exec")
    return result


def test_repo(repo, tests, label, timeout=32):
    temp = STATE / "test-temp"
    temp.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=temp) as tmp:
        work = Path(tmp)
        env = {
            "PATH": "/usr/bin:/bin", "HOME": str(work), "XDG_CACHE_HOME": str(work),
            "MPLCONFIGDIR": str(work), "HYPOTHESIS_STORAGE_DIRECTORY": str(work / "hypothesis"),
            "TMPDIR": str(work), "PYTEST_DISABLE_PLUGIN_AUTOLOAD": "1", "PYTHONHASHSEED": "42",
            "OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1",
        }
        cmd = [str(ROOT / ".venv/bin/python"), "-B", str(ROOT / "src/repocod_sandbox.py"),
               str(repo), str(ROOT / ".venv/repocod-deps"), str(work), *tests]
        with (work / "stdout").open("wb") as log:
            try:
                result = subprocess.run(cmd, env=env, stdin=subprocess.DEVNULL, stderr=subprocess.STDOUT,
                                        stdout=log, timeout=timeout, start_new_session=True)
                status = result.returncode
            except subprocess.TimeoutExpired:
                status = -1
        text = (work / "stdout").read_text(errors="replace")
    if tests == ["--sandbox-probe"]:
        if status != 0:
            raise RuntimeError(f"Repository sandbox unavailable: {text[-1500:]}")
        return {}
    with (RUN / "pytest.log").open("a") as log:
        print(label, status, text[-4000:], file=log)
    lines = [line.removeprefix("AISYS_PYTEST ") for line in text.splitlines()
             if line.startswith("AISYS_PYTEST ")]
    if not lines:
        return {"status": status, "passed": 0, "failed": 0, "skipped": 0}
    outcomes = json.loads(lines[-1])
    assert outcomes["status"] == status
    return outcomes


def test_body(task, body, tests, label):
    repo = workspace(task["repository"])
    path = repo / task["module"]
    original = path.read_text()
    replacement = substitute(original, task["body_start"], task["body_end"], task["indent"], body)
    path.write_text(replacement)
    try:
        return test_repo(repo, tests, label)
    finally:
        path.write_text(original)


def corpus(repo_root, package):
    paths = sorted((repo_root / package).rglob("*.py"))
    blocks = []
    for path in paths:
        relative = path.relative_to(repo_root).as_posix()
        if any(p in {"tests", "testing", "benchmarks"} for p in path.parts) or path.name.startswith("test_"):
            continue
        lines = path.read_text(errors="replace").splitlines(keepends=True)
        for start in range(0, len(lines), 84):
            excerpt = "".join(lines[start:start + 84])
            words = set(re.findall(r"[A-Za-z_]\w{3,}", excerpt.lower()))
            blocks.append((relative, excerpt, words))
    return blocks


def build_inputs(row, masked, blocks, start, plan, tokenizer, make_prompt):
    module = row["target_module_path"]
    lines = masked.splitlines(keepends=True)
    spans = [(low, min(low + 64, len(lines))) for low in range(0, len(lines), 64)]
    spans.sort(key=lambda pair: (abs((pair[0] + pair[1]) // 2 - start), pair[0]))
    neighbors = [f"\n# {module} lines {lo + 1}–{hi}\n" + "".join(lines[lo:hi])
                 for lo, hi in spans[:8]]
    words = set(re.findall(r"[A-Za-z_]\w{3,}", row["prompt"].lower()))
    related = sorted((block for block in blocks if block[0] != module),
                     key=lambda entry: (-len(words & entry[2]), entry[0]))
    snippets = neighbors + [f"\n# {rel}\n{snippet}" for rel, snippet, _ in related[:24]]
    head = ("Implement the missing body of the specified Python function. "
            "Use the repository context below. Return only Python for the function body, "
            "with no explanation.\n\nRepository context:\n")
    tail = f"\n\nTarget file: {module}\nTarget function:\n{row['prompt']}\nMissing function body:"
    return make_prompt(tokenizer, head, tail, snippets, plan["input_tokens"], 16)


def load_data(plan):
    base = ".cache/huggingface/hub"
    plain = Path(base) / "datasets--lt-asset--REPOCOD" / "snapshots" / plan["dataset_revision"]
    unified = Path(base) / "datasets--lt-asset--REPOCOD_Unified" / "snapshots" / plan["unified_revision"]
    a = pq.read_table(plain / "data/test-00000-of-00001.parquet").to_pylist()
    b = pq.read_table(unified / "1.1/test-00000-of-00001.parquet").to_pylist()
    linked = {}
    for entry in b:
        project = entry["repo"].split("/")[-1]
        i = entry["instance_id"].rsplit("-", 1)[1]
        linked[project, i] = entry
    return a, linked


def prepare(plan, tokenizer, make_prompt):
    rows, unified = load_data(plan)
    rng = random.Random(plan["seed"])
    tasks, prompts, rejected = [], [], []
    repos = plan["repositories"]
    assert plan["documents"] % len(repos) == 0
    for repo, commit in repos.items():
        source = snapshot(repo)
        assert subprocess.check_output(["git", "-C", str(source), "rev-parse", "HEAD"], text=True).strip() == commit
        root = workspace(repo)
        test_repo(root, ["--sandbox-probe"], "sandbox probe")
        package = repo.replace("-", "_")
        blocks = corpus(source, package)
        chosen = 0
        pool = [row for row in rows if row["repository"] == repo and
                row["content_class"] in {"file-level", "repository-level"}]
        rng.shuffle(pool)
        for row in pool:
            official = unified.get((repo, row["repo_id"]))
            if not official:
                continue
            tests = official["evaluation"]["FAIL_TO_PASS"]
            if not tests or len(tests) > 16 or official["base_commit"] != commit:
                continue
            mod = row["target_module_path"]
            try:
                code = (source / mod).read_text()
                node = node_for(code, row["function_name"])
                original = "".join(code.splitlines(keepends=True)[node.lineno - 1:node.end_lineno])
                assert ast.dump(ast.parse(textwrap.dedent(original.strip("\n")))) == ast.dump(
                    ast.parse(textwrap.dedent(row["full_function"].strip("\n")))
                )
                start = body_start(node)
                indent = node.body[-1].col_offset
                masked = substitute(code, start, node.end_lineno, indent, "pass")
                ids = build_inputs(row, masked, blocks, start, plan, tokenizer, make_prompt)
            except (ValueError, AssertionError, SyntaxError, OSError) as exc:
                rejected.append((official["instance_id"], f"context: {type(exc).__name__} {exc}"))
                continue
            if len(ids) < 4096:
                rejected.append((official["instance_id"], f"short context: {len(ids)}"))
                continue
            task = {"id": official["instance_id"], "repository": repo, "module": mod,
                    "function": row["function_name"], "content_class": row["content_class"],
                    "body_start": start, "body_end": node.end_lineno, "indent": indent,
                    "commit": commit, "official_tests": tests}
            gold = test_repo(root, tests, f"{task['id']} baseline")
            if gold["status"] or not gold["passed"] or gold["skipped"]:
                rejected.append((task["id"], f"gold: {gold}"))
                continue
            mask = test_body(task, "pass", [tests[0]], f"{task['id']} masked")
            if mask["status"] != 1 or not mask["failed"]:
                rejected.append((task["id"], f"masked: {mask}"))
                continue
            task.update(gold_test_result=gold, masked_probe_result=mask)
            tasks.append(task)
            prompts.append(ids)
            chosen += 1
            print(f"Validated {task['id']} {len(ids)} tokens, {len(tests)} tests", flush=True)
            if chosen == plan["documents"] // len(repos):
                break
        (RUN / "rejected.json").write_text(json.dumps(rejected, indent=2) + "\n")
        if chosen != plan["documents"] // len(repos):
            raise RuntimeError(f"{repo}: only {chosen} executable validated tasks")
    return tasks, prompts


def extract_body(text, name):
    found = re.search(r"\x60{3}(?:python|py)?\s*(.*?)\x60{3}", text, flags=re.S | re.I)
    code = textwrap.dedent(found.group(1) if found else text).strip("\n")
    if not code.strip():
        raise ValueError("Empty candidate")
    tree = ast.parse(code)
    if len(tree.body) == 1 and isinstance(tree.body[0], (ast.FunctionDef, ast.AsyncFunctionDef)):
        node = tree.body[0]
        if node.name == name.rsplit(".", 1)[-1]:
            start = body_start(node)
            return textwrap.dedent("\n".join(code.splitlines()[start:node.end_lineno]))
    return code


def grade(task, candidates):
    repo = workspace(task["repository"])
    code = (repo / task["module"]).read_text()
    for index, candidate in enumerate(candidates):
        try:
            body = extract_body(candidate["response"], task["function"])
            substitute(code, task["body_start"], task["body_end"], task["indent"], body)
        except (ValueError, SyntaxError):
            candidate["syntax_valid"] = False
            continue
        candidate["syntax_valid"] = True
        result = test_body(task, body, task["official_tests"], f"{task['id']} candidate {index}")
        return {"selected_candidate": index, "syntax_found": True,
                "correct": result["status"] == 0 and result["passed"] == task["gold_test_result"]["passed"]
                and not result["skipped"], "test_result": result}
    return {"selected_candidate": 0, "syntax_found": False, "correct": False, "test_result": None}
