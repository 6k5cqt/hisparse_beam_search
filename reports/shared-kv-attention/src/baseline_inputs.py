"""Deterministic LongBench input for the baseline checks."""
import json
from pathlib import Path
from zipfile import ZipFile


def long_prompt(tokenizer, length):
    data = Path(Path("runs/setup/longbench.path").read_text().strip()) / "data.zip"
    with ZipFile(data) as archive:
        member = next(name for name in archive.namelist() if name.endswith("/narrativeqa.jsonl"))
        for row, line in enumerate(archive.read(member).splitlines()):
            doc = json.loads(line)
            tokens = tokenizer.encode(doc["context"], add_special_tokens=False)
            if len(tokens) < length:
                continue
            intro = tokenizer.encode("Read this story.\n", add_special_tokens=False)
            question = tokenizer.encode("\nQuestion: " + doc["input"] + "\nAnswer:", add_special_tokens=False)
            keep = length - len(intro) - len(question)
            assert keep > 0
            return intro + tokens[:keep] + question, {"subset": "narrativeqa", "row": row, "id": doc.get("_id")}
    raise RuntimeError("No narrativeqa document fits the 8K fixture")


