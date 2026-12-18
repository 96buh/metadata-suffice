import json
import shutil
from pathlib import Path


def write_gptq_config(source: Path, target: Path, config: dict[str, object]) -> None:
    model = json.loads((source / "config.json").read_text())
    model["quantization_config"]["checkpoint_format"] = "gptq_v2"
    quantization = {**config, "checkpoint_format": "gptq_v2"}
    target.mkdir(parents=True)
    (target / "quantize_config.json").write_text(json.dumps(quantization, indent=2))
    (target / "config.json").write_text(json.dumps(model, indent=2))
    for filename in (
        "tokenizer.json",
        "tokenizer_config.json",
        "tokenizer.model",
        "chat_template.jinja",
        "special_tokens_map.json",
        "generation_config.json",
        "added_tokens.json",
        "vocab.json",
        "merges.txt",
    ):
        path = source / filename
        if path.is_file():
            shutil.copy2(path, target / filename)
