"""One isolated Pi invocation per pass. Requires an image-capable model."""

import json
import subprocess
import sys
from pathlib import Path

from octopus.annotation.review import preview, validate


def ask(model: str, prompt: str, *extra: str) -> str:
    result = subprocess.run(
        [
            "pi",
            "--print",
            "--mode",
            "text",
            "--no-session",
            "--no-tools",
            "--no-mcp",
            "--no-extensions",
            "--no-skills",
            "--no-context-files",
            "--model",
            model,
            "@key.png",
            "@grid.png",
            "@context.jpg",
            *extra,
            prompt,
        ],
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        text=True,
        check=True,
        timeout=600,
    )
    return result.stdout


def main(model: str) -> None:
    request = json.load(sys.stdin)
    prompt = json.dumps(request)
    raw = ask(model, prompt + "\nFirst pass. Return proposed JSON for rendering.")
    if validate(raw, request).objects:
        preview(Path.cwd(), raw, Path("preview.png"))
        raw = ask(
            model,
            prompt + "\nInspect preview.png, correct the proposal and return final JSON.\n" + raw,
            "@preview.png",
        )
        validate(raw, request)
    sys.stdout.write(raw)


if __name__ == "__main__":
    main(sys.argv[1])
