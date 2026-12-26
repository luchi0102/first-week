"""从 ModelScope 下载本项目需要的本地模型（支持断点续传与分片并发）。

用法：
    .venv\\Scripts\\python.exe scripts\\download_models.py
    .venv\\Scripts\\python.exe scripts\\download_models.py --model embedding
"""
from __future__ import annotations

import argparse
import hashlib
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
MODEL_ROOT = ROOT / "models"
API = "https://www.modelscope.cn/api/v1/models/{model}/repo/files"
DOWNLOAD = "https://www.modelscope.cn/models/{model}/resolve/master/{path}"
HEADERS = {"User-Agent": "rag-course-project/1.0"}

MODELS = {
    "embedding": {
        "repo": "BAAI/bge-small-zh-v1.5",
        "local": "bge-small-zh-v1.5",
        "files": [
            "config.json",
            "config_sentence_transformers.json",
            "model.safetensors",
            "modules.json",
            "sentence_bert_config.json",
            "special_tokens_map.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.txt",
            "1_Pooling/config.json",
        ],
    },
    "llm": {
        "repo": "Qwen/Qwen2.5-1.5B-Instruct",
        "local": "Qwen2.5-1.5B-Instruct",
        "files": [
            "config.json",
            "generation_config.json",
            "merges.txt",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
        ],
    },
}

CHUNK_SIZE = 24 * 1024 * 1024
WORKERS = 6


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def repo_metadata(repo: str, root: str = "") -> dict[str, dict]:
    response = requests.get(
        API.format(model=repo), params={"Revision": "master", "Root": root}, timeout=30
    )
    response.raise_for_status()
    payload = response.json()
    if payload.get("Code") != 200:
        raise RuntimeError(f"读取模型仓库失败：{payload.get('Message')}")
    return {item["Path"]: item for item in payload["Data"]["Files"]}


def fetch_part(model: str, path: str, start: int, end: int, target: Path) -> None:
    """下载一个 HTTP Range 分片，失败时自动重试并支持断点续传。"""
    expected = end - start + 1
    url = DOWNLOAD.format(model=model, path=path)
    target.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(1, 5):
        offset = target.stat().st_size if target.exists() else 0
        if offset == expected:
            return
        if offset > expected:
            target.unlink()
            offset = 0
        headers = dict(HEADERS)
        headers["Range"] = f"bytes={start + offset}-{end}"
        try:
            with requests.get(
                url, headers=headers, stream=True, timeout=(30, 120)
            ) as response:
                response.raise_for_status()
                with target.open("ab") as stream:
                    for block in response.iter_content(1024 * 512):
                        if block:
                            stream.write(block)
            if target.exists() and target.stat().st_size == expected:
                return
            raise IOError(f"分片长度不符（{target.stat().st_size if target.exists() else 0}/{expected}）")
        except Exception as exc:  # noqa: BLE001 - 网络下载需要重试任何请求异常
            if attempt == 4:
                raise RuntimeError(f"下载失败：{path} [{start}-{end}]：{exc}") from exc
            time.sleep(2 * attempt)


def download_one(repo: str, path: str, info: dict, target: Path) -> None:
    size = int(info["Size"])
    expected_hash = info.get("Sha256", "")
    if target.exists() and target.stat().st_size == size:
        if not expected_hash or sha256(target) == expected_hash:
            print(f"  [跳过] {path} 已存在且校验通过", flush=True)
            return
    target.parent.mkdir(parents=True, exist_ok=True)
    url = DOWNLOAD.format(model=repo, path=path)
    started = time.time()
    if size <= CHUNK_SIZE:
        temporary = target.with_suffix(target.suffix + ".download")
        for attempt in range(1, 5):
            try:
                with requests.get(url, headers=HEADERS, stream=True, timeout=(30, 120)) as r:
                    r.raise_for_status()
                    with temporary.open("wb") as stream:
                        for block in r.iter_content(1024 * 512):
                            if block:
                                stream.write(block)
                if temporary.stat().st_size == size:
                    break
                raise IOError("文件长度不符")
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * attempt)
        temporary.replace(target)
    else:
        parts_dir = target.parent / (target.name + ".parts")
        parts_dir.mkdir(exist_ok=True)
        ranges = []
        for index, start in enumerate(range(0, size, CHUNK_SIZE)):
            end = min(start + CHUNK_SIZE - 1, size - 1)
            ranges.append((index, start, end))
        print(f"  [分片下载] {path}（{size / 1024 / 1024:.1f} MB，{len(ranges)} 片 × {WORKERS} 并发）", flush=True)
        with ThreadPoolExecutor(max_workers=WORKERS) as pool:
            futures = {
                pool.submit(fetch_part, repo, path, start, end, parts_dir / f"{index:03d}.part"): index
                for index, start, end in ranges
            }
            for future in as_completed(futures):
                future.result()
        temporary = target.with_suffix(target.suffix + ".download")
        with temporary.open("wb") as stream:
            for index, _, _ in ranges:
                stream.write((parts_dir / f"{index:03d}.part").read_bytes())
        if temporary.stat().st_size != size:
            raise RuntimeError(f"合并后的文件长度不符：{path}")
        temporary.replace(target)
        for item in parts_dir.iterdir():
            item.unlink()
        parts_dir.rmdir()
    if expected_hash and sha256(target) != expected_hash:
        raise RuntimeError(f"SHA-256 校验失败：{path}")
    cost = time.time() - started
    print(
        f"  [完成] {path}（{size / 1024 / 1024:.1f} MB，{cost:.1f} 秒）",
        flush=True,
    )


def download_model(kind: str, only_files: list[str] | None = None) -> None:
    config = MODELS[kind]
    repo = config["repo"]
    print(f"\n>>> {repo} -> models/{config['local']}", flush=True)
    metadata = repo_metadata(repo)
    files = config["files"]
    if only_files:
        files = [name for name in files if name in only_files]
    total = 0
    directory_cache: dict[str, dict[str, dict]] = {"": metadata}
    for path in files:
        directory, _, _ = path.rpartition("/")
        if directory and directory not in directory_cache:
            directory_cache[directory] = repo_metadata(repo, directory)
        info = directory_cache[directory].get(path)
        if info is None:
            raise KeyError(f"仓库中不存在文件：{path}")
        size = int(info["Size"])
        total += size
        download_one(repo, path, info, MODEL_ROOT / config["local"] / path)
    print(f">>> {repo} 下载完成，共 {total / 1024 / 1024:.1f} MB", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="下载本地 Embedding 与 LLM 模型")
    parser.add_argument(
        "--model", choices=["all", "embedding", "llm"], default="all", help="要下载的模型"
    )
    parser.add_argument("--only", nargs="*", help="仅供调试：只下载指定文件名")
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    kinds = ["embedding", "llm"] if args.model == "all" else [args.model]
    for kind in kinds:
        download_model(kind, args.only)


if __name__ == "__main__":
    main()
