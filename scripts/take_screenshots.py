"""启动本地 Streamlit，并用真实浏览器输出作业要求的三张截图。

依赖（仅生成截图时需要）：
    pip install -r requirements-dev.txt
    python -m playwright install msedge   # 若本机没有 Edge，可改为 chromium

用法：
    python scripts/take_screenshots.py
    python scripts/take_screenshots.py --port 8770

截图不是后期绘制的示意图：脚本访问真实的 Streamlit 页面，截取当前渲染结果。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = ROOT / "docs" / "screenshots"

SHOTS = {
    "home": {
        "url": "/?page=chat",
        "wait_text": "您好，我是",
        "file": "01_streamlit前端主页面.png",
    },
    "history": {
        "url": "/?page=history&conversation=demo-return",
        "wait_text": "RAG 知识库对话记录",
        "file": "02_RAG知识库对话记录.png",
    },
    "vector": {
        "url": "/?page=vector",
        "wait_text": "向量知识库数据",
        "file": "03_向量知识库embedding_metadata数据.png",
    },
}


def _wait_health(base_url: str, timeout: float = 60.0) -> None:
    deadline = time.time() + timeout
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(
                base_url + "/_stcore/health", timeout=3
            ) as response:
                if response.status == 200 and response.read().strip() == b"ok":
                    return
        except Exception:  # noqa: BLE001 - 服务尚未启动时继续轮询
            pass
        time.sleep(0.5)
    raise TimeoutError(f"Streamlit 服务在 {timeout:.0f} 秒内未就绪：{base_url}")


def _wait_page(page: Any, wait_text: str) -> None:
    # 等导航和主内容都渲染完成；Streamlit 的首轮脚本可能会 rerun 一次。
    page.locator('[data-testid="stRadioOption"]').first.wait_for(timeout=40000)
    page.get_by_text(wait_text, exact=False).first.wait_for(timeout=40000)
    page.wait_for_timeout(1800)
    page.evaluate("document.fonts.ready")
    page.wait_for_timeout(600)


def _fit_viewport_to_content(page: Any, width: int = 1600) -> tuple[int, int]:
    """Streamlit 的滚动条在 stMain 内，返回完整截取所需的窗口高度。"""
    scroll_height = int(
        page.locator('[data-testid="stMain"]').evaluate("element => element.scrollHeight")
    )
    height = max(1000, scroll_height + 6)
    page.set_viewport_size({"width": width, "height": height})
    page.wait_for_timeout(700)
    # 浏览器高度变化后布局可能微调，按最终 scrollHeight 再校准一次。
    final_height = int(
        page.locator('[data-testid="stMain"]').evaluate("element => element.scrollHeight")
    )
    if final_height + 4 > height:
        height = final_height + 8
        page.set_viewport_size({"width": width, "height": height})
        page.wait_for_timeout(500)
    return width, height


def take_screenshots(base_url: str, output_dir: Path) -> list[Path]:
    # 浏览器自动化的临时目录放在工作区内，避免受限环境下临时目录权限问题。
    tmp_root = ROOT / ".tmp" / "playwright"
    tmp_root.mkdir(parents=True, exist_ok=True)
    os.environ["TEMP"] = str(tmp_root)
    os.environ["TMP"] = str(tmp_root)
    os.environ["TMPDIR"] = str(tmp_root)
    from playwright.sync_api import sync_playwright

    output_dir.mkdir(parents=True, exist_ok=True)
    results: list[Path] = []
    with sync_playwright() as playwright:
        browser = None
        for channel in ("msedge", None):
            try:
                browser = playwright.chromium.launch(
                    channel=channel, headless=True
                )
                break
            except Exception:  # noqa: BLE001 - 没有 Edge 时回退 Playwright Chromium
                continue
        if browser is None:
            raise RuntimeError(
                "无法启动 Edge/Chromium。请运行：python -m playwright install chromium"
            )
        try:
            for name, shot in SHOTS.items():
                context = browser.new_context(
                    viewport={"width": 1600, "height": 1000},
                    device_scale_factor=1,
                    locale="zh-CN",
                )
                page = context.new_page()
                errors: list[str] = []
                page.on(
                    "console",
                    lambda message, bucket=errors: bucket.append(message.text)
                    if message.type == "error"
                    else None,
                )
                page.goto(base_url + shot["url"], wait_until="domcontentloaded", timeout=40000)
                _wait_page(page, shot["wait_text"])
                if name in {"history", "vector"}:
                    _fit_viewport_to_content(page)
                # 对首页显式等待快捷按钮与聊天输入框，防止截到 rerun 的中间状态。
                if name == "home":
                    page.get_by_role("button", name="订单满多少元可以包邮？").wait_for(
                        timeout=20000
                    )
                    page.get_by_test_id("stChatInput").wait_for(timeout=20000)
                    page.wait_for_timeout(600)
                if name == "history":
                    page.get_by_text("退换货与退款到账").first.wait_for(timeout=20000)
                    page.get_by_text("自签收次日起 7 个自然日内").first.wait_for(
                        timeout=20000
                    )
                if name == "vector":
                    page.get_by_text("表 embedding_metadata · 键值视图").first.wait_for(
                        timeout=20000
                    )
                    page.locator('[data-testid="stDataFrame"]').first.wait_for(timeout=20000)
                    page.wait_for_timeout(700)
                target = output_dir / shot["file"]
                page.screenshot(path=str(target), full_page=False)
                result = page.evaluate(
                    "() => ({width: window.innerWidth, height: window.innerHeight})"
                )
                print(
                    f"[已生成] {target}  {result['width']} × {result['height']}",
                    flush=True,
                )
                if errors:
                    print(f"  [提示] 页面控制台消息：{errors[:3]}", flush=True)
                results.append(target)
                context.close()
        finally:
            browser.close()
    return results


def main() -> None:
    parser = argparse.ArgumentParser(description="生成智能客服系统三张真实页面截图")
    parser.add_argument("--port", type=int, default=8770, help="临时 Streamlit 端口")
    parser.add_argument(
        "--keep-server",
        action="store_true",
        help="截图后不关闭临时 Streamlit 服务（仅调试用）",
    )
    args = parser.parse_args()
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")

    base_url = f"http://127.0.0.1:{args.port}"
    log_path = ROOT / "outputs" / "take_screenshots_server.log"
    log_path.parent.mkdir(exist_ok=True)
    env = os.environ.copy()
    env["PYTHONIOENCODING"] = "utf-8"
    env["PYTHONUTF8"] = "1"
    command = [
        sys.executable,
        "-m",
        "streamlit",
        "run",
        str(ROOT / "app.py"),
        "--server.port",
        str(args.port),
        "--server.address",
        "127.0.0.1",
        "--server.headless",
        "true",
        "--browser.gatherUsageStats",
        "false",
    ]
    print(f"[启动] Streamlit -> {base_url}", flush=True)
    with log_path.open("w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            command,
            cwd=str(ROOT),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
        )
        try:
            _wait_health(base_url)
            print("[就绪] 服务健康检查通过，开始真实浏览器截图", flush=True)
            paths = take_screenshots(base_url, OUTPUT_DIR)
            print(f"[完成] 共生成 {len(paths)} 张截图：{OUTPUT_DIR}", flush=True)
        finally:
            if not args.keep_server:
                process.terminate()
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=10)
                print("[清理] 临时 Streamlit 服务已关闭", flush=True)


if __name__ == "__main__":
    main()
