@echo off
chcp 65001 >nul
cd /d "%~dp0"

set "PY=.venv\Scripts\python.exe"
if not exist "%PY%" set "PY=..\rag项目\.venv\Scripts\python.exe"
if not exist "%PY%" (
  echo [错误] 未找到 Python 虚拟环境。
  echo 请先在项目根目录执行：
  echo   python -m venv .venv
  echo   .venv\Scripts\python.exe -m pip install -r requirements.txt
  pause
  exit /b 1
)

set "PYTHONIOENCODING=utf-8"
set "PYTHONUTF8=1"
echo 正在启动 星河优选 · 智能客服 ...
echo 浏览器地址：http://127.0.0.1:8501
echo 按 Ctrl+C 可停止服务。
"%PY%" -m streamlit run app.py --server.address 127.0.0.1 --server.port 8501 --server.headless false --browser.gatherUsageStats false
if errorlevel 1 pause

