@echo off
echo ========================================
echo DGM4 多模态内容审核系统
echo ========================================
echo.
echo 正在启动服务...
echo.

cd /d "%~dp0.."

REM 检查Python环境
python --version >nul 2>&1
if errorlevel 1 (
    echo [错误] 未找到Python，请先安装Python 3.8+
    pause
    exit /b 1
)

REM 检查依赖
python -c "import flask" >nul 2>&1
if errorlevel 1 (
    echo [提示] 正在安装依赖...
    pip install -r requirements.txt
)

REM 启动服务
echo [成功] 服务启动中...
echo [地址] http://127.0.0.1:7860
echo.
python saas_demo\app_enhanced.py

pause
