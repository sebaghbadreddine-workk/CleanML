@echo off
set PYTHONIOENCODING=utf-8
echo ===================================================
echo [1/3] Running Primary Bank Fraud Pipeline Test...
echo ===================================================
python tests\test_bank_fraud.py
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo ===================================================
echo [2/3] Running Genericity & Mixed Formatting Test...
echo ===================================================
python tests\test_genericity.py
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo ===================================================
echo [3/3] Running FastAPI REST Endpoints Test...
echo ===================================================
python tests\test_api_endpoints.py
if %errorlevel% neq 0 exit /b %errorlevel%

echo.
echo ===================================================
echo ALL 3 TEST SUITES PASSED WITH 100%% SUCCESS!
echo ===================================================

