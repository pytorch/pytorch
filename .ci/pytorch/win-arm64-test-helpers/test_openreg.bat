@echo off
setlocal EnableExtensions

echo Running OpenReg tests...
pushd test
if not "%ERRORLEVEL%"=="0" exit /b %ERRORLEVEL%

python run_test.py --openreg --verbose
set "TEST_EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %TEST_EXIT_CODE%
