@echo off
setlocal EnableExtensions

if not defined VCToolsInstallDir (
    echo MSVC environment is not initialized.
    exit /b 1
)
:: Keep Git Bash's link.exe from shadowing the MSVC linker.
set "PATH=%VCToolsInstallDir%bin\Host%VSCMD_ARG_HOST_ARCH%\%VSCMD_ARG_TGT_ARCH%;%PATH%"
set "DISTUTILS_USE_SDK=1"

echo Running OpenReg tests...
pushd test
if not "%ERRORLEVEL%"=="0" exit /b %ERRORLEVEL%

python run_test.py --openreg --verbose
set "TEST_EXIT_CODE=%ERRORLEVEL%"
popd
endlocal & exit /b %TEST_EXIT_CODE%
