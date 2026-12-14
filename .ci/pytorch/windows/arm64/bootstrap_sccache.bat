@echo off

echo Dependency sccache installation started.

:: Pre-check for downloads and dependencies folders
if not exist "%DOWNLOADS_DIR%" mkdir %DOWNLOADS_DIR%
if not exist "%DEPENDENCIES_DIR%" mkdir %DEPENDENCIES_DIR%

:: Native ARM64 build. The x86_64 one runs under emulation, and sccache wraps
:: every compiler call. The URL is spelled out so the URL linter can check it.
set SCCACHE_NAME=sccache-v0.21.0-aarch64-pc-windows-msvc
set SCCACHE_SHA256=988c9033f0f3eef86bc999729eed1f24ab5ccac0e6f749605549e609f8f70c72
set DOWNLOAD_URL="https://github.com/mozilla/sccache/releases/download/v0.21.0/sccache-v0.21.0-aarch64-pc-windows-msvc.zip"
set INSTALLER_FILE=%DOWNLOADS_DIR%\sccache.zip

:: Download installer
echo Downloading sccache.zip...
curl -L --retry 3 -o "%INSTALLER_FILE%" %DOWNLOAD_URL%
if errorlevel 1 (
    echo "Failed to download sccache."
    exit /b 1
)

:: Verify the download
powershell -NoProfile -Command "if ((Get-FileHash -Algorithm SHA256 '%INSTALLER_FILE%').Hash -ne '%SCCACHE_SHA256%') { Write-Error 'sccache.zip SHA256 mismatch'; exit 1 }"
if errorlevel 1 exit /b 1

:: Install sccache
echo Extracting sccache.zip...
tar -xf "%INSTALLER_FILE%" -C %DEPENDENCIES_DIR%
cd %DEPENDENCIES_DIR%
ren %SCCACHE_NAME% sccache
cd ..

:: Check if installation was successful
if %errorlevel% neq 0 (
    echo "Failed to install sccache. (exitcode = %errorlevel%)"
    exit /b 1
)

:: Add to PATH
echo %DEPENDENCIES_DIR%\sccache\>> %GITHUB_PATH%

echo Dependency sccache installation finished.