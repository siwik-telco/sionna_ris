@echo off
REM ============================================================================
REM  Scenariusz 02 - Poznan, aNB przy aptece Ziko. Uruchamia poznan_scenario.py.
REM  Pierwsze uruchomienie pobiera Pythona 3.11 i biblioteki (kilka minut),
REM  kolejne startuja od razu. Wyniki: results\<data>...\
REM ============================================================================
cd /d "%~dp0"

REM --- narzedzie uv (instaluje Pythona i biblioteki z naglowka skryptu) ---
where uv >nul 2>nul
if %errorlevel%==0 (
    set "UV=uv"
) else (
    py -m uv --version >nul 2>nul
    if errorlevel 1 (
        echo Instaluje narzedzie uv...
        py -m pip install --user --quiet uv
    )
    set "UV=py -m uv"
)

%UV% run poznan_scenario.py
echo.
echo Wyniki sa w folderze: %~dp0results
pause
