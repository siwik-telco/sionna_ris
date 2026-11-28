@echo off
REM ============================================================================
REM  Scenariusz 03 - Poznan, aNB celujacy w ul. Wroclawska.
REM  Menu wyboru skryptu. Pierwsze uruchomienie pobiera Pythona 3.11
REM  i biblioteki (kilka minut), kolejne startuja od razu.
REM  Kazdy skrypt zapisuje wyniki do nowego podfolderu w results\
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

:menu
echo.
echo  ================= SCENARIUSZ 03: POZNAN / WROCLAWSKA =================
echo   1  Mapa zasiegu: moc i RSSI bez RIS            (poznan_scenario.py, ~2 min)
echo   2  Wiazka anteny aNB: 3D, przekroje, na mapie  (wiazka_anteny.py,  ~20 s)
echo   3  Ray tracing: sciezki fal do UE na ulicach   (raytracing.py,     ~2 min)
echo   4  Punkty odbic fali od scian, dachow, gruntu  (punkty_odbic.py,   ~2 min)
echo   5  Widok z ulicy (oczy pieszego) + odbicia     (widok_z_ulicy.py,  ~3 min)
echo   6  Wszystko po kolei
echo   0  Wyjscie
echo  ======================================================================
set "WYBOR="
set /p WYBOR="Wybierz numer: "

if "%WYBOR%"=="1" (%UV% run poznan_scenario.py & goto koniec)
if "%WYBOR%"=="2" (%UV% run wiazka_anteny.py & goto koniec)
if "%WYBOR%"=="3" (%UV% run raytracing.py & goto koniec)
if "%WYBOR%"=="4" (%UV% run punkty_odbic.py & goto koniec)
if "%WYBOR%"=="5" (%UV% run widok_z_ulicy.py & goto koniec)
if "%WYBOR%"=="6" (
    %UV% run poznan_scenario.py
    %UV% run wiazka_anteny.py
    %UV% run raytracing.py
    %UV% run punkty_odbic.py
    %UV% run widok_z_ulicy.py
    goto koniec
)
if "%WYBOR%"=="0" exit /b
echo Nieznany wybor.
goto menu

:koniec
echo.
echo Wyniki sa w folderze: %~dp0results
pause
goto menu
