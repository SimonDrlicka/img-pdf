@echo off
REM Zostavi scan_to_pdf.exe (spustit na Windows s nainstalovanym Pythonom 3.10+)
cd /d "%~dp0"
python -m venv .venv-build || goto :error
call .venv-build\Scripts\activate.bat
python -m pip install --upgrade pip
pip install opencv-python-headless numpy pillow pillow-heif pyinstaller || goto :error
pyinstaller --onefile --windowed --name scan_to_pdf --collect-submodules pillow_heif scan_to_pdf.py || goto :error
echo.
echo Hotovo: dist\scan_to_pdf.exe
pause
exit /b 0
:error
echo Zostavenie zlyhalo.
pause
exit /b 1
