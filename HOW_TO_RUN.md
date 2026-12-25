# How to run in VS Code

1. Install Python 3.10 or newer (on Windows, tick **Add Python to PATH**).
2. In VS Code: **File > Open Folder** and pick `sales_forecasting_project`. Install the recommended Python extensions.
3. **Terminal > Run Task > Setup project** (needs internet, runs once).
4. **Ctrl+Shift+P > Python: Select Interpreter** and choose the one inside `.venv`.
5. Open **Run and Debug** (Ctrl+Shift+D), choose **Web app (Streamlit)** and press **F5**.

The app opens at http://localhost:8501. Click **Run forecast**.

## Terminal alternative (Windows)

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements.txt
    .\.venv\Scripts\python.exe -m streamlit run app.py
