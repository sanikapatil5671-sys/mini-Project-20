# Number Plate Detection - Single Code Project

Easy VS Code project. Main code is only `app.py`.

## Used
Python, OpenCV, NumPy, Pandas, Matplotlib, Flask, SQLite, Tkinter, HTML, CSS, JavaScript.

## Run commands in VS Code terminal

```powershell
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open:

```text
http://127.0.0.1:5000
```

## Optional Tkinter Desktop Mode

```powershell
python app.py --desktop
```

## Important
This project detects number plate area. It does not read plate text/OCR.
Use clear vehicle images for best result.


## Matplotlib Error Fix

This fixed version does not import Matplotlib when the app starts.
If your Python 3.14 Matplotlib gives `ft2font` error, the app will still run and chart will be created using OpenCV fallback.

Recommended stable Python for college projects: Python 3.11 or Python 3.12.
