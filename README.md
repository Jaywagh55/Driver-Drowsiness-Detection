# Driver Drowsiness Detection

Simple driver drowsiness detection demo using OpenCV and MediaPipe.

Quick start

1. Create and activate a virtual environment (recommended):

```pwsh
python -m venv .venv
& ./.venv/Scripts/Activate.ps1
```

2. Install dependencies:

```pwsh
pip install -r requirements.txt
```

3. Create a `.env` file in the project root and add any Twilio credentials if you want SMS alerts (optional):

```
TWILIO_SID=your_sid
TWILIO_AUTH_TOKEN=your_auth_token
TWILIO_FROM=+1234567890
ALERT_TO=+0987654321
```

4. Run the app:

```pwsh
.venv\Scripts\python.exe main.py
```

Controls (runtime):
- f — toggle fullscreen
- t — toggle theme (dark/light)
- q — quit

To push this project to GitHub:

1. Create a new repo on GitHub (via web UI) or provide the remote URL.
2. Add the remote and push:

```pwsh
git remote add origin https://github.com/<your-username>/<repo>.git
git branch -M main
git push -u origin main
```

If you'd like, I can add the remote and push for you — provide the repo URL (or give permission to create a repo) and I'll push the current commit.
