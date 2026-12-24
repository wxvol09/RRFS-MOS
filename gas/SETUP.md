# Option A Setup: GitHub Actions + GitHub Pages + Google Apps Script Emailer

Everything in this option runs at **\$0.00/month** on a **public** GitHub repository (unlimited standard Linux Actions minutes + free GitHub Pages + free Google Apps Script emails).

*(If you want a **private** repository, GitHub Pages requires GitHub Pro — in that case, GCP Cloud Run + Cloud Storage is the better \$0–\$0.10/mo host.)*

## 1. Push this repo to GitHub
```powershell
cd c:\Python\mos
git init
git add .
git commit -m "Initial RRFS/REFS MOS pipeline, dashboard, and automation"
git branch -M main
git remote add origin https://github.com/YOUR_USERNAME/YOUR_REPO.git
git push -u origin main
```

*(Note: check `data/archive/mos_training.sqlite` size before committing — GitHub enforces a 100 MB per-file hard limit. If it stays under 50–80 MB, committing directly works cleanly; if it grows larger over time, store it as a compressed release/artifact or move it to GCS.)*

## 2. Enable GitHub Pages & Actions permissions
1. Go to **Repository → Settings → Pages**.
2. Under **Build and deployment → Source**, choose **GitHub Actions**.
3. Go to **Repository → Settings → Actions → General → Workflow permissions** and select **Read and write permissions**.
4. Open the **Actions** tab, select **Run RRFS/REFS MOS & Deploy Pages**, and click **Run workflow** to trigger your first live cloud run.
5. Once green, your dashboard is live at:
   `https://YOUR_USERNAME.github.io/YOUR_REPO/`
   and the machine-readable data feed is at:
   `https://YOUR_USERNAME.github.io/YOUR_REPO/data/index.json`

## 3. Set up Google Apps Script (6-hour emailer)
1. Go to https://script.google.com and click **New project**.
2. Paste the contents of [`gas/Code.gs`](./Code.gs) into the editor.
3. Update `BASE_URL`, `DASHBOARD_URL`, `RECIPIENT`, and `STATIONS` (e.g., `["KOQT", "KTYS"]` if you only want those two in the email).
4. Click **Run** on `testSendNow` once to authorize `UrlFetchApp` + `MailApp` and verify the email lands in your inbox.
5. Click the **Triggers** (clock icon) → **Add Trigger**:
   - Choose function: `sendMosReport`
   - Event source: **Time-driven**
   - Type of time-based trigger: **Hour timer**
   - Select hour interval: **Every 6 hours**
   - Save.

The script saves `LAST_CYCLE_UTC` in `PropertiesService`, so you never receive duplicate emails if a cycle hasn't finished posting yet.
