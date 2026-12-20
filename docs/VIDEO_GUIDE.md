# Submission video: how to record it

Target length: 8 to 10 minutes. Record each scene separately, then join them. A mistake then costs you one scene, not the whole video.

## 1. Set up (once)

**Recorder.** Either works on Windows 11:

- **OBS Studio** (recommended, free, obsproject.com): Sources → + → *Display Capture*; Settings → Output → Recording format *MP4*; Settings → Video → 1920×1080, 30 fps. Check that the *Mic/Aux* bar moves when you speak. Press *Start Recording*.
- **Snipping Tool** (already installed): press `Win+Shift+R`, select the whole screen, switch the microphone on, press *Start*.

**Editor.** CapCut: import the clips, drag them onto the timeline in order, cut the waiting time (image builds, CI runs), export at 1080p MP4.

**Before you press record**

- [ ] Docker Desktop is running.
- [ ] Build once beforehand so the recording only shows the fast, cached build: `docker compose build && docker compose build ansible`
- [ ] The EC2 instance is running and its address opens in a browser (see [deploy/ec2/README.md](../deploy/ec2/README.md)).
- [ ] GitHub, the EC2 page and the Overleaf project are open in browser tabs.
- [ ] Terminal font is enlarged (`Ctrl` + `+`), browser zoom is 110–125%.
- [ ] Notifications are off (`Win+N` → Do not disturb).
- [ ] **No secrets on screen:** AWS account number, access keys, `.pem` files, e-mail inbox, GitHub tokens.

## 2. Scenes

Use your own words. The "Say" column is only a guide.

| # | Time | Show | Say |
|---|---|---|---|
| 0 | 0:30 | Title page of the PDF | Name, roll number, course, project title. "The system predicts diabetes when some lab tests are missing. It either decides or tells you which test to order next." |
| 1 | 1:00 | PDF: Figure 1 (framework), Table 1, Table 3 | "The dataset has 100,000 records. The baseline is a TabTransformer. Without HbA1c its accuracy falls from 92% to 60%. Our robust training gives 84.6%, and conformal thresholds tell us when to trust the answer." |
| 2 | 1:30 | Run the app, then use it (commands below) | "The frontend is Angular. The backend is PHP and runs the models itself, without Python." |
| 3 | 0:45 | GitHub: commit history, branches, `.gitignore`, `.env.example` | "Work is done on a branch and merged by pull request. Secrets are never committed; `.env.example` shows what is needed." |
| 4 | 1:15 | GitHub → Actions: the three green workflows; open *Integration and E2E* and expand its steps | "Backend, frontend and integration run separately, so a failure shows where the problem is." |
| 5 | 1:00 | `backend/Dockerfile`, `compose.yaml`, then `docker compose ps` | "Both images are multi-stage. The frontend waits until the backend is healthy." |
| 6 | 1:15 | AWS console: instance and security group; then the public address in the browser and one triage on it | "The same containers run on EC2. Only port 80 is public, and SSH only from my address." |
| 7 | 1:00 | Run Ansible twice | "The first run installs monitoring. The second reports `changed=0`, so the playbook is idempotent." |
| 8 | 0:45 | Overleaf: source on the left, PDF on the right; scroll to Section 5 | "The paper is in Elsevier format and includes the deployment pipeline and the limitations." |
| 9 | 0:20 | Public address again | "Limitations: the data are partly synthetic and this is not a medical device. Thank you." |

### Commands for scene 2

```bash
docker compose up -d --build --wait
docker compose ps
bash tests/e2e/api.sh
```

In the browser:

1. Open http://localhost:4200. Point at the green **PHP API connected** badge. Load the diabetic preset and show the result.
2. Click **Assess a record with missing labs**. Leave HbA1c empty and press **Assess record**: the system makes no decision, recommends HbA1c and lists what each result would mean.
3. Type `8.9` into HbA1c and press the button again: **Decision: diabetes likely**. This is the main result of the project, so take your time here.

To show the API itself (PowerShell):

```powershell
Invoke-RestMethod http://localhost:4200/api/triage -Method Post -ContentType 'application/json' -Body '{"age":52,"bmi":29,"glucose_fasting":110}' | ConvertTo-Json -Depth 5
```

### Commands for scene 7

Monitoring from an earlier run stays in the containers, so recreate them first. Otherwise the first run already reports `changed=0`.

```bash
docker compose up -d --force-recreate --wait
docker compose run --rm ansible      # changed=3 for each container
docker compose run --rm ansible      # changed=0 for each container
docker exec diabetes-backend curl -s http://127.0.0.1:9100/metrics | grep node_load1
```

## 3. Questions you may be asked

- **Why PHP if the models were trained in Python?** The trained model is only numbers. They are exported once; PHP does the arithmetic. A test compares 350 cases with the Python output.
- **Does attention help?** No. The same network without the Transformer is within 0.24 percentage points. The gain comes from training with simulated missing tests.
- **What is coverage?** The share of patients whose true label is in the answer set. At a 90% target we measure 94.7%.
- **Can it rule diabetes out?** No. About 1 in 5 low-risk results were wrong in testing, and the page says so.

## 4. Export and submit

Export as MP4 (H.264), 1080p. If the file is too large for the portal, upload it to Google Drive or as an *unlisted* YouTube video and test the link in a private browser window before you submit it.
