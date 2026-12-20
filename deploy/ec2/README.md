# Deploy on AWS EC2

[setup.sh](setup.sh) installs Docker, downloads the code and starts the application. You paste it in when you create the instance, so no manual installation is needed.

The script clones the `main` branch of the public GitHub repository, so **merge your work into `main` first**.

## 1. Launch the instance

EC2 console → **Launch instance**:

| Setting | Value |
|---|---|
| Name | `diabetes-triage` |
| Image | Ubuntu Server 24.04 LTS (64-bit x86) |
| Instance type | `t3.small`, or `t3.micro` if your free plan only covers that (slower build) |
| Key pair | Create one and keep the `.pem` file outside the repository |
| Security group | Two inbound rules: **HTTP, port 80, from 0.0.0.0/0** and **SSH, port 22, from My IP** |
| Storage | 20 GiB gp3 |
| Advanced details → User data | The full content of `setup.sh` |

Do not open ports 5000 or 4200. The API is reached through port 80.

## 2. Check it

The first start builds both images, which takes several minutes. Then open `http://<public IPv4 address>/`. Use `http`, not `https`.

From your computer:

```bash
curl http://<address>/api/health     # "status":"healthy","models_loaded":true
```

If the page does not open, connect over SSH and read the log:

```bash
ssh -i path/to/key.pem ubuntu@<address>
sudo tail -n 50 /var/log/cloud-init-output.log
cd /opt/diabetes-triage && sudo docker compose ps
```

## 3. Install monitoring

```bash
cd /opt/diabetes-triage
sudo docker compose run --rm ansible
```

## 4. Update after a change

```bash
sudo bash /opt/diabetes-triage/deploy/ec2/setup.sh
```

## 5. Stop paying

The instance is charged while it runs. After grading, choose **Instance state → Terminate**. The public address also changes when you stop and start the instance, so do not stop it between recording the video and grading.
