# Azure Iris ML + CRUD MLOps Pipeline (`azure-iris-mlops`)

End-to-end deployment of a production-ready **FastAPI** application serving a **scikit-learn Random Forest** Iris classifier alongside full **CRUD** operations, containerized with **Docker**, stored in **Azure Container Registry (ACR)**, deployed on an **Azure VM Scale Set (VMSS)** behind a **Standard Load Balancer**, with **Azure Monitor Auto-Scaling** and **GitHub Actions CI/CD**.

---

## Architecture Overview

1. **ML & API Layer:** Python 3.13, FastAPI, Pydantic, scikit-learn (`model.pkl`), structured JSON logging, `/live_check` and `/ready_check` health probes, and Pytest unit tests (`test_main.py`).
2. **Container & Registry:** Multi-layer `Dockerfile` built and pushed to Azure Container Registry (`acriris30182.azurecr.io/iris-api:latest`).
3. **Compute & Networking (`eastasia`, `Standard_B2als_v2`):**
   * **Azure VM Scale Set (`vmss-iris-api`):** Uniform orchestration with `cloud-init.txt` for zero-touch Docker setup and a 1-minute cron job (`/usr/local/bin/sync-iris.sh`) that automatically pulls and restarts updated `:latest` images.
   * **Standard Load Balancer (`lb-iris-api`):** Static Public IP (`65.52.183.129`) routing external HTTP port `80` → container port `8000`, backed by an HTTP health probe on `/live_check`.
   * **Network Security Group (`vmss-iris-apiNSG`):** Bound to the VMSS subnet with inbound TCP port `8000` allowed.
4. **Auto-Scaling:** Azure Monitor Autoscale (`autoscale-iris-vmss`) configured with `min=1`, `max=2`, scale-out at `CPU > 60%` (2m avg), and scale-in at `CPU < 25%` (5m avg).
5. **CI/CD:** GitHub Actions (`.github/workflows/ci-cd.yml`) runs `pytest`, builds the Docker image, and pushes `:latest` + `:<commit-sha>` to ACR on every push to `main`.

---

## Phase 1 & 2: Local Setup, Model Training & FastAPI Verification

```bash
# Create virtual environment and install dependencies
python -m venv venv
source venv/bin/activate  # Windows PowerShell: .\venv\Scripts\Activate.ps1
pip install -r requirements.txt

# Train and save the Random Forest model (creates model.pkl)
python train.py

# Run unit tests
python -m pytest -v

# Start FastAPI locally
uvicorn app.main:app --reload --port 8000
```

Verify locally at `http://localhost:8000/docs`.

---

## Phase 3: Docker Containerization

```bash
# Build and test locally
docker build -t iris-api:v1 .
docker run -d -p 8000:8000 --name iris-api iris-api:v1
curl http://localhost:8000/ready_check
```

---

## Phase 4: Azure Infrastructure Provisioning (Azure Cloud Shell)

### 1. Resource Group & Azure Container Registry
```bash
RG="rg-iris-mlops"
LOCATION="eastasia"
ACR_NAME="acriris30182"

az group create --name $RG --location$LOCATION
az acr create --resource-group $RG --name$ACR_NAME --sku Basic --admin-enabled true
az acr build --registry $ACR_NAME --image iris-api:v1 .
az acr import --name $ACR_NAME --source${ACR_NAME}.azurecr.io/iris-api:v1 --image iris-api:latest --force
```

### 2. Cloud-Init Auto-Provisioning & Auto-Sync Script
```bash
ACR_PASS=$(az acr credential show -n$ACR_NAME --query "passwords[0].value" -o tsv)

cat <<EOF> cloud-init.txt
#cloud-config
package_update: true
packages:
  - docker.io
write_files:
  - path: /usr/local/bin/sync-iris.sh
    permissions: '0755'
    content: |
      #!/bin/bash
      docker login ${ACR_NAME}.azurecr.io -u ${ACR_NAME} -p "${ACR_PASS}" >/dev/null 2>&1
      OLD_ID=\$(docker inspect --format='{{.Image}}' iris-api 2>/dev/null || echo "none")
      docker pull ${ACR_NAME}.azurecr.io/iris-api:latest >/dev/null 2>&1
      NEW_ID=\$(docker inspect --format='{{.Id}}' ${ACR_NAME}.azurecr.io/iris-api:latest 2>/dev/null || echo "none")
      if [ "\$OLD_ID" != "\$NEW_ID" ] && [ "\$NEW_ID" != "none" ]; then
        docker rm -f iris-api 2>/dev/null || true
        docker run -d -p 8000:8000 --name iris-api --restart always ${ACR_NAME}.azurecr.io/iris-api:latest
      fi
runcmd:
  - systemctl enable --now docker
  - /usr/local/bin/sync-iris.sh
  - echo "* * * * * root /usr/local/bin/sync-iris.sh" > /etc/cron.d/sync-iris
EOF
```

### 3. VM Scale Set, Load Balancer & Networking
```bash
az vmss create \
  --resource-group $RG \
  --name vmss-iris-api \
  --location $LOCATION \
  --image Ubuntu2204 \
  --vm-sku Standard_B2als_v2 \
  --instance-count 1 \
  --orchestration-mode Uniform \
  --upgrade-policy-mode Automatic \
  --admin-username azureuser \
  --generate-ssh-keys \
  --custom-data cloud-init.txt \
  --lb lb-iris-api \
  --backend-pool-name backend-iris \
  --public-ip-address pip-lb-iris \
  --public-ip-address-allocation Static

FE_IP=$(az network lb frontend-ip list -g$RG --lb-name lb-iris-api --query "[0].name" -o tsv)
SUBNET_ID=$(az vmss show -g$RG -n vmss-iris-api --query "virtualMachineProfile.networkProfile.networkInterfaceConfigurations[0].ipConfigurations[0].subnet.id" -o tsv)

# Health probe on /live_check
az network lb probe create -g $RG --lb-name lb-iris-api --name probe-iris-8000 \
  --protocol Http --port 8000 --path /live_check

# Replace default LBRule with HTTP 80 -> Container 8000
az network lb rule delete -g $RG --lb-name lb-iris-api --name LBRule
az network lb rule create -g $RG --lb-name lb-iris-api --name rule-iris-80 \
  --protocol Tcp --frontend-port 80 --backend-port 8000 \
  --frontend-ip-name "$FE_IP" --backend-pool-name backend-iris --probe-name probe-iris-8000

# Allow port 8000 on NSG and bind to VMSS subnet
az network nsg rule create -g $RG --nsg-name vmss-iris-apiNSG --name Allow-FastAPI-8000 \
  --priority 1010 --access Allow --protocol Tcp --destination-port-ranges 8000
az network vnet subnet update --ids "$SUBNET_ID" --network-security-group vmss-iris-apiNSG
```

---

## Phase 5: Azure Monitor Auto-Scaling

```bash
az monitor autoscale create \
  --resource-group $RG \
  --resource vmss-iris-api \
  --resource-type Microsoft.Compute/virtualMachineScaleSets \
  --name autoscale-iris-vmss \
  --min-count 1 \
  --max-count 2 \
  --count 1

az monitor autoscale rule create \
  --resource-group $RG \
  --autoscale-name autoscale-iris-vmss \
  --condition "Percentage CPU > 60 avg 2m" \
  --scale out 1 \
  --cooldown 2

az monitor autoscale rule create \
  --resource-group $RG \
  --autoscale-name autoscale-iris-vmss \
  --condition "Percentage CPU < 25 avg 5m" \
  --scale in 1 \
  --cooldown 5
```

---

## Phase 6: GitHub Actions CI/CD

1. Add GitHub Repository Secrets under **Settings → Secrets and variables → Actions**:
   * `ACR_USERNAME`: `acriris30182`
   * `ACR_PASSWORD`: Output of `az acr credential show -n acriris30182 --query "passwords[0].value" -o tsv`
2. Pushing to `main` triggers `.github/workflows/ci-cd.yml`, which runs `pytest`, builds the Docker image, and pushes `:latest` to ACR.
3. Within 60 seconds, `/usr/local/bin/sync-iris.sh` on each VMSS instance pulls the new digest and restarts the container.

---

## Phase 7: Verification & Load Testing

```bash
# Test live endpoints via Load Balancer
curl -s [http://65.52.183.129/](http://65.52.183.129/)
curl -s -X POST [http://65.52.183.129/predict](http://65.52.183.129/predict) \
  -H "Content-Type: application/json" \
  -d '{"sepal_length": 5.1, "sepal_width": 3.5, "petal_length": 1.4, "petal_width": 0.2}'

# Run concurrent load test (40 workers, 210s)
python3 load_test.py

# Verify scale-out and scale-in events in Azure Monitor
az monitor activity-log list \
  --resource-group rg-iris-mlops \
  --offset 30m \
  --query "[?contains(operationName.value, 'Autoscale')].{Time:eventTimestamp, Operation:operationName.localizedValue, Status:status.localizedValue}" \
  -o table
```

---

## Cleanup (Preserve Azure Credits)

When you are finished demonstrating or grading the project, delete the entire Resource Group to stop all billing immediately:

```bash
az group delete --name rg-iris-mlops --yes --no-wait
```