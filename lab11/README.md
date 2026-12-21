## Lab 11 - Deployment & CI/CD

This lab focuses on deployment of ML models and building continuous integration (CI)
and continuous deployment (CD) pipelines for that purpose. Those operations allow safe,
automated and efficient updates of models to production environment.

We will use GitHub Actions for implementing CI/CD pipelines due to their simplicity and
popularity. Prior to deployment itself, we will use ONNX tools to compile and optimize
our model. And AWS SAM (Serverless Application Model) for deployment configuration and execution.

![You start the workflow in GitHub Actions. The integration job runs uv sync, ruff check and pytest; only when it passes, the deployment job takes the AWS keys from the repository secrets, downloads the zero-shot NLI model from the Hugging Face Hub, exports it to ONNX, builds the Docker image and pushes it to ECR, and runs sam deploy. sam deploy creates the CloudFormation stack sentiment-app-stack in us-east-1 with an HTTP API and a Lambda function that runs FastAPI with the ONNX model from the ECR image under the LabRole role. A client sends POST /predict with curl to the HTTP API, which invokes the Lambda function.](images/architecture.svg)

**Learning Plan**
1. GitHub Actions workflows
2. CI/CD pipelines for Python applications
3. ONNX format and runtime
4. Lightweight Docker images for ML inference
5. AWS SAM for model deployment

**Necessary software**
- AWS account
- [AWS CLI](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- GitHub Account
- [Docker and Docker Compose](https://docs.docker.com/engine/install/),
  also [see those post-installation notes](https://docs.docker.com/engine/install/linux-postinstall/)
- [uv](https://docs.astral.sh/uv/getting-started/installation/)

**Lab**

See [lab instruction](LAB_INSTRUCTION.md).
Laboratory is worth 15 points.

**Homework**

There is no homework for this lab.
