# Lab 9 - Cloud deployment on AWS

This lab covers running an ML application in the cloud. We build a semantic search API over recent arXiv papers
and deploy it to AWS ECS on Fargate, in a private network behind a load balancer, with autoscaling, logs and
metrics. Every piece of the infrastructure is built by hand in the AWS Console, and deleted at the end.

![Users send search requests through the internet gateway of the VPC to a load balancer that spans the public subnets of two availability zones, and the load balancer forwards them to the Fargate tasks of the ECS service, one in the private subnet of each zone. The public subnets route to the internet gateway, the private subnets to the NAT Gateway, so the tasks reach S3, ECR, the Hugging Face Hub and CloudWatch only outbound. Security groups let port 80 reach the load balancer from anywhere and port 8000 reach the tasks only from the load balancer. The laptop builds the index and the image and uploads them to S3 and ECR.](images/architecture.svg)

**Learning plan**
1. The application:
   - semantic search with a static embedding model and DuckDB
   - building the search index and running the API in a container
2. AWS basics:
   - AWS Academy and personal accounts, regions, costs
   - ECR, S3 and ECS task definitions with IAM roles
3. Network:
   - VPC with public and private subnets, NAT Gateway
   - security groups
4. Running a service:
   - Application Load Balancer and health checks
   - ECS service on Fargate
5. Operations:
   - autoscaling and load testing with Locust
   - CloudWatch logs and metrics, rolling deployments
   - cleanup

**Necessary software**
- [uv](https://docs.astral.sh/uv/getting-started/installation/)
- [Docker](https://docs.docker.com/engine/install/)
- [AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html)
- an AWS account: AWS Academy Learner Lab or a personal account

Note that you should also activate `uv` project and install dependencies with `uv sync`.

**Lab**

See [lab instruction](LAB_INSTRUCTION.md).
Laboratory is worth 15 points.

**Homework**

There is no homework for this lab.

**Data**

[arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot), papers from
the `cs.LG`, `cs.CL` and `cs.AI` categories submitted in 2025 or later (CC0 license).

**Models**

[blink-8M](https://huggingface.co/minishlab/blink-8M), a static embedding model made with
[Model2Vec](https://github.com/MinishLab/model2vec) (MIT license).

**Additional resources**
- [Amazon ECS developer guide](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/Welcome.html)
- [Application Load Balancer documentation](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/introduction.html)
- [Locust documentation](https://docs.locust.io/en/stable/)
