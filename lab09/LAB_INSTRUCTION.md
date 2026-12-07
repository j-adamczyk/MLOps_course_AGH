# Laboratory 9 instruction

## Introduction

In this lab we put a small ML application into the cloud and run it the way production services run: in a
private network, behind a load balancer, with several copies that scale with traffic. The application is a
semantic search API over recent machine learning papers from arXiv. We build its search index on the laptop, then
deploy the API to [Amazon Web Services (AWS)](https://aws.amazon.com/) with
[Amazon ECS](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/Welcome.html) on
[AWS Fargate](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/AWS_Fargate.html), load test it and watch
it scale.

![Users send search requests through the internet gateway of the VPC to a load balancer that spans the public subnets of two availability zones, and the load balancer forwards them to the Fargate tasks of the ECS service, one in the private subnet of each zone. The public subnets route to the internet gateway, the private subnets to the NAT Gateway, so the tasks reach S3, ECR, the Hugging Face Hub and CloudWatch only outbound. Security groups let port 80 reach the load balancer from anywhere and port 8000 reach the tasks only from the load balancer. The laptop builds the index and the image and uploads them to S3 and ECR.](images/architecture.svg)

The code of the application is given in the `app/` directory: the index builder, the API, the Dockerfile and a
load test. Our job is the infrastructure around it. We build it by hand in the
[AWS Console](https://console.aws.amazon.com/), so that every piece is visible once; the next lab describes
infrastructure as code. All resources live in the `us-east-1` region and their names start with `arxiv-search`, so
they are easy to find and to delete.

Cloud resources cost money while they exist, whether anyone uses them or not. The setup from this lab costs about
$3.20 per day in `us-east-1` ([Fargate](https://aws.amazon.com/fargate/pricing/),
[VPC](https://aws.amazon.com/vpc/pricing/) and [load balancer](https://aws.amazon.com/elasticloadbalancing/pricing/)
pricing):

| Resource | Price | Per day |
|---|---|---|
| 2 Fargate tasks, 0.5 vCPU and 1 GB each | $0.04048 per vCPU-hour + $0.004445 per GB-hour | $1.18 |
| Application Load Balancer | $0.0225 per hour + traffic | $0.54 |
| 2 public IPv4 addresses of the load balancer | $0.005 per hour each | $0.24 |
| NAT Gateway | $0.045 per hour + $0.045 per GB of traffic | $1.08 |
| Elastic IP address of the NAT Gateway | $0.005 per hour | $0.12 |

The image in ECR, the index in S3 and the logs in CloudWatch add a few cents. Forgotten for a week, the setup costs
about $22, so cleanup is a part of the lab: the last section deletes everything, and the lab assessment asks for a
proof.

To work on the app locally, install the dependencies:

```bash
uv sync
```

This installs the API dependencies ([FastAPI](https://fastapi.tiangolo.com/), [DuckDB](https://duckdb.org/),
[Model2Vec](https://github.com/MinishLab/model2vec)) and [Locust](https://docs.locust.io/en/stable/) for load
testing. You also need [Docker](https://docs.docker.com/engine/install/) and the
[AWS CLI v2](https://docs.aws.amazon.com/cli/latest/userguide/getting-started-install.html). Building the index reads
part of a 284 MB file from the Hugging Face Hub and downloads a 31 MB model; any laptop is enough.

## Accounts and access

We work in one of two kinds of AWS accounts: an AWS Academy Learner Lab provided with the course, or a personal
account.

### AWS Academy Learner Lab

A Learner Lab is a temporary AWS account with a fixed budget. In the course, open
Modules > Launch AWS Academy Learner Lab, click Start Lab and wait until the dot next to AWS turns green;
the AWS link opens the console. A few rules of this account matter for the lab:

- Only the `us-east-1` and `us-west-2` regions work. We use `us-east-1`.
- You cannot create IAM users or roles. Wherever AWS asks for a role, pick the existing `LabRole`.
- A session lasts 4 hours, and the CLI credentials change with every session.
- Ending a session stops EC2 instances only. The load balancer, the NAT Gateway and the Fargate tasks keep running
  and keep spending your budget until you delete them.
- Budgets and Cost Explorer are not available, and the spend shown in the Learner Lab panel can be several hours
  behind.

To use the CLI, open AWS Details > AWS CLI: Show and copy the whole block into `~/.aws/credentials`. It contains
`aws_session_token` next to the two keys, which `aws configure` does not ask for. Repeat this at the start of every
session. The region is set once:

```bash
aws configure set region us-east-1
```

### Personal AWS account

A personal account has no such limits, so it needs a few safety steps first:

- Turn on [MFA for the root user](https://docs.aws.amazon.com/IAM/latest/UserGuide/root-user-best-practices.html) and
  do not use the root user for daily work. Create an administrator for yourself in
  [IAM Identity Center](https://docs.aws.amazon.com/singlesignon/latest/userguide/what-is.html), or an IAM user with
  the `AdministratorAccess` policy and MFA.
- Create a [cost budget](https://docs.aws.amazon.com/cost-management/latest/userguide/budgets-create.html) with a
  small monthly limit, for example $5, and an email alert.
- Configure the CLI with `aws configure sso` (Identity Center) or `aws configure` (access key), with the region
  `us-east-1`. The [configuration files](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-files.html)
  page shows where the settings end up.
- Where the lab says `LabRole`, you create your own roles; Exercise 2 says which.

### Check the access

With either account, this command should print your account ID:

```bash
aws sts get-caller-identity
```

The account ID goes into the names of the S3 bucket and the image, so let's keep it in shell variables for the rest
of the lab (set them again in every new terminal):

```bash
export AWS_REGION=us-east-1
export AWS_ACCOUNT_ID=$(aws sts get-caller-identity --query Account --output text)
```

## The search app

**Semantic search** finds texts by meaning, not by shared words. An embedding model turns every text into a vector,
so that texts with similar meaning get vectors pointing in similar directions. To answer a query, we embed it with
the same model and return the papers whose vectors have the highest cosine similarity to the query vector. A query
for "making LLM inference faster" finds papers about speculative decoding, even if they never use the word "faster".

### Data, model and database

The papers come from the [arXiv metadata snapshot](https://huggingface.co/datasets/librarian-bots/arxiv-metadata-snapshot)
on the Hugging Face Hub, a weekly copy of the metadata of all arXiv papers (CC0 license). We keep papers from the
`cs.LG`, `cs.CL` and `cs.AI` categories first submitted in 2025 or later, about 77,000 of them.

The model is [blink-8M](https://huggingface.co/minishlab/blink-8M), made with
[Model2Vec](https://github.com/MinishLab/model2vec): the same kind of model as potion-base-8M in lab 8. A
**static embedding model** stores one fixed vector per token (30,000 tokens, 256 numbers each, 31 MB in total) and
embeds a text as the average of the vectors of its tokens. No neural network runs at query time, so embedding a
query takes a fraction of a millisecond on a CPU, and the model downloads in seconds. The price is that word order
and context are ignored, so it is less accurate than transformer embedding models.

The papers and their vectors live in an in-memory [DuckDB](https://duckdb.org/) table. Every search is one SQL query
with [`array_cosine_similarity`](https://duckdb.org/docs/stable/sql/functions/array), and the filters on category
and month go into the same `WHERE` clause. This is the core of `app/main.py`:

```python
rows = cursor.execute(
    f"""
    SELECT id, title, categories, published,
           array_cosine_similarity(embedding, ?::FLOAT[{dim}]) AS score
    FROM papers
    {where}
    ORDER BY score DESC
    LIMIT ?
    """,
    [*params, k],
).fetchall()
```

This is exact search: the query is compared with every paper. For 77,000 papers it takes about 150 ms on half a
CPU, which is fine for this lab; "Where to go next" lists approximate indexes for millions of vectors.

The work is split between the laptop and the cloud:

| Step | Where | What happens |
|---|---|---|
| Build the index | once, on the laptop (`prepare_index.py`) | DuckDB reads the needed columns of the newest snapshot file, model2vec embeds "title. abstract" of every paper, DuckDB writes `index.parquet` with the model id and revision in the file metadata |
| Start a task | ECS Fargate | the app downloads the model (pinned revision) from the Hugging Face Hub and the index from S3, loads the index into DuckDB and checks that the model matches the index |
| Answer a query | `GET /search?q=...` | the model embeds the query, DuckDB ranks the papers, the API returns titles and arXiv links |

### Build the index

```bash
uv run python app/prepare_index.py
```

It takes about two minutes, most of it spent reading the remote Parquet file, and writes `app/data/index.parquet`
(about 75 MB). The end of the output looks like this; your numbers will be a bit higher, since the snapshot grows
every week:

```text
76661 papers published 2025-01 .. 2026-10, 75.2 MB in app/data/index.parquet
  cs.AI: 41669
  cs.LG: 40381
  cs.CL: 19758
```

The model id and revision travel with the index in the Parquet metadata. A vector from one model means nothing to
another model, so the API refuses to start with a model that does not match the index.

### Run the API locally

```bash
uv run uvicorn main:app --app-dir app --port 8000
```

In a second terminal, try a few searches:

```bash
curl "http://localhost:8000/search?q=speculative+decoding&k=3"
curl "http://localhost:8000/search?q=evaluating+retrieval+augmented+generation&category=cs.CL&since=2026-01"
curl "http://localhost:8000/version"
```

FastAPI also serves interactive documentation of the API at [http://localhost:8000/docs](http://localhost:8000/docs).
A few things to note in `app/main.py`:

- All configuration comes from environment variables (`MODEL_ID`, `MODEL_REVISION`, `INDEX_URI`, `APP_VERSION`), so
  the same image runs on the laptop and in the cloud.
- The model revision is pinned to a commit of the model repository: a new upload to the Hub cannot change the
  running service.
- `/health` answers only after the model and the index are loaded, because FastAPI starts serving after the
  `lifespan` startup code finishes. The load balancer relies on it.
- The app writes one JSON line per request. It logs the length of the query, not the query, since search terms can
  be personal data.

### Run it in a container

The API works, and the simplest deployment would be to leave it running on the laptop. It fails as soon as real
users come:

- One machine: when it sleeps, restarts or loses the network, the service is down.
- One process with a fixed amount of CPU: more users means slower answers, not more capacity.
- To be reachable from the internet, the laptop itself has to be exposed.

The cloud setup fixes each of these: several copies of the app in two data centers, more copies when the traffic
grows, and only the load balancer reachable from the internet. What we deploy is a container image, so let's build
one and run it with the limits of our Fargate tasks, half a CPU and 1 GB of memory:

```bash
docker build --platform linux/amd64 -f app/Dockerfile -t arxiv-search:local .
docker run --rm --platform linux/amd64 --cpus 0.5 --memory 1g -p 8000:8000 \
  -v "$PWD/app/data:/data:ro" -e INDEX_URI=/data/index.parquet arxiv-search:local
```

The image contains neither the model nor the index. At startup the container downloads the model from the Hugging
Face Hub and reads the index from `INDEX_URI`: a local path here, an S3 URI in the cloud. When it is ready, it logs
how long each step took:

```text
{"event": "startup", "version": "dev", "model_seconds": 4.02, "index_seconds": 8.26, "papers": 76661}
```

On a laptop the container is ready after 15-30 seconds. A few things to note in `app/Dockerfile`:

- It has two stages: the first one installs the dependencies from `uv.lock` with uv, the second one copies only the
  virtual environment and `main.py`. The image has about 470 MB.
- `--platform linux/amd64` builds for x86 processors, which our Fargate tasks use. On a Mac with Apple Silicon,
  Docker builds and runs such an image through emulation: slower, but it works.
- The app runs as a regular user, not as root.
- `HF_HUB_DISABLE_XET=1` switches the model download to plain HTTP. In our tests, four containers starting at the
  same time needed 7-12 minutes to download the model with the default Xet backend, and under 40 seconds without it.
- `--timeout-keep-alive 65` is explained in the load balancer section.

## Container image in ECR

[Amazon ECR](https://docs.aws.amazon.com/AmazonECR/latest/userguide/what-is-ecr.html) is a private container
registry in your AWS account. ECS pulls the image from it every time it starts a task, so the image has to be there
before anything can run. A **repository** holds the versions of one image, told apart by tags such as `v1` and
`v2`.

Docker needs a login before it can push to the registry. ECR gives a temporary password through the CLI, and the
console shows this command under View push commands on the page of the repository:

![The View push commands button on the page of an ECR repository.](images/view_push_command.png)

```bash
aws ecr get-login-password --region $AWS_REGION | \
  docker login --username AWS --password-stdin $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com
```

#### Exercise 1 (3 points)

Push the app image to ECR as version `v1`.

1. Create a private ECR repository named `arxiv-search` (ECR > Private registry > Repositories > Create
   repository), with the default settings.
2. Log Docker in to the registry with the command above.
3. Build the image as version `v1`, tagged with the address of the repository:
   ```bash
   docker build --platform linux/amd64 -f app/Dockerfile --build-arg APP_VERSION=v1 \
     -t $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/arxiv-search:v1 .
   ```
4. Push it to ECR:
   ```bash
   docker push $AWS_ACCOUNT_ID.dkr.ecr.$AWS_REGION.amazonaws.com/arxiv-search:v1
   ```
5. Open the repository in the console and find the image, its tag and its size.
6. In the report: a screenshot of the repository with the `v1` image, and an answer: why is it better to push every
   release under a new tag (`v1`, `v2`) than to overwrite one tag such as `latest`? Think about which code the
   next deployment would run, for example one that only changes an environment variable, and how you would go back
   to the previous version.

---

## Index in S3 and the task definition

[Amazon S3](https://docs.aws.amazon.com/AmazonS3/latest/userguide/Welcome.html) stores files (objects) in buckets.
Bucket names are global across all AWS accounts, so we add the account ID to ours. The index goes to S3, not into
the image, because data and code change at different times: a new index is an upload and a new deployment, without
a new image build.

```bash
aws s3 mb s3://arxiv-search-index-$AWS_ACCOUNT_ID
aws s3 cp app/data/index.parquet s3://arxiv-search-index-$AWS_ACCOUNT_ID/index/index.parquet
```

A **task definition** is the recipe for running the container on ECS: the image, CPU and memory, environment
variables, roles, ports and logs. Every change creates a new revision of it. A task definition has two roles with
two different jobs:

- The [task execution role](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task_execution_IAM_role.html)
  is used by ECS itself before the app starts: it pulls the image from ECR and sends the logs to CloudWatch.
- The [task role](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/task-iam-roles.html) is used by the
  code inside the container. boto3 in our app gets temporary credentials of this role automatically and downloads
  the index with them, so no access keys go into environment variables.

#### Exercise 2 (3 points)

Upload the index and describe the task.

1. Create the bucket and upload the index with the two commands above.
2. Create a task definition (ECS > Task definitions > Create new task definition): family `arxiv-search`, launch
   type AWS Fargate, operating system and architecture Linux/X86_64, 0.5 vCPU and 1 GB of memory, `LabRole` as both
   the task role and the task execution role.
   Tip: on a personal account, let the console create the task execution role, and create a task role for the
   "Elastic Container Service Task" use case with one inline policy that allows only `s3:GetObject` on the index
   object.
3. Add one container: name `app`, the image URI of `v1` from Exercise 1, container port 8000 (TCP), and the
   environment variable `INDEX_URI` set to `s3://arxiv-search-index-<account-id>/index/index.parquet`. Keep log
   collection on; the console sends the logs to the log group `/ecs/arxiv-search`.
4. In the report: the task definition from its JSON tab, and an answer: which role does ECS use to pull the
   image, and which one does our code use to download the index? What would happen to a task whose task role
   cannot read the bucket?

---

## Network

Our tasks should not be reachable from the internet, but they need to reach it: at startup each task pulls the image
from ECR, downloads the model from the Hugging Face Hub and the index from S3, and all the time it sends logs to
CloudWatch. A [VPC](https://docs.aws.amazon.com/vpc/latest/userguide/what-is-amazon-vpc.html) (Virtual Private
Cloud) is our own network inside AWS, and it gives us both properties with three pieces:

- A **public subnet** has a route to an internet gateway: resources in it with a public IP address can be reached from
  the internet. The load balancer and the NAT Gateway live here.
- A **private subnet** has no route from the internet at all. Our tasks live here, with private IP addresses only.
- A [NAT Gateway](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-nat-gateway.html) in a public subnet lets the
  private subnets open connections to the internet. Answers come back the same way, but nobody outside can open a
  connection to a task.

Each kind of subnet comes twice, in two availability zones (separate data centers of the region). The load
balancer requires subnets in at least two zones, and ECS spreads the tasks across them, so the service survives the
loss of one zone. The traffic flows like this:

| From | To | Path |
|---|---|---|
| users | load balancer | internet > internet gateway > load balancer in the public subnets |
| load balancer | tasks | inside the VPC, port 8000 |
| tasks | ECR, S3, Hugging Face Hub, CloudWatch | private subnet > NAT Gateway > internet gateway |
| internet | tasks | no path |

On top of the routes, [security groups](https://docs.aws.amazon.com/vpc/latest/userguide/vpc-security-groups.html)
act as a firewall around each resource. They are stateful: if a rule allows a request in, the answer is allowed out.
A rule can name another security group as its source instead of IP addresses. That suits Fargate well, because a
task gets a new IP address every time it starts: "the tasks accept port 8000 from anything in the load balancer's
security group" stays true whatever the addresses are.

#### Exercise 3 (3 points)

Build the network.

1. Create the VPC with the wizard: VPC > Create VPC > VPC and more
   ([docs](https://docs.aws.amazon.com/vpc/latest/userguide/create-vpc.html)). Settings: name tag auto-generation
   `arxiv-search`, IPv4 CIDR `10.0.0.0/16`, 2 availability zones, 2 public and 2 private subnets, one NAT Gateway in a
   single availability zone (the cheapest option), no VPC endpoints, DNS hostnames and DNS resolution on. The preview
   on the right shows every resource the wizard creates.
2. Look at what it created. In VPC > Route tables, check for each route table where the `0.0.0.0/0` route goes
   and which subnets it is associated with.
   Tip: the Resource map tab of the VPC shows the subnets, route tables and gateways as one picture.
3. Create two security groups in this VPC (VPC > Security groups > Create security group), each with the default
   outbound rule:
   - `arxiv-search-alb`: inbound HTTP (port 80) from `0.0.0.0/0`;
   - `arxiv-search-tasks`: inbound TCP port 8000 with the security group `arxiv-search-alb` as the source.
4. In the report: a screenshot of the resource map, and answers: which traffic of our app goes through the NAT
   Gateway? Someone learns the private IP address of one of your tasks: what are the two things that stop them from
   sending a request to it?

---

## Load balancer and the ECS service

An [Application Load Balancer](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/introduction.html)
(ALB) gives the service one public address and spreads the requests across the tasks. It sends requests to a
**target group**, the list of backends; with Fargate, every task has its own network interface, so the targets are
IP addresses, and ECS adds and removes them as tasks start and stop. The target group also runs the
[health checks](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/target-group-health-checks.html):
it calls `/health` on every task and sends traffic only to the tasks that answer.

ECS adds three terms on top of the task definition:

- A **cluster** groups services and tasks. With Fargate there are no servers in it to manage.
- A **task** is one running copy of a task definition, here one container with our app.
- A **service** keeps a chosen number of tasks running: it replaces a task that crashes or fails its health checks,
  and registers new tasks in the target group.

A new task goes through several steps before it gets traffic: Fargate provisions it, pulls the image, starts the
container, the app downloads the model and the index, `/health` starts answering, and the target group marks the
task healthy after two successful checks. Until then the health checks fail, and without a
**health check grace period** ECS would treat the task as broken and replace it, again and again. The grace period
tells ECS to ignore failed health checks of a new task for a while.

Two more settings come from how the ALB handles connections:

- The ALB keeps idle connections to a task open for 60 seconds and reuses them for later requests. If the app closes
  an idle connection sooner, a request the ALB sends at that moment fails with a 502 error. Uvicorn closes idle
  connections after 5 seconds by default, so our Dockerfile starts it with `--timeout-keep-alive 65`; AWS
  [recommends](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/edit-load-balancer-attributes.html)
  an application idle timeout larger than the load balancer's.
- When a task stops, the ALB stops sending it new requests and waits for the ones in progress. This
  [deregistration delay](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/edit-target-group-attributes.html#deregistration-delay)
  is 300 seconds by default, far more than our 150 ms requests need, and it would slow down every deployment and
  scale-in.

#### Exercise 4 (3 points)

Run two tasks behind the load balancer and search through it.

1. Create a target group (EC2 > Target groups > Create target group): target type IP addresses, name
   `arxiv-search`, protocol HTTP, port 8000, VPC `arxiv-search-vpc`, health check path `/health`. In the advanced
   health check settings set the healthy threshold to 2, the unhealthy threshold to 3, the timeout to 5 seconds and
   the interval to 15 seconds. Do not register any targets. After creating it, set the deregistration delay to
   15 seconds (Attributes > Edit).
2. Create the load balancer (EC2 > Load balancers > Create load balancer > Application Load Balancer): name
   `arxiv-search`, internet-facing, IPv4, VPC `arxiv-search-vpc`, both availability zones with their public subnets,
   only the `arxiv-search-alb` security group (remove `default`), and a listener on HTTP port 80 that forwards to the
   `arxiv-search` target group.
3. Create the ECS cluster (ECS > Clusters > Create cluster): name `arxiv-search`, Fargate only. Leave Container
   Insights off, it is billed separately.
4. In the cluster, create a service: the `arxiv-search` task definition (latest revision), launch type Fargate,
   service name `arxiv-search`, 2 desired tasks, the deployment circuit breaker with rollback on. Networking: VPC
   `arxiv-search-vpc`, only the two private subnets, only the `arxiv-search-tasks` security group, public IP off.
   Load balancing: the existing `arxiv-search` load balancer, the existing HTTP:80 listener and the existing
   `arxiv-search` target group, health check grace period 60 seconds.
5. Wait until the target group shows two healthy targets, then search through the DNS name of the load balancer:
   ```bash
   export ALB=http://<dns-name-of-the-load-balancer>
   curl "$ALB/search?q=speculative+decoding&k=3"
   curl "$ALB/version"
   ```
   Tip: if the tasks do not become healthy, the Deployments and events tab of the service and the logs of a
   stopped task say why. `CannotPullContainerError` means a wrong image URI or no route to ECR; `exec format error`
   means an image built for the wrong platform; a traceback at startup usually means a wrong `INDEX_URI` or a role
   that cannot read the bucket; failed health checks with a running app usually mean the security groups.
6. Find the startup times of your tasks in CloudWatch > Logs Insights, log group `/ecs/arxiv-search`:
   ```text
   fields @timestamp, @logStream, model_seconds, index_seconds, papers
   | filter event = "startup"
   | sort @timestamp desc
   ```
7. In the report: a screenshot of the target group with two healthy targets, the output of your search through the
   load balancer, the startup times compared with the container on your laptop, and an answer: what would happen to
   a task that needs 70 seconds to start if the health check grace period were 0?

---

## Scaling under load

Two tasks are a fixed capacity. [Service auto scaling](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/service-auto-scaling.html)
changes the number of tasks with the traffic. We use **target tracking**: we choose a metric and a target value, here
the average CPU of the service and 50%, and the policy adds tasks when the metric is above the target and removes
them when it is below. Scale-out reacts within a few minutes. Scale-in waits until the CPU has stayed below the
target for about 15 minutes, so the service does not shrink between two bursts of traffic.

To create the traffic, we use [Locust](https://docs.locust.io/en/stable/), a load testing tool in which simulated
users are Python classes. In `app/locustfile.py` every user sends a search with a random query, waits 0.5-1.5
seconds and repeats, so one user sends about 0.9 requests per second. On a laptop with the limits of our task (half a
CPU, 1 GB), one container answered about 3 requests per second at 50% CPU, and at most about 5 per second; above that,
requests wait in a queue and the latency grows.

Latency can be measured in three places, and each one sees a different part of a request's life:

- Locust measures what a user sees, including the round trip over the internet to `us-east-1`.
- The ALB metric `TargetResponseTime` measures the time from the load balancer to the task and back.
- The app logs `took_ms`, the time spent inside the search function.

We look at the 95th percentile (p95): the latency that 95% of requests stay under. An average hides the slow
requests, and the slow ones are what users complain about. The ALB metrics in
[CloudWatch](https://docs.aws.amazon.com/elasticloadbalancing/latest/application/load-balancer-cloudwatch-metrics.html)
support percentiles directly, and Logs Insights computes them from our JSON logs:

```text
filter event = "search"
| stats count(*) as requests, pct(took_ms, 95) as p95_ms by bin(1m)
```

#### Exercise 5 (3 points)

Let the service scale and load test it.

1. In the service, set up service auto scaling: minimum 1 task, maximum 4, and a target tracking policy named
   `cpu-50` on `ECSServiceAverageCPUUtilization` with the target value 50, a scale-out cooldown of 30 seconds and a
   scale-in cooldown of 120 seconds.
2. Before the test, predict: how many tasks would 20 users need to keep the CPU at 50%, and what will the policy do
   with a maximum of 4?
3. Run Locust on your laptop with the web UI and open [http://localhost:8089](http://localhost:8089):
   ```bash
   uv run locust -f app/locustfile.py --host $ALB
   ```
   Start with 3 users for 5 minutes, then switch to 20 users with a ramp up of 1 user per second for 10 minutes.
   Tip: do not start with hundreds of users. One task saturates at about 5 requests per second, and when an overloaded
   task answers the health checks too slowly, ECS replaces it in the middle of the test.
4. In CloudWatch > Metrics, put on one graph with a 1-minute period: `HealthyHostCount` of the target group,
   `CPUUtilization` of the ECS service and the p95 of `TargetResponseTime` of the load balancer. Run the Logs Insights
   query above for the same time range.
5. Stop Locust and watch the service scale in (you do not have to wait until the end).
6. In the report: screenshots of the Locust charts and of the CloudWatch graph, and answers:
   - How many tasks did the service run with 20 users, and how long did it take from the start of the 20 users to
     each new healthy task? Compare it with your prediction.
   - What were the p95 latencies from Locust, from the ALB and from the app with 20 users? Order them and explain the
     differences.
   - Why does scale-in wait much longer than scale-out?

---

## Deploying a new version

A service update is a [rolling deployment](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/deployment-type-ecs.html):
ECS starts tasks of the new revision next to the old ones (up to 200% of the desired count by default), waits until
the target group marks them healthy, and only then drains and stops the old tasks. The number of healthy tasks never
drops below 100%, so users see no downtime. If the new tasks keep failing, the
[deployment circuit breaker](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/deployment-circuit-breaker.html)
marks the deployment as failed and rolls the service back to the last revision that worked.

#### Exercise 6 (optional)

Release `v2` without downtime.

1. Build and push the image as `v2`, with `--build-arg APP_VERSION=v2`.
2. Create a new revision of the task definition with the `v2` image, and update the service to it.
3. During the deployment, call `/version` in a loop and save what it returns:
   ```bash
   while true; do
     curl -s --max-time 2 -w " %{http_code}\n" "$ALB/version"
     sleep 0.5
   done | tee deployment.log
   ```
4. In the report: when did the first `v2` answer come, how long did the service answer with both versions, and how
   many requests failed? What would the circuit breaker do if `v2` had a wrong `INDEX_URI`?

Bonus exercise, no points for it, do this if you want to.

---

## Cleanup

Delete everything the same day you finish. AWS refuses to delete a resource that another one still uses, so go in
this order:

1. ECS > Clusters > arxiv-search > Services: delete the `arxiv-search` service (with force delete). Its scaling
   policy goes with it.
2. ECS > Clusters: delete the `arxiv-search` cluster.
3. ECS > Task definitions > arxiv-search: deregister all revisions, then delete them.
4. EC2 > Load balancers: delete `arxiv-search`. Then EC2 > Target groups: delete `arxiv-search`.
5. VPC > NAT gateways: delete the NAT Gateway and wait until its state is `Deleted`. Then VPC > Elastic IPs:
   release its address.
6. VPC > Your VPCs: delete `arxiv-search-vpc`; this also deletes its subnets, route tables, internet gateway and
   security groups.
7. ECR > Repositories: delete `arxiv-search` together with its images.
8. S3: empty and delete the bucket `arxiv-search-index-<account-id>`.
9. CloudWatch > Log groups: delete `/ecs/arxiv-search`.

Then check from the CLI that nothing is left. Every command should print an empty list:

```bash
aws ecs list-clusters --query "clusterArns"
aws elbv2 describe-load-balancers --query "LoadBalancers[].LoadBalancerName"
aws ec2 describe-nat-gateways --filter Name=state,Values=pending,available --query "NatGateways[].NatGatewayId"
aws ec2 describe-addresses --query "Addresses[].PublicIp"
aws ecr describe-repositories --query "repositories[].repositoryName"
aws s3api list-buckets --query "Buckets[?starts_with(Name, 'arxiv-search')].Name"
aws logs describe-log-groups --log-group-name-prefix /ecs/arxiv-search --query "logGroups[].logGroupName"
```

## Where to go next

- [ECS Express Mode](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/express-service-overview.html)
  creates the load balancer, the service and auto scaling for an image in one step. It needs IAM roles that a Learner
  Lab cannot create.
- [Graviton (ARM) tasks](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/ecs-arm64.html) cost about 20%
  less than x86 and run images built for `linux/arm64`, which a Mac with Apple Silicon builds natively.
  [Fargate Spot](https://docs.aws.amazon.com/AmazonECS/latest/developerguide/fargate-capacity-providers.html) is
  cheaper still, for tasks that can be interrupted.
- An [S3 gateway endpoint](https://docs.aws.amazon.com/vpc/latest/privatelink/vpc-endpoints-s3.html) is free and
  keeps the traffic to S3 inside AWS, off the NAT Gateway. With the model stored in S3 or in the image, and interface
  endpoints for ECR and CloudWatch, the tasks would not need the internet at all.
- For millions of vectors, exact search gets too slow and approximate indexes take over: the
  [DuckDB vss extension](https://duckdb.org/docs/stable/core_extensions/vss) (HNSW) or
  [Amazon S3 Vectors](https://docs.aws.amazon.com/AmazonS3/latest/userguide/s3-vectors.html).

## Lab assessment

Send a report (PDF or Markdown) with the screenshots and answers asked for in Exercises 1-5, and in Exercise 6 if
you did it. Add the output of the cleanup checks, which shows that no resources are left.
