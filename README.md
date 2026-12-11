![LangChain Academy](https://cdn.prod.website-files.com/65b8cd72835ceeacd4449a53/66e9eba1020525eea7873f96_LCA-big-green%20(2).svg)

## Introduction

Welcome to LangChain Academy, Introduction to LangGraph! 
This is a growing set of modules focused on foundational concepts within the LangChain ecosystem. 
Module 0 is basic setup and Modules 1 - 5 focus on building in LangGraph, progressively adding more advanced themes.  Module 6 addresses deploying your agents. 
In each module folder, you'll see a set of notebooks. A link to the LangChain Academy lesson is at the top of each notebook to guide you through the topic. Each module also has a `studio` subdirectory, with a set of relevant graphs that we will explore using the LangGraph API and Studio.

## Setup

### Python version

Make sure you're using Python version 3.11, 3.12, or 3.13.
```
python3 --version
```

### Clone repo
```
git clone https://github.com/langchain-ai/langchain-academy.git
$ cd langchain-academy
```
Or, if you prefer, you can download a zip file [here](https://github.com/langchain-ai/langchain-academy/archive/refs/heads/main.zip).

### Create an environment and install dependencies
#### Mac/Linux/WSL
```
$ python3 -m venv lc-academy-env
$ source lc-academy-env/bin/activate
$ pip install -r requirements.txt
```
#### Windows Powershell
```
PS> python3 -m venv lc-academy-env
PS> Set-ExecutionPolicy -ExecutionPolicy RemoteSigned -Scope Process
PS> .\lc-academy-env\Scripts\Activate.ps1
PS> pip install -r requirements.txt
```

### Choose your AWS profile

Activate the course environment, then select your AWS CLI profile in the terminal
where you will run Jupyter or start Studio. For an
[IAM Identity Center profile](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sso.html),
run the following from the repository root.

```bash
export AWS_PROFILE="your-profile-name"
aws sso login --profile "$AWS_PROFILE"
jupyter notebook
```

For a profile that uses
[AWS Console credentials](https://docs.aws.amazon.com/cli/latest/userguide/cli-configure-sign-in.html),
run `aws login --profile "$AWS_PROFILE"` instead. In PowerShell, set the profile
with `$env:AWS_PROFILE = "your-profile-name"` and use `$env:AWS_PROFILE` as the
argument to `--profile`. Restart Jupyter and the Studio server after changing
their launch environment.

The notebooks and local servers use the same AWS SDK credential chain. Bedrock
uses the region from your AWS profile or `AWS_DEFAULT_REGION`, falling back to
`us-east-1`. Set `AWS_REGION` to override it explicitly. The default chat model
is `us.amazon.nova-2-lite-v1:0`. Set `BEDROCK_CHAT_MODEL_ID` if your role or region
uses a different Bedrock model or inference profile. Choose a model that supports
Converse, streaming, and tool calling so the agent and structured-output
exercises can use it. See [Bedrock model IDs and regions](https://docs.aws.amazon.com/bedrock/latest/userguide/model-cards.html).

The examples in Modules 0 and 4 that search the web call
[Nova Web Grounding](https://docs.aws.amazon.com/nova/latest/nova2-userguide/web-grounding.html).
It uses the same AWS credentials with Nova 2 Lite's US inference profile. If the
chat region is outside the US, web search uses `us-east-1`. The AWS role needs
model invocation permissions and `bedrock:InvokeTool` for Nova Web Grounding.

### LangSmith tracing and deployments

For local tracing, set `LANGSMITH_API_KEY` in the launch environment. The tracing
cells will use the `langchain-academy` project by default. The Studio web UI
uses a LangSmith account. Lessons that connect to a hosted LangSmith deployment
still use a LangSmith key for that service.

### Set up Studio

* Studio is a custom IDE for viewing and testing agents.
* Studio can be run locally and opened in your browser on Mac, Windows, and Linux.
* See documentation [here](https://docs.langchain.com/langsmith/studio#local-development-server) on the local Studio development server. 
* Graphs for LangGraph Studio are in the `module-x/studio/` folders for module 1-5.
* To start the local development server, make sure your virtual environment is active and run the following command in your terminal in the `/studio` directory in each module:

```
langgraph dev
```

You should see the following output:
```
- 🚀 API: http://127.0.0.1:2024
- 🎨 Studio UI: https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024
- 📚 API Docs: http://127.0.0.1:2024/docs
```

Open your browser and navigate to the Studio UI: `https://smith.langchain.com/studio/?baseUrl=http://127.0.0.1:2024`.

Studio inherits `AWS_PROFILE` from the terminal that runs `langgraph dev`.
You can copy a module's `studio/.env.example` to `studio/.env` if that server
needs an override.

### Run the Module 6 deployment locally

Build and start the server from `module-6/deployment` using the AWS profile
selected above. Docker Compose mounts the host's AWS config and login cache
read-only at runtime. Refresh an expired session from the host. Set any
LangSmith credentials required by your server separately.

```bash
cd module-6/deployment
langgraph build -t my-image
docker compose -f docker-compose-example.yml up
```

For a remote deployment, give the server its own AWS workload identity with
Bedrock permissions. Its environment can select a region and model ID.

### HTTPS certificates

The notebooks use the operating system's trusted certificates for HTTPS.
Mermaid diagrams are rendered through `mermaid.ink`. If your machine uses
HTTPS inspection, the inspecting certificate authority must be trusted by
the operating system where the notebook or server runs.
