
<div align="center">

# MewHelp · 喵帮

**Intelligent Customer Service Agent**

确定性 Workflow + Agent 混合架构的电商智能客服系统

*Reliable · Controllable · Observable*

<br/>

![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?style=flat-square&logo=fastapi&logoColor=white)
![LangChain](https://img.shields.io/badge/LangChain-1.x-1C3C3C?style=flat-square)
![LangGraph](https://img.shields.io/badge/LangGraph-Workflow-2563EB?style=flat-square)
![Milvus](https://img.shields.io/badge/Milvus-Vector_DB-00A1EA?style=flat-square)
![MySQL](https://img.shields.io/badge/MySQL-8.0-4479A1?style=flat-square&logo=mysql&logoColor=white)

![MCP](https://img.shields.io/badge/MCP-Tool_Protocol-8B5CF6?style=flat-square)
![Langfuse](https://img.shields.io/badge/Langfuse-Observability-F59E0B?style=flat-square)
![RoBERTa](https://img.shields.io/badge/RoBERTa-Fine--tuning-EC4899?style=flat-square)
![ONNX](https://img.shields.io/badge/ONNX-Inference-005CED?style=flat-square&logo=onnx)
![Docker](https://img.shields.io/badge/Docker-Deployment-2496ED?style=flat-square&logo=docker&logoColor=white)

<br/>

[项目介绍](#-项目介绍) ·
[核心成果](#-核心成果) ·
[系统架构](#-系统架构) ·
[核心设计](#-核心设计) ·
[快速开始](#-快速开始) ·
[项目结构](#-项目结构)

</div>

---

## 📖 项目介绍

**MewHelp（喵帮）** 是一个面向电商售前与售后业务场景的智能客服系统，围绕大模型应用中的可靠性、可控性与可观测性展开设计。

不同于完全依赖 LLM 自主决策的传统 Agent，MewHelp 采用 **确定性 Workflow + Agent 混合架构**，将业务流程中的关键操作交由确定性工作流调度，在证据充分、权限明确的前提下，由 Agent 完成判断与自然语言应答。

系统涵盖：

- 基于 LangGraph 的多意图识别与业务流程编排
- 基于混合检索与重排序的 RAG 知识库问答
- 基于置信度校验的幻觉治理与主动拒答
- 基于 MCP 协议的统一工具执行与权限治理
- 面向长对话场景的三层上下文管理
- 基于 Langfuse 的可观测性与数据飞轮
- 基于 RoBERTa 的多标签分类微调与 ONNX 部署

> **Design Philosophy**
>
> 让 Workflow 控制业务流程，让 Agent 处理不确定性，让证据约束模型输出。

---

## 📊 核心成果

<div align="center">

| Recall@5 | MRR | 答案覆盖度 | 幻觉率 |
| :---: | :---: | :---: | :---: |
| **98%** | **89.4%** | **97%** | **0.7%** |

| Gate 误放率 | Gate 误拦率 | 长对话信息保留率提升 | Micro-F1 |
| :---: | :---: | :---: | :---: |
| **0%** | **17%** | **50%** | **96.4%** |

</div>

### 评估体系

| 评估模块 | 评估内容 |
| :--- | :--- |
| RAG Retrieval | Recall@K、MRR、检索排序质量 |
| Answer Quality | 答案覆盖度、人工幻觉核验 |
| Confidence Gate | 误放率、误拦率、置信度阈值校准 |
| Context Management | 长对话关键信息保留能力 |
| Topic Classification | 多标签分类 Micro-F1 |

**评估说明：**

- RAG 评估基于自建 300 题五桶评估集，其中包含 240 道可作答题。
- 幻觉率通过人工核验获得。
- 主题分类模型基于 161 条测试样本进行评估。
- 上述指标为项目自建评估环境下的实验结果，不代表生产环境 SLA 或通用模型基准成绩。

相关评估代码与实验资料见 [`evals/`](./evals/) 和 [`finetune/`](./finetune/)。

---

## 🏗️ 系统架构

以下为系统核心能力的逻辑架构示意。

```mermaid
flowchart TD
    U["用户 / Customer"] --> API["FastAPI · SSE"]

    API --> CTX["Context Management"]
    CTX --> ROUTER["LangGraph · 意图路由"]

    ROUTER --> WF["确定性 Workflow"]
    ROUTER --> AG["Agent 决策"]

    WF --> RAG["RAG 检索引擎"]
    WF --> MCP["MCP 工具引擎"]

    RAG --> VECTOR["Milvus · 向量检索"]
    RAG --> BM25["BM25 · 关键词检索"]

    VECTOR --> FUSION["RRF Fusion"]
    BM25 --> FUSION

    FUSION --> RR["BGE-Reranker"]
    RR --> GATE["Confidence Gate"]

    MCP --> DB[("MySQL")]
    MCP --> TOOL["业务工具"]

    GATE --> AG
    MCP --> AG

    AG --> RESP["受控应答 / 拒答 / 转人工"]
    RESP --> API

    API -.-> OBS["Langfuse"]
    AG -.-> OBS
    RAG -.-> OBS
    MCP -.-> OBS

    OBS --> FLY["Data Flywheel"]
    FLY --> REVIEW["样本审核与数据治理"]
    REVIEW --> KB["Knowledge Base"]
    KB --> RAG

    FLY --> CLS["RoBERTa · 主题分类"]

    classDef entry fill:#2563eb,color:#fff,stroke:#2563eb
    classDef core fill:#0f766e,color:#fff,stroke:#0f766e
    classDef ai fill:#7c3aed,color:#fff,stroke:#7c3aed
    classDef obs fill:#b45309,color:#fff,stroke:#b45309

    class U,API entry
    class WF,ROUTER,CTX,MCP core
    class AG,RAG,GATE,FUSION,RR,CLS ai
    class OBS,FLY,REVIEW obs
```

### 架构分层

| Layer | Responsibility |
| :--- | :--- |
| **API Layer** | HTTP 接口、SSE 流式响应 |
| **Orchestration Layer** | 意图识别、状态管理、工作流编排 |
| **Agent Layer** | 受控推理、业务判断、自然语言生成 |
| **Retrieval Layer** | 混合召回、RRF 融合、重排序、证据校验 |
| **Tool Layer** | MCP 工具注册、权限控制、执行与审计 |
| **Data Layer** | MySQL、Milvus、知识库及业务数据 |
| **Observability Layer** | 链路追踪、质量评估、数据飞轮 |
| **Model Layer** | 多标签主题分类、模型微调及 ONNX 推理 |

---

## ⚡ 核心设计

### 01 / Workflow + Agent 混合编排

传统自主 Agent 在复杂业务场景中可能出现工具调用顺序错误、关键步骤遗漏及未经验证的业务承诺。

MewHelp 基于 LangGraph 构建九类意图到五个出口的分流状态机，将检索、订单查询、政策核验及退款相关操作纳入确定性业务流程。

```mermaid
flowchart TD
    A["用户输入"] --> B["意图识别"]
    B --> C["LangGraph 状态机"]
    C --> D["确定性业务流程"]
    D --> E["知识检索 / 业务工具"]
    E --> F{"证据是否充分"}
    F -->|是| G["Agent 判断与应答"]
    F -->|否| H["拒答 / 转人工"]
    G --> I["流式响应"]
    H --> I
```

核心设计：

- **Deterministic Workflow**：约束关键业务步骤及执行路径。
- **Controlled Agent**：在明确的业务边界内完成判断与应答。
- **Evidence First**：先获取业务证据，再进行回答生成。
- **State Management**：基于 LangGraph 管理执行状态与流程分支。

---

### 02 / Hybrid RAG Pipeline

采用语义向量检索与关键词检索相结合的混合召回方案，兼顾语义理解能力与关键词精确匹配能力。

```mermaid
flowchart TD
    Q["User Query"] --> V["BGE-M3 Embedding"]
    Q --> K["BM25 Retrieval"]

    V --> M["Milvus Vector Search"]
    M --> R["RRF Fusion"]
    K --> R

    R --> RE["BGE-Reranker"]
    RE --> TOP["候选证据"]
    TOP --> G{"Confidence Gate"}

    G -->|通过| LLM["LLM 生成回答"]
    G -->|未通过| F["拒答 / 人工兜底"]
```

| Component | Responsibility |
| :--- | :--- |
| **BGE-M3** | 文本语义向量表示 |
| **Milvus** | 向量索引与相似度检索 |
| **BM25** | 关键词匹配与精确召回 |
| **RRF** | 多路召回结果融合 |
| **BGE-Reranker** | 候选文档相关性重排序 |
| **Confidence Gate** | 证据充分性与置信度校验 |

通过混合召回、排序优化与离线评估，在自建评估集上实现：

- **Recall@5：98%**
- **MRR：89.4%**
- **答案覆盖度：97%**

---

### 03 / Hallucination Governance

幻觉治理不仅依赖 Prompt 约束，还通过生成前的证据检查控制模型回答边界。

系统采用四信号加权置信度 Gate，对检索结果及证据充分性进行综合判断。

```mermaid
flowchart LR
    A["候选证据"] --> B["四信号加权评分"]
    B --> C{"置信度校验"}
    C -->|通过| D["受控生成"]
    C -->|未通过| E["主动拒答"]
    E --> F["人工兜底"]
```

通过离线评估与阈值校准，在回答覆盖能力与幻觉风险之间进行权衡。

| Metric | Result |
| :--- | :---: |
| 人工核验幻觉率 | **0.7%** |
| Gate 误放率 | **0%** |
| Gate 误拦率 | **17%** |

误放率与误拦率反映当前评估集下的阈值取舍，而非对所有未知输入的绝对保证。

---

### 04 / MCP Tool Engine

基于 Model Context Protocol（MCP）构建统一工具注册与执行层，将模型决策与实际业务操作解耦。

```mermaid
flowchart TD
    A["工具调用请求"] --> B["工具注册中心"]
    B --> C["参数校验"]
    C --> D["权限检查"]
    D --> E["MCP 工具执行"]
    E --> F["结果处理"]
    E -.-> G["超时与重试"]
    F --> H["Agent / Workflow"]
    E -.-> I["审计记录"]
```

工具治理能力：

- 统一工具注册与调用接口
- 结构化参数校验
- 业务权限控制
- 超时与异常处理
- 工具调用重试
- 执行结果与审计记录

通过工具治理层约束模型对业务数据和业务操作的访问范围，降低错误调用与越权操作风险。

---

### 05 / Context Engineering

面向长对话与多轮工具调用场景，设计三层上下文管理机制。

```mermaid
flowchart TD
    A["历史对话与工具结果"] --> B["分层上下文管理"]
    B --> C["异步分段摘要"]
    B --> D["历史信息回填"]
    B --> E["工具结果裁剪"]
    C --> F["上下文组装"]
    D --> F
    E --> F
    F --> G["Agent 推理"]
```

核心策略：

- **Hierarchical Context**：分层组织对话上下文。
- **Async Summarization**：对历史对话进行异步分段摘要。
- **History Backfill**：按需回填历史关键信息。
- **Tool Result Trimming**：裁剪冗余工具执行结果。

在项目自建长对话评估中，关键信息保留率提升 **50%**。

---

### 06 / Observability & Data Flywheel

基于 Langfuse 构建可观测性体系，并将低置信度样本、负反馈等数据转化为持续优化知识库的输入。

```mermaid
flowchart LR
    A["Agent 运行"] --> B["Langfuse 链路观测"]
    B --> C["低置信度与负反馈样本"]
    C --> D["样本去重"]
    D --> E["人工审核"]
    E --> F["知识库回灌"]
    F --> G["离线评估"]
    G --> A
```

数据飞轮围绕以下目标展开：

- 定位检索失败与回答质量问题。
- 收集低置信度及用户负反馈样本。
- 对候选数据进行去重与人工审核。
- 将有效知识回灌知识库。
- 通过评估体系验证优化效果。

通过持续反馈机制，使系统具备可追踪、可评估、可迭代的工程化能力。

---

### 07 / Model Fine-tuning

基于 RoBERTa 预训练模型进行 17 类多标签主题分类微调，为知识缺口分析及数据飞轮提供主题分布信息。

```mermaid
flowchart LR
    A["训练数据治理"] --> B["RoBERTa 微调"]
    B --> C["阈值扫描与定标"]
    C --> D["模型评估"]
    D --> E["ONNX 导出"]
    E --> F["主题分类推理"]
```

| Item | Description |
| :--- | :--- |
| Base Model | RoBERTa |
| Task | Multi-label Classification |
| Labels | 17 |
| Test Samples | 161 |
| Micro-F1 | **96.4%** |
| Deployment | ONNX |

相关训练与模型部署代码见 [`finetune/`](./finetune/)。

---

## 🛠️ 技术栈

| Category | Technology |
| :--- | :--- |
| Language | Python 3.12 |
| Backend | FastAPI、SSE、SQLAlchemy 2 |
| Agent Framework | LangChain、LangGraph |
| Tool Protocol | MCP、Function Calling |
| Embedding | BGE-M3 |
| Retrieval | BM25、RRF、BGE-Reranker |
| Vector Database | Milvus |
| Relational Database | MySQL 8.0 |
| Fine-tuning | RoBERTa |
| Model Inference | ONNX |
| Observability | Langfuse |
| Testing | Pytest |
| Environment | uv、Docker |

### 模型接入

通过 OpenAI 兼容接口接入大语言模型，支持根据实际部署环境切换模型服务。

- 阿里云百炼 / Qwen
- DeepSeek
- OpenAI 兼容模型服务
- Ollama 等本地模型服务

模型服务通过环境变量配置，避免在业务代码中硬编码模型凭据。

---

## 🚀 快速开始

### 1. 克隆项目

```bash
git clone https://github.com/ChenxiaoHao/MewHelp.git
cd MewHelp
```

### 2. 安装依赖

项目使用 `uv` 管理 Python 依赖。

安装指南：[uv Documentation](https://docs.astral.sh/uv/)

```bash
uv sync
```

### 3. 配置环境变量

```bash
cp .env.example .env
```

在 `.env` 文件中配置模型服务：

```dotenv
OPENAI_BASE_URL=your_model_endpoint
OPENAI_API_KEY=your_api_key
MODEL_NAME=your_model_name
```

其他数据库、向量检索及可观测性相关配置，请参考仓库中的 `.env.example` 和项目文档。

> 请勿将真实 API Key、数据库密码或其他敏感配置提交至 GitHub。

### 4. 启动基础服务

根据 `docker-compose.yml` 中的服务配置启动所需依赖。

```bash
docker compose up -d
```

完整 RAG 与业务工具功能所需的知识库初始化、数据库初始化及模型配置，请参考 [`docs/`](./docs/) 和 [`dev-notes/`](./dev-notes/)。

### 5. 启动应用

```bash
uv run uvicorn app.main:app --port 8000
```

### 6. 访问服务

| Service | URL |
| :--- | :--- |
| 智能客服界面 | http://127.0.0.1:8000/ |
| Swagger API Docs | http://127.0.0.1:8000/docs |

### 7. 运行测试

```bash
uv run pytest
```

部分集成测试需要提前配置数据库、模型服务及其他外部依赖。

---

## 📂 项目结构

```text
MewHelp/
├── app/                 # 应用核心代码
├── db/                  # 数据库相关资源
├── dev-notes/           # 开发演进与技术记录
├── docs/                # 项目技术文档
├── evals/               # 离线评估与实验
├── finetune/            # 模型微调与分类评估
├── knowledge/           # 知识库资源
├── mcp_servers/         # MCP 工具服务
├── scripts/             # 工程辅助脚本
├── static/              # 前端静态资源
├── tests/               # 自动化测试
├── .env.example         # 环境变量配置模板
├── docker-compose.yml   # 容器服务配置
├── pyproject.toml       # Python 项目配置
├── uv.lock              # 依赖版本锁定
└── README.md            # 项目说明
```

---

## 📚 技术文档

| Directory | Description |
| :--- | :--- |
| [`docs/`](./docs/) | 系统设计与技术文档 |
| [`dev-notes/`](./dev-notes/) | 完整开发演进及技术实践记录 |
| [`evals/`](./evals/) | RAG、置信度及回答质量评估 |
| [`finetune/`](./finetune/) | 分类模型训练、评估与部署 |
| [`mcp_servers/`](./mcp_servers/) | MCP 工具服务实现 |
| [`tests/`](./tests/) | 自动化测试与功能验证 |

---

## 🎯 Design Principles

| Principle | Description |
| :--- | :--- |
| **Reliability** | 使用确定性工作流约束关键业务流程 |
| **Controllability** | 限制 Agent 决策与工具执行边界 |
| **Grounding** | 通过业务证据约束模型回答 |
| **Observability** | 追踪模型、检索与工具执行过程 |
| **Evaluability** | 使用离线评估验证系统优化效果 |
| **Iterability** | 通过数据飞轮持续发现并修复知识缺口 |

---

## 👨‍💻 Author

**ChenxiaoHao**

AI Agent · Backend Engineering · RAG · Context Engineering

- GitHub: [@ChenxiaoHao](https://github.com/ChenxiaoHao)
- Website: [chenxiaohao.xyz](https://chenxiaohao.xyz)

---

<div align="center">

**MewHelp**

Build reliable AI agents, not just chatbots.

构建可靠的 AI Agent，而不仅仅是聊天机器人。

<br/>

<sub>Designed & Developed by ChenxiaoHao</sub>

</div>
