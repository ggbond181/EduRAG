# EduRAG · 中文教育问答系统

EduRAG 根据问题类型选择回答方式。BERT 将问题分为「通用知识」和「专业咨询」。通用问题交给大语言模型回答，专业问题先从课程资料中检索相关段落，再结合上下文生成回答。

例如，导入人工智能课程大纲后，可以问「这门课的第一阶段有哪些学习内容？」，并选择 `ai`，把检索范围限定在人工智能资料中。

> **模型需自行准备。** 本发布包不含模型权重、分类训练集、课程文档、MySQL 问答数据及评估数据。请自行准备有权使用的数据。下载三个公开模型后，用分类数据在本地训练查询分类器。若已有兼容的分类器，可直接放入指定目录，跳过训练。

## 工作流程

- **建立知识库**：按学科读取文档，切分为父块和子块，用 BGE-M3 生成稠密和稀疏向量，写入 Milvus。
- **检索与回答**：根据问题选择检索策略，支持回溯问题、子查询和假设问题检索。通过 BGE 重排序并合并相关上下文，调用大语言模型回答。
- **结构化问答**：`mysql_qa/` 提供独立的 MySQL、Redis 和 BM25 问答路径。下文以 `rag_qa/main.py` 的命令行流程为例。

## 1. 安装环境

以下命令适用于 Windows Anaconda Prompt。下载或克隆项目后，进入包含 `requirements.txt` 的项目根目录。建议在独立环境中安装，以下以 Python 3.10 为例。

```bat
conda create -n EduRAG python=3.10 -y
conda activate EduRAG
python -m pip install -r requirements.txt
python -m pip check
```

## 2. 配置服务

首次配置时，在项目根目录执行：

```bat
if not exist config.ini copy config.example.ini config.ini
```

编辑本地 `config.ini`。只使用自己信任的配置文件，当前代码通过 Python 的 `eval` 解析 `valid_sources`。

| 配置段 | 需要填写或检查的内容 |
| --- | --- |
| `[llm]` | 将 `model` 换成账号已开通的模型名，核对所在区域的兼容接口地址。通过环境变量 `DASHSCOPE_API_KEY` 或本地 `dashscope_api_key` 提供密钥。 |
| `[milvus]` | 启动可访问的 Milvus 服务，指定主机、端口、已有数据库和集合名称。首次测试建议使用独立集合。 |
| `[app]` | `valid_sources` 中的学科标识对应数据目录，例如 `ai` 对应 `ai_data/`。 |
| `[mysql]`、`[redis]` | 使用结构化问答时，另外配置相应服务、账号和数据。 |

模型调用可能产生费用。问题和检索到的文档片段可能发送给配置的大模型服务，请仅使用获准处理的资料。

## 3. 下载公开模型

打开下表中的模型主页，在 **Files and versions** 查看文件。将每个模型的配置、分词器、PyTorch 权重和所需子目录一起保存，保留仓库内的相对路径。也可以使用下方命令下载。

| 模型主页 | 项目根目录下的目标路径 | 用途 |
| --- | --- | --- |
| [google-bert/bert-base-chinese](https://huggingface.co/google-bert/bert-base-chinese) | `rag_qa/models/bert-base-chinese/` | 中文分词与分类器初始化 |
| [BAAI/bge-m3](https://huggingface.co/BAAI/bge-m3) | `rag_qa/models/bge-m3/` | 稠密和稀疏向量编码 |
| [BAAI/bge-reranker-large](https://huggingface.co/BAAI/bge-reranker-large) | `rag_qa/models/bge-reranker-large/` | 候选文档重排序 |

在项目根目录按需执行。以下命令下载完整模型仓库，可能包含多种权重格式，请预留磁盘空间。

```bat
python -c "from huggingface_hub import snapshot_download; snapshot_download('google-bert/bert-base-chinese', local_dir='rag_qa/models/bert-base-chinese')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='rag_qa/models/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-large', local_dir='rag_qa/models/bge-reranker-large')"
```

检查每个模型目录下是否直接包含 `config.json`，避免多套一层同名文件夹。即使已有分类器，也要保留基础 BERT 目录，代码从这里加载分词器。

可选的 `AliTextSplitter` 使用 `rag_qa/models/nlp_bert_document-segmentation_chinese-base/`。默认文档流程使用递归切分和 Markdown 切分，无需为此下载额外的语义切分权重。

## 4. 准备查询分类器

**已有训练结果**：将兼容的二分类模型和分词器文件放入 `rag_qa/models/bert-query-classifier/`。标签映射为 `0 = 通用知识`、`1 = 专业咨询`。

**首次训练**：确认 `rag_qa/classify_data/model_generic_5000.json` 存在。尽管扩展名是 `.json`，程序会按行读取，每行应为一个独立的 JSON 对象。以下仅展示格式。

```jsonl
{"query":"你好，请介绍一下自己。","label":"通用知识"}
{"query":"人工智能课程有哪些实训项目？","label":"专业咨询"}
```

不要提前创建空的 `bert-query-classifier` 目录。程序发现该目录已存在时会尝试加载已有模型。若要重新训练并保留旧结果，请先备份原目录。

从项目根目录执行以下命令。切换工作目录是为了匹配训练代码中的相对路径。

```bat
cd rag_qa\core
python -c "from query_classifier import QueryClassifier; QueryClassifier().train_model('../classify_data/model_generic_5000.json')"
python query_classifier.py
cd ..\..
```

第一条 Python 命令执行训练，保存分类器并评估。第二条运行示例预测。单独运行 `query_classifier.py` 不会启动训练。训练结束后，确认分类器目录中有 `config.json` 和模型权重文件，再启动问答。

## 5. 导入资料并开始问答

将获准使用的文档放入 `rag_qa/data/<学科标识>_data/`。首次测试可在 `rag_qa/data/ai_data/` 下放一份 UTF-8 编码的课程说明文本。确认 Milvus 已启动，在项目根目录执行：

```bat
python rag_qa/main.py --data-processing --data-dir rag_qa/data
```

查看日志，确认目标学科已添加文档块。没有资料的学科目录会被跳过。然后启动交互：

```bat
python rag_qa/main.py
```

输入问题后填写学科标识，例如 `ai`。直接回车表示不限制学科。输入 `exit` 退出。首次验证建议提问一条只有刚导入的资料才能回答的问题，并对照原文核实答案。

## 常见问题

| 现象 | 建议检查 |
| --- | --- |
| 找不到模型或报缺少配置文件 | 查看模型目录是否多了一层，确认权重已完整下载。分类器目录名使用连字符。 |
| 分类结果不可靠 | 检查是否加载了微调后的权重。仅初始化基础 BERT 得到的分类头尚未训练。 |
| 资料已放入却检索不到 | 检查学科标识、导入日志，以及导入和查询时指向的 Milvus 数据库与集合是否一致。 |
| 大模型调用失败 | 核对 API 密钥、模型名和接口区域。分享报错时先移除凭据。 |

## 可选评估

使用 `rag_qa/rag_assessment/rag_as.py` 前，单独配置环境变量 `OPENAI_API_KEY`，按实际可用的模型修改评估模型名，并准备 Ollama 嵌入模型和评估数据。

## 提交代码前

只提交脱敏配置模板。将 `config.ini`、`.env`、`rag_qa/models/`、训练检查点和日志保留在本地。公开课程文件、训练样本和评估结果前，请确认发布权限并移除个人信息。
