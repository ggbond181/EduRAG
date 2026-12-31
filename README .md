# EduRAG · 中文教育问答系统

EduRAG 让学生用自然语言查询课程大纲、教学安排和学习资料。系统可以从已有问答库中匹配标准答案，也可以从课程文档中检索相关段落，再由大语言模型组织回答。

例如，学生问「这门课的实训项目什么时候交，要提交哪些材料？」时，截止日期和提交要求可能分散在两份文档里。EduRAG 支持将复合问题拆成多个子问题，分别检索课程资料，再合并上下文生成回答。

[运行文档问答](#运行文档问答) · [接入标准问答库](#接入标准问答库) · [会话历史与字段迁移](#mysql-会话历史与字段迁移) · [项目结构](#项目结构) · [常见问题](#常见问题)

## 工作原理

```mermaid
flowchart TD
    A[文档问答入口] --> C{BERT 查询分类}
    B[综合问答入口] --> D{BM25 匹配标准问题}
    D -->|命中| E[返回 MySQL 中的标准答案]
    D -->|需要补充检索| C
    C -->|通用知识| F[大语言模型直接回答]
    C -->|专业咨询| G[选择检索策略]
    G --> H[Milvus 稠密与稀疏混合检索]
    H --> I[BGE 重排序与父文档去重]
    I --> J[结合课程资料生成回答]
```

**文档切分**保留两个粒度的文本。系统用较短的子块匹配问题，再取回对应的父块，让大模型能看到命中段落前后的限定条件和说明。

**检索策略**由问题决定。下表展示各策略适合处理的问题，实际选择取决于模型输出。

| 策略 | 示例问题 | 检索方式 |
| --- | --- | --- |
| 直接检索 | Python 课程有多少课时？ | 用原问题匹配资料 |
| 子查询检索 | Java 和 Python 两门课分别有哪些实训项目？ | 拆分问题，分别检索后合并结果 |
| 回溯问题检索 | 没学过微积分，能直接上这门课吗？ | 先查找课程的先修要求，再回答具体问题 |
| 假设问题检索（HyDE） | 结课作品一般怎么评分？ | 生成假设性回答作为检索线索，再查找实际评分规则 |

## 运行文档问答

以下命令以 Windows Anaconda Prompt 为例。首次运行需要准备 **Milvus 服务、可用的大模型接口、三个公开模型和一个二分类器**。文档问答入口可独立使用，无需先搭建 MySQL 和 Redis。

### 1. 安装依赖

```bat
git clone https://github.com/ggbond181/EduRAG.git
cd EduRAG
conda create -n edurag python=3.10 -y
conda activate edurag
python -m pip install -r requirements.txt
python -m pip check
```

以下步骤默认在包含 `requirements.txt` 和 `rag_qa/` 的项目根目录执行。

### 2. 配置服务

启动 Milvus，确认数据库可连接。复制配置模板，生成本地配置文件。

```bat
if not exist config.ini copy config.example.ini config.ini
```

打开 `config.ini`，根据实际环境设置以下参数。

| 配置段 | 参数 | 用途 |
| --- | --- | --- |
| `[milvus]` | `host`、`port` | Milvus 服务地址，模板使用 `localhost:19530` |
| `[milvus]` | `database_name`、`collection_name` | 已存在的数据库及存放课程向量的集合 |
| `[llm]` | `model`、`dashscope_base_url` | 已开通的模型名称及所在区域的 OpenAI 兼容接口地址 |
| `[llm]` | `dashscope_api_key` | 接口密钥，也可通过环境变量 `DASHSCOPE_API_KEY` 提供 |
| `[app]` | `valid_sources` | 可选学科标识，如 `["ai", "java", "test", "ops", "bigdata"]` |

系统会将用户问题和检索到的相关片段发送至所配置的大模型服务。请根据资料的使用范围选择合适的服务。

### 3. 下载模型

仓库不附带模型权重。点击模型名称可查看原始模型卡、许可条款及文件列表。

| 模型 | 作用 | 本地目录 |
| --- | --- | --- |
| [BERT Base Chinese](https://huggingface.co/google-bert/bert-base-chinese) | 中文分词与分类器初始化 | `rag_qa/models/bert-base-chinese/` |
| [BGE-M3](https://huggingface.co/BAAI/bge-m3) | 生成稠密与稀疏向量 | `rag_qa/models/bge-m3/` |
| [BGE Reranker Large](https://huggingface.co/BAAI/bge-reranker-large) | 对候选文档重新排序 | `rag_qa/models/bge-reranker-large/` |

可使用以下命令下载完整模型仓库。下载量较大，请预留磁盘空间。

```bat
python -c "from huggingface_hub import snapshot_download; snapshot_download('google-bert/bert-base-chinese', local_dir='rag_qa/models/bert-base-chinese')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-m3', local_dir='rag_qa/models/bge-m3')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('BAAI/bge-reranker-large', local_dir='rag_qa/models/bge-reranker-large')"
```

手动下载时，请保留各模型的配置、分词器、权重和配套子目录。检查每个目标目录下是否直接包含 `config.json`。

### 4. 准备查询分类器

**已有微调模型**时，将兼容的 BERT 二分类模型放入 `rag_qa/models/bert-query-classifier/`，确认标签映射为 `0 = 通用知识`、`1 = 专业咨询`。基础 BERT 目录仍需保留，系统从该目录加载分词器。

**自行训练**时，先准备 UTF-8 编码的 `rag_qa/classify_data/model_generic_5000.json`。训练集需自行提供。文件使用 JSON Lines 格式，每行一个对象。以下两行只展示数据格式，实际训练需要覆盖两类问题的更多样本。

```jsonl
{"query":"请解释一下什么是机器学习。","label":"通用知识"}
{"query":"机器学习课程的期末项目需要提交哪些文件？","label":"专业咨询"}
```

首次训练时，保留分类器输出目录为未创建状态。程序会尝试从已有目录加载模型，空目录会导致加载失败。训练脚本使用相对路径，请按顺序执行：

```bat
cd rag_qa\core
python -c "from query_classifier import QueryClassifier; QueryClassifier().train_model('../classify_data/model_generic_5000.json')"
python query_classifier.py
cd ..\..
```

第一条 Python 命令训练、保存并评估分类器，第二条运行示例预测。训练完成后，检查 `rag_qa/models/bert-query-classifier/` 中是否生成了配置和权重文件。

### 5. 导入第一份课程资料

资料按学科存放，目录名称采用 `<学科标识>_data`。例如，学科标识 `ai` 对应 `rag_qa/data/ai_data/`。

创建 UTF-8 文本文件 `rag_qa/data/ai_data/course.txt`，写入以下虚构课程资料，用于验证检索结果。

```text
人工智能基础课的期末实训项目是校园问答助手。
提交截止时间为第十六周周五 18:00。
每组需提交项目源码、实验报告和三分钟演示视频。
```

将资料导入 Milvus：

```bat
python rag_qa/main.py --data-processing --data-dir rag_qa/data
```

日志中应出现目标学科目录及添加的文档块数量。未创建的其他学科目录会被跳过。

### 6. 开始提问

```bat
python rag_qa/main.py
```

在终端中输入问题和学科标识。学科留空时不限定检索范围，输入 `exit` 退出。

```text
请输入您的问题：人工智能基础课的期末实训项目什么时候截止，需要提交什么？
请输入学科类别 (ai/java/test/ops/bigdata) (直接回车默认不过滤)：ai
```

可对照原文检查回答是否包含 **第十六周周五 18:00**，以及 **项目源码、实验报告、三分钟演示视频** 三项材料。若回答遗漏了课程细节，可先查看分类日志，确认问题是否进入专业咨询分支。

## 接入标准问答库

对于报名流程、课程费用等已有统一答复的问题，可以使用 MySQL 保存问答对，配合 Redis 缓存和 BM25 检索。综合入口会优先查找标准答案，当检索模块要求回退时再调用文档问答。

1. 启动 MySQL 和 Redis，创建用于存放问答的数据库，填写 `config.ini` 中的 `[mysql]` 和 `[redis]`。
2. 准备 UTF-8 CSV 文件 `mysql_qa/data/faq.csv`，表头为 `学科名称,问题,答案`。
3. 在项目根目录初始化 `jpkb` 表并导入问答数据。首次导入后无需在每次启动时重复执行。

```bat
python -c "from mysql_qa import MYSQLClient; db=MYSQLClient(); db.create_table(); db.insert_data('mysql_qa/data/faq.csv'); db.close()"
```

根据需要选择入口：

| 命令 | 运行模式 |
| --- | --- |
| `python mysql_qa/main.py` | 单独查询标准问答库 |
| `python rag_qa/main.py` | 使用 BERT 分类与文档检索问答 |
| `python old_main.py` | 先匹配标准问答，再按需使用 RAG |

## MySQL 会话历史与字段迁移

使用 `new_main.py` 中的会话历史功能时，系统通过 `init_conversation_table()` 创建 `conversations` 表，按会话保存问题、回答和时间戳。标准问答库使用的是另一张表 `jpkb`。只运行 `rag_qa/main.py` 或仅使用标准问答库时，可以跳过本节。

### 首次建表

当前建表语句将回答列定义为 `answer TEXT NOT NULL`，字符集和排序规则继承表的默认设置。如需在新建表时明确指定这两项，可将建表语句中的回答列定义写为：

```sql
answer TEXT CHARACTER SET utf8mb4 COLLATE utf8mb4_unicode_ci NOT NULL,
```

这一行是建表语句的片段，末尾逗号用于连接下一列。已有表不会随 `CREATE TABLE IF NOT EXISTS` 自动更新。

### 已有表升级

连接到 `config.ini` 中 `[mysql]` 指定的数据库，先查看实际表结构和回答列的空值数量：

```sql
SELECT DATABASE();
SHOW CREATE TABLE conversations;
SHOW FULL COLUMNS FROM conversations LIKE 'answer';
SELECT COUNT(*) AS null_answers
FROM conversations
WHERE answer IS NULL;
```

如果该列已是 `TEXT`、排序规则为 `utf8mb4_unicode_ci` 且 `Null` 为 `NO`，无需重复执行。若字段定义不同，请先备份数据，确认已有内容适合转换为 `TEXT`，并按业务规则处理现有的 `NULL`。原列若有需要保留的注释或默认值，应在修改时一并声明。

```sql
ALTER TABLE conversations
MODIFY COLUMN answer TEXT
CHARACTER SET utf8mb4
COLLATE utf8mb4_unicode_ci
NOT NULL;
```

此语句只修改 `answer` 列。`utf8mb4` 支持包括 Emoji 在内的四字节 Unicode 字符，`utf8mb4_unicode_ci` 用于不区分大小写的文本比较，`NOT NULL` 禁止写入 SQL 空值，但允许空字符串。若原列已经是 `TEXT`，此次修改不会增加容量。写入特殊字符时，客户端连接也需要支持 `utf8mb4`。

执行后重新检查列定义和当前连接的字符集：

```sql
SHOW FULL COLUMNS FROM conversations LIKE 'answer';
SELECT @@character_set_client, @@character_set_connection;
```

## 项目结构

```text
EduRAG/
├── base/                       配置读取与日志
├── mysql_qa/
│   ├── cache/                  Redis 缓存
│   ├── db/                     MySQL 连接与数据导入
│   ├── retrieval/              BM25 检索
│   └── main.py                 标准问答入口
├── rag_qa/
│   ├── core/                   查询分类、检索策略、向量存储与回答生成
│   ├── edu_document_loaders/   课程文档加载与 OCR
│   ├── edu_text_spliter/       中文文本切分
│   ├── rag_assessment/         RAGAS 评估脚本
│   └── main.py                 文档导入与交互问答入口
├── new_main.py                 会话历史管理（查询入口尚未实现）
├── old_main.py                 综合问答入口
├── config.example.ini          配置模板
└── requirements.txt            Python 依赖
```

模型、训练样本、课程资料和评估数据由使用者在本地准备。

## 常见问题

**为什么运行分类脚本后只看到预测结果？**

`query_classifier.py` 的默认入口运行示例预测。首次训练需显式调用 `train_model()`，具体命令见第 4 步。

**为什么导入后仍然查不到课程资料？**

先确认导入日志中的文档块数量大于零，再核对导入和问答使用的 Milvus 数据库及集合。尝试在学科选项处直接回车，检查问题是否与学科过滤有关。

**如何调整检索到的上下文长度？**

在 `config.ini` 的 `[retrieval]` 中调整父块大小 `parent_chunk_size`、子块大小 `child_chunk_size` 和重叠长度 `chunk_overlap`。修改切分参数后，需要重新处理原始文档。可使用新集合对比不同切分设置的效果。
