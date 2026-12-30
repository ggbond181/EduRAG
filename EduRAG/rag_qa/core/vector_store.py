#管理向量数据库，进行文档存储和检索。

# 该脚本用于: 向量存储和检索.
# 核心流程: 文档向量生成(BGE-M3) -> 向量入库(Milvus) -> 混合检索(稠密 + 稀疏向量) -> 结果去重 -> 重排序 -> 返回精准文档.
# 常用的检索策略介绍:
#   1. 密集检索: 语义级匹配 -> '苹果关机'匹配'IPhone重启'
#   2. 稀疏检索: 关键词级过滤 -> 去合同中找'违约责任'
#   3. 多向量检索: 逐词细节对比 -> 区分'人工智能'和'AI'
# 好处: 覆盖'语义理解-快速过滤-细节对比'全场景, 适用于: 智能客服,法律文档定位,论文对比分析...

# BGE-M3模型介绍: 是一款超全能的文本'翻译器' + '搜索引擎', 能把文字转成词向量, 帮计算机快速理解和检索信息.

import warnings
warnings.filterwarnings('ignore')
import os,sys

import torch.cuda

#模型设备相关：判断GPU是否可用，为模型选择运行设备
# # todo 0.路径相关
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
rag_qa_path=os.path.dirname(current_dir)

# 3.将rag_qa目录添加到Python的模块搜索路径
sys.path.insert(0,rag_qa_path)

# 4.获取项目根目录
project_root=os.path.dirname(rag_qa_path)

# 5.将项目根目录加入到Python的模块搜索路径
sys.path.insert(0,project_root)
# 导入 BGE-M3 嵌入函数，用于生成文档和查询的向量表示
from milvus_model.hybrid import BGEM3EmbeddingFunction
# 导入 Milvus 相关类，用于操作向量数据库
from pymilvus import MilvusClient, DataType, AnnSearchRequest, WeightedRanker
# 导入 Document 类，用于创建文档对象
from langchain_core.documents import Document
# 导入 CrossEncoder，用于重排序和 NLI 判断
from sentence_transformers import CrossEncoder
# 导入 hashlib 模块，用于生成唯一 ID 的哈希值
import hashlib
from base.config import Config
from base.logger import logger

from rag_qa.core.document_processor import *    #导入自定义的文档加载和切分函数

# todo 2.初始化全局配置 -->实例化对象
conf=Config()

# todo 3.定义VectorStore类:封装向量库的核心操作 ->集合管理,文档入库,混合检索,结果处理
class VectorStore():
    # todo 3.1配置Milvus向量库连接,加载模型,初始化客户端
    def __init__(self,
                 collection_name=conf.MILVUS_COLLECTION_NAME,  #Milvus集合名  我们这里是叫edurag_final
                 host=conf.MILVUS_HOST,                         # Milvus数据库主机地址
                 port=conf.MILVUS_PORT,                         # Milvus数据库端口号
                 database_name=conf.MILVUS_DATABASE_NAME        #Milvus数据库名
                ):
        # 1.向量的连接参数
        self.collection_name=collection_name
        self.host=host
        self.port=port
        self.database_name=database_name

        # 2.初始化日志
        self.logger=logger
        # 3.选择模型运行设备 -->优先使用Gpu,没有的话则用CPU
        self.device='cuda' if torch.cuda.is_available() else 'cpu'
        self.logger.info(f"使用设备:{self.device}")

        # 4.初始化 BGE-Reranker 模型，用于重排序检索结果
        # 4.1拼接重排序本都模型  :bge-reranker-large
        reranker_path=os.path.join(rag_qa_path,'models','bge-reranker-large')

        # 4.2加载模型,指定运行设备
        self.reranker=CrossEncoder(reranker_path,device=self.device)

        # 5.初始化BGE-M3模型-->用于生成文档和查询的向量表示
        # 5.1拼接模型文件本地地址
        m3_path=os.path.join(rag_qa_path,'models','bge-m3')

        # 5.2加载模型->模型用于生成文档和查询的向量提示
        self.embedding_function=BGEM3EmbeddingFunction(
            model_name_or_path=m3_path,
            use_fp16=(self.device=='cuda'), #GPU时启用半精度时间(减少内存使用)
            device=self.device
        )

        # 6.获取稠密向量的维度:固定1024维稠密向量
        self.dense_dim=self.embedding_function.dim['dense']

        # 7.初始化Milvus客户端.建立Milvus连接
        #uri格式:http://主机地址.端口号,db_name指定要连接的数据库
        self.client=MilvusClient(uri=f"http://{self.host}:{self.port}",db_name=self.database_name)

        # 8.调用'私有'方法:创建新集合（若不存在） 或 加载已有集合（若存在）
        self._create_or_load_collection()
    # todo 3.2私有方法：创建新集合（若不存在） 或 加载已有集合（若存在）
    def _create_or_load_collection(self):
        # 检查指定集合是否已存在
        if not self.client.has_collection(self.collection_name):
            # 创建集合 Schema，禁用自动 ID，启用动态字段
            schema = self.client.create_schema(auto_id=False, enable_dynamic_field=True)
            # 添加 ID 字段，作为主键，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="id", datatype=DataType.VARCHAR, is_primary=True, max_length=100)
            # 添加文本字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="text", datatype=DataType.VARCHAR, max_length=65535)
            # 添加稠密向量字段，FLOAT_VECTOR 类型，维度由嵌入函数指定
            schema.add_field(field_name="dense_vector", datatype=DataType.FLOAT_VECTOR, dim=self.dense_dim)
            # 添加稀疏向量字段，SPARSE_FLOAT_VECTOR 类型
            schema.add_field(field_name="sparse_vector", datatype=DataType.SPARSE_FLOAT_VECTOR)
            # 添加父块 ID 字段，VARCHAR 类型，最大长度 100
            schema.add_field(field_name="parent_id", datatype=DataType.VARCHAR, max_length=100)
            # 添加父块内容字段，VARCHAR 类型，最大长度 65535
            schema.add_field(field_name="parent_content", datatype=DataType.VARCHAR, max_length=65535)
            # 添加学科类别字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="source", datatype=DataType.VARCHAR, max_length=50)
            # 添加时间戳字段，VARCHAR 类型，最大长度 50
            schema.add_field(field_name="timestamp", datatype=DataType.VARCHAR, max_length=50)

            # 创建索引参数对象
            index_params = self.client.prepare_index_params()
            # 为稠密向量字段添加 IVF_FLAT 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="dense_vector",
                index_name="dense_index",
                index_type="IVF_FLAT",
                metric_type="IP",
                params={"nlist": 128}
            )
            # 为稀疏向量字段添加 SPARSE_INVERTED_INDEX 索引，度量类型为内积 (IP)
            index_params.add_index(
                field_name="sparse_vector",
                index_name="sparse_index",
                index_type="SPARSE_INVERTED_INDEX",
                metric_type="IP",
                params={"drop_ratio_build": 0.2}    #构建索引时,丢掉20%的低权重值(减少存储,噪声,精度影响较小)
            )

            # 创建 Milvus 集合，应用定义的 Schema 和索引参数
            self.client.create_collection(collection_name=self.collection_name, schema=schema,
                                          index_params=index_params)
            # 记录创建集合的日志
            logger.info(f"已创建集合 {self.collection_name}")
        # 如果集合已存在
        else:
            # 记录加载集合的日志
            logger.info(f"已加载集合 {self.collection_name}")
        # 将集合加载到内存，确保可立即查询
        self.client.load_collection(self.collection_name)

    # todo 3.3定义函数:-->将文档(子块)转换成 向量并插入Milvus中
    def add_document(self,documents):
        # 1.提取所有文档内容列表
        texts=[doc.page_content for doc in documents]

        # 2.使用BGE-M3模型生成文档向量
        #输入:文本列表(texts)
        #输出:字典,含"dense"(稠密向量),"sparse1"(稀疏向量)
        embeddings=self.embedding_function(texts)

        # 3.初始化空列表
        data=[]

        #4.遍历每个文档,组装插入数据(i-->文档索引,doc是document对象)
        for i,doc in enumerate(documents):
            # 4.1生成文档唯一ID-->文档哈希值
            #encode('utf-8')    将字符串转换成字节流-->因为MD5哈希需要字节
            #hexdigest()        将哈希结果转换成16进制字符串
            text_hash=hashlib.md5(doc.page_content.encode('utf-8')).hexdigest()

            # 4.2处理稀疏向量:BGE-M3返回的稀疏向量是矩阵,需要转换成Milvus支持的字典格式
            sparse_vector={}
            # 4.2.1获取第i个文档的稀疏向量行,getrow(i)-->获取矩阵的第i行
            #`[i]]` 是 scipy 稀疏矩阵的索引写法,用列表 `[i]` 作为行索引，取出结果仍然是**二维稀疏矩阵**
            row=embeddings['sparse'][[i]]

            # 4.2.2获取稀疏矩阵的非零索引值 和 对应的权重
            indics=row.indices

            values=row.data

            # 4.2.3组装稀疏矩阵 将索引 和 权重配对
            for idx,val in zip(indics,values):
                sparse_vector[idx]=val
                # print(f"稀疏向量字典:{sparse_vector}")

            # 4.3组装单条插入数据,-->字段要和schema完全对应
            data.append({
                "id": text_hash,                    #唯一ID
                "text": doc.page_content,           #文档内容
                "dense_vector": embeddings["dense"][i], #稠密向量
                "sparse_vector": sparse_vector,         #稀疏向量
                "parent_id": doc.metadata["parent_id"], #父文档ID(从元数据获取)
                "parent_content": doc.metadata["parent_content"],   #父文档内容(从元数据获取)
                "source": doc.metadata.get("source", "unknown"),    #学科类别(从元数据获取)
                "timestamp": doc.metadata.get("timestamp", "unknown")   #时间戳
            })

            # 5.插入数据到Milvus,仅当data非空时执行
            if data:
                # 使用 upsert 操作插入数据，覆盖重复 ID
                self.client.upsert(collection_name=self.collection_name, data=data)
                # 记录插入或更新的文档数量日志
                logger.info(f"已插入或更新 {len(data)} 个文档")


    # todo 3.4定义函数-->混合检索(稠密+稀疏) +重排序,返回精确父文档
    def hybrid_search_with_rerank(self,query,k=conf.RETRIEVAL_K,source_filter=None):
        '''
        该函数用于混合检索(稠密加稀疏向量) + 结果重排序,返回精确父文档
        :param query:   用户查询文本
        :param k:       混合检索返回的Top_K子块数量
        :param source_filter:   学科过滤条件,仅检索该学科的文档,默认None不过滤
        :return:    重排序后的top_m个父文档(m是从conf中获取的)
        '''
        # 1.使用 BGE-M3 嵌入函数生成查询的嵌入
        query_embeddings = self.embedding_function([str(query)])
        # 2.获取查询的稠密向量
        dense_query_vector = query_embeddings["dense"][0]

        # 3.初始化查询的稀疏向量字典
        sparse_query_vector = {}
        # 3.1.获取查询稀疏向量的第 0 行数据->仅一个查询,故取第0行
        row = query_embeddings["sparse"][0].tocsr()
        # 3.2获取稀疏向量的非零值索引
        indices = row.indices
        # 3.3获取稀疏向量的非零值
        values = row.data
        # 3.4将索引和值配对，填充稀疏向量字典
        for idx, value in zip(indices, values):
            sparse_query_vector[idx] = value

        # 4.构建检索过滤表达式:按学科过滤 -->若source_filter存在
        filter_expr=f"source=='{source_filter}'"if source_filter else ''

        # 5.创建稠密向量搜索请求
        dense_request=AnnSearchRequest(
            data=[dense_query_vector],  #查询向量,列表格式
            anns_field='dense_vector',  #检索的向量字段
            param={'metric_type':'IP','params':{'nprobe':10}},       #内积相似度,检索时访问的聚类数
            limit=k,        #返回Top_k结果
            expr=filter_expr #应用过滤表达式
        )
         # 6.创建稀疏向量搜索请求
        sparse_request = AnnSearchRequest(
            data=[sparse_query_vector],     #列表格式
            anns_field="sparse_vector",     #检索的字段
            param={"metric_type": "IP", "params": {}},      #稀疏向量无需额外参数,只需要指定度量类型
            limit=k,        #返回Top_k结果
            expr=filter_expr        #应用过滤表达式
        )
        # 7.创建加权排序器，稀疏向量权重 0.7，稠密向量权重 1.0
        ranker = WeightedRanker(0.7, 1.0)
        # 8.执行混合搜索，返回 Top-K 结果
        results = self.client.hybrid_search(
            collection_name=self.collection_name,   #目标集合
            reqs=[dense_request, sparse_request],   #混合检索请求列表
            ranker=ranker,                          #加权排序器
            limit=k,                                #返回Top_k结果
            output_fields=["text", "parent_id", "parent_content", "source", "timestamp"]        #指定返回的内容
        )[0]        #因为就一个查询,所以就返回第0个元素

        # 9.将检索结果转换成LangChain Documents对象
        #把列表套字典,转成Document对象
        sub_chunks = [self._doc_from_hit(hit["entity"]) for hit in results]
        # print(f'sub_chunks-->{len(sub_chunks)}')

        # 10.从子块中提取去重的父文档
        parent_docs = self._get_unique_parent_docs(sub_chunks)

        # 如果只有1个文档，直接返回跳过重排序
        if len(parent_docs) < 2:
            return parent_docs[:conf.CANDIDATE_M]
            # 如果有父文档，进行重排序
        if parent_docs:
            # 创建查询与文档内容的配对列表
            pairs = [[query, doc.page_content] for doc in parent_docs]
            # 使用 BGE-Reranker 计算每个配对的得分
            scores = self.reranker.predict(pairs)
            # 根据得分从高到低排序文档
            ranked_parent_docs = [doc for _, doc in sorted(zip(scores, parent_docs), reverse=True)]
        # 如果没有父文档，返回空列表
        else:
            ranked_parent_docs = []

        # 返回前 k 个重排序后的文档
        return ranked_parent_docs[:conf.CANDIDATE_M]
    # todo 3.5定义函数 -->从子块列表中提取去重的父文档
    def _get_unique_parent_docs(self, sub_chunks):
        # 初始化集合，用于存储已处理的父块内容（去重）
        parent_contents = set()
        # 初始化列表，用于存储唯一父文档
        unique_docs = []
        # 遍历所有子块
        for chunk in sub_chunks:
            # 获取子块的父块内容，默认为子块内容
            parent_content = chunk.metadata.get("parent_content", chunk.page_content)
            # 检查父块内容是否非空且未重复
            if parent_content and parent_content not in parent_contents:
                # 创建新的 Document 对象，包含父块内容和元数据
                unique_docs.append(Document(page_content=parent_content, metadata=chunk.metadata))
                # 将父块内容添加到去重集合
                parent_contents.add(parent_content)
        # 返回去重后的父文档列表
        return unique_docs

    # todo 3.6将Mivlus结果(hit)转换成LangChain Document对象
    def _doc_from_hit(self, hit):
        # 创建并返回 Document 对象，填充内容和元数据
        return Document(
            page_content=hit.get("text"),
            metadata={
                "parent_id": hit.get("parent_id"),
                "parent_content": hit.get("parent_content"),
                "source": hit.get("source"),
                "timestamp": hit.get("timestamp")
            }
        )

# todo 4.测试代码
if __name__=="__main__":
    # 1.实例化VectorStore对象
    vector_store=VectorStore()

    # # 2.定义遍历
    # directory_path='../data/ai_data'
    #
    # # 2.1.获取所有处理后的文档
    # documents=process_documents(directory_path)
    #
    # # 2.2.添加文档到Milvus中
    # vector_store.add_document(documents)

    # 3.混合检索+结果重拍
