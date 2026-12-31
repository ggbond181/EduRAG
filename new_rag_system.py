#该脚本用于：RAG系统的核心逻辑-->实现RAG(检索增强生成)系统的核心逻辑,整合查询分类(意图识别),策略选择,文档检索 和 答案生成

# todo 1.导包
import warnings
warnings.filterwarnings('ignore')
import os,sys
# todo 2.配置项目路径 -->确保程序能正确导入其他目录的模块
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

# core/rag_system.py 源码
#   导入 time 模块，用于计算时间
import time                                 #导入时间模块,用于计算时间
from base.config import Config              #配置文件
from base.logger import logger              #日志对象


from rag_qa.core.prompts import RAGPrompts                  # 导入RAG相关的提示模板 -->定义大模型的输入和输出格式
from rag_qa.core.query_classifier import QueryClassifier    # 导入查询分类器-->判断用户输入的问题是通用知识 还是 专业查询,即用户的意图识别
from rag_qa.core.strategy_selector import StrategySelector  # 导入策略选择器-->专业咨询的情况下,用哪种检索策略
from rag_qa.core.vector_store import VectorStore            # 导入向量数据库对象-->存储和检索文档向量

# 优化1 新增导包
from transformers import BertTokenizer,BertModel
local_model_path=r"D:\xuexi\111llmpy\07_EduRag\integrated_qa_sysytem\rag_qa\models\bert-base-chinese"
tokenizer=BertTokenizer.from_pretrained(local_model_path)
model=BertModel.from_pretrained(local_model_path)
from openai import OpenAI               #使用接口
# 加载项目配置
conf =Config()

# todo 3.定义RAGSystem类-->封装RAG系统的完整流程 即-->查询分类 -->策略选择-->文档检索-->答案生成
class RAGSystem:
    # todo 3.1初始化方法,创建RAG系统所需的核心组件
    def __init__(self,vector_store,llm):
        '''
        初始化RAG系统
        :param vector_store:    向量数据库对象.用于存储和检索文档,提供相似性搜索功能
        :param llm:             大语言模型调用-->接收提示文本,返回模型的回答
        '''
        # 1.保存向量数据对象
        self.vector_store=vector_store
        # 2.保存大模型调用函数
        self.llm=llm
        # 3.加载RAG提示模板-->定义生成答案时的固定格式
        self.rag_prompt=RAGPrompts.rag_prompt()
        # 4.初始化查询分类器
        # 4.1拼接分类模型的地址
        classifier_path=os.path.join(rag_qa_path,'models','bert-query-classifier')
        # 4.2创建查询分类器实例
        self.query_classifier= QueryClassifier(classifier_path)
        # 5.初始化策略选择器
        self.strategy_selector = StrategySelector()

    #   todo 3.2定义私有方法，使用假设文档进行检索（HyDE）-->生成假设答案，用假设答案检索相关文档
    def _retrieve_with_hyde(self, query,source_filter=None):
        '''
        作用:针对与抽象与开放性的查询,生成假设性答案,再用假设性答案检索文档-->解决抽象查询直接检索文档,匹配度低的问题
        :param query:       用户的查询
        :param  source_filter:  检索过滤来源条件(str或None) 例如:education表示只检索与教育有关的文档,None表示不过滤
        :return:
        '''
        logger.info(f"使用 HyDE 策略进行检索 (查询: '{query}')")
        #   1.获取假设问题生成的 Prompt 模板
        hyde_prompt_template = RAGPrompts.hyde_prompt() # 使用 template 后缀区分
        #   2.调用大语言模型生成假设答案
        try:
            hypo_answer = self.llm(hyde_prompt_template.format(query=query)).strip()
            logger.info(f"HyDE 生成的假设答案: '{hypo_answer}'")
            #   3.使用假设答案进行检索，并返回检索结果
            #   注意：HyDE 通常只用于生成检索向量，不一定需要 rerank 这一步，但这里复用了
            return self.vector_store.hybrid_search_with_rerank(
                hypo_answer,
                k=conf.RETRIEVAL_K, # 使用 K 而非 M
                source_filter=source_filter #过滤条件
            )
        except Exception as e:
            logger.error(f"HyDE 策略执行失败: {e}")
            return []


    # todo 3.3  定义私有方法，使用子查询进行检索-->将复杂查询拆分成子查询,分别检索后合并结果
    def _retrieve_with_subqueries(self, query):
        '''
        针对于多实体/多方面的复杂查询,拆分成多个子查询,分别检索后,合并去重-->解决多维度查询检索不全面的问题
        :param query:
        :return:
        '''
        logger.info(f"使用子查询策略进行检索 (查询: '{query}')")
        #   获取子查询生成的 Prompt 模板
        subquery_prompt_template = RAGPrompts.subquery_prompt() # 使用 template 后缀区分
        try:
            #   调用大语言模型生成子查询列表
            subqueries_text = self.llm(subquery_prompt_template.format(query=query)).strip()
            subqueries = [q.strip() for q in subqueries_text.split("\n") if q.strip()]
            logger.info(f"生成的子查询: {subqueries}")
            if not subqueries:
                 logger.warning("未能生成有效的子查询")
                 return []

            #   初始化空列表，用于存储所有子查询的检索结果
            all_docs = []
            #   遍历每个子查询
            for sub_q in subqueries:
                #   使用子查询进行检索，并将结果添加到列表中
                #   这里对每个子查询都执行了 hybrid search + rerank，开销可能较大
                docs = self.vector_store.hybrid_search_with_rerank(
                    sub_q, k=conf.RETRIEVAL_K # 使用 K
                )
                all_docs.extend(docs)
                logger.info(f"子查询 '{sub_q}' 检索到 {len(docs)} 个文档")

            #   对所有检索结果进行去重 (基于对象内存地址，如果 Document 内容相同但对象不同则无法去重)
            #   更可靠的去重方式是基于文档内容或 ID
            unique_docs_dict = {doc.page_content: doc for doc in all_docs} # 基于内容去重
            unique_docs = list(unique_docs_dict.values())

            logger.info(f"所有子查询共检索到 {len(all_docs)} 个文档, 去重后剩 {len(unique_docs)} 个")
            #   返回去重后的文档，限制数量 (是否需要在此处限制? retrieve_and_merge 末尾会限制)
            # return unique_docs[: Config.CANDIDATE_M]
            return unique_docs # 返回所有唯一文档，让 retrieve_and_merge 处理数量

        except Exception as e:
            logger.error(f"子查询策略执行失败: {e}")
            return []

    #   todo 3.4 定义私有方法，使用回溯问题进行检索-->将复杂查询转换成基础问题后再检索
    def _retrieve_with_backtracking(self, query):
        logger.info(f"使用回溯问题策略进行检索 (查询: '{query}')")
        #   获取回溯问题生成的 Prompt 模板
        backtrack_prompt_template = RAGPrompts.backtracking_prompt() # 使用 template 后缀区分
        try:
            #   调用大语言模型生成回溯问题
            simplified_query = self.llm(backtrack_prompt_template.format(query=query)).strip()
            logger.info(f"生成的回溯问题: '{simplified_query}'")
            #   使用回溯问题进行检索，并返回检索结果
            return self.vector_store.hybrid_search_with_rerank(
                simplified_query, k=conf.RETRIEVAL_K # 使用 K
            )
        except Exception as e:
            logger.error(f"回溯问题策略执行失败: {e}")
            return []

    # todo 3.5核心方法:根据检索策略检索文档,用合并或筛选 最终上下文对象.
    def retrieve_and_merge(self, query, source_filter=None, strategy=None):  #   新增 strategy 参数
        '''
        统一入口:根据指定策略(或自动选择策略)调用对应检索方法,筛选最终用于生成答案的上下文文档
        :param query:       #用户的原始查询文本 -->传给策略选择器 和 检索方法
        :param source_filter:   #检索来源过滤条件
        :param strategy:        #选择策略
        :return:    list[Document]
        '''
        # 1.如果未指定检索策略，则使用策略选择器选择
        if not strategy:
            strategy = self.strategy_selector.select_strategy(query)
        #2.根据检索策略选择不同的检索方式
        ranked_sub_chunks = []  # 初始化
        if strategy == "回溯问题检索":
            ranked_sub_chunks = self._retrieve_with_backtracking(query)
        elif strategy == "子查询检索":
            ranked_sub_chunks = self._retrieve_with_subqueries(query)  # 返回的是唯一文档列表
            # 注意：子查询返回的是已 rerank 过的父文档或子块列表，后续合并逻辑可能需要调整
            # 当前实现中，子查询返回的是初步检索（可能已rerank）的块，再进行合并
        elif strategy == "假设问题检索":
            ranked_sub_chunks = self._retrieve_with_hyde(query)
        else:  # 默认或“直接检索”
            logger.info(f"使用直接检索策略 (查询: '{query}')")
            ranked_sub_chunks = self.vector_store.hybrid_search_with_rerank(
                query, k=conf.RETRIEVAL_K, source_filter=source_filter
            )  # 注意 hybrid_search_with_rerank 返回的是 rerank 后的父文档
        # 3.选择最终上下文文档,截取前conf.CANDIDATE_M个文档(控制上下文长度,避免llm输出超限)
        logger.info(f"策略 '{strategy}' 检索到 {len(ranked_sub_chunks)} 个候选文档 (可能已是父文档)")
        final_context_docs = ranked_sub_chunks[:conf.CANDIDATE_M]   #截取前conf.CANDIDATE_M个文档
        logger.info(f"最终选取 {len(final_context_docs)} 个文档作为上下文")
        return final_context_docs


    # 优化2
    # todo 3.6定义方法->生成答案
    def generate_answer(self,query,source_filter=None,history=None):
        '''
        根据查询类型直接使用LLM或者执行RAG流程,支持流式输出
        :param query:   用户录入的原始查询文本(str形似)
        :param source_filter:   检索来源过滤条件,仅对'专业咨询'生效
        :param history:         会话历史(列表,可选),包含字典{'question':问题,'answer':'答案'}
        :return:
        '''
        # 记录查询开始时间,用于计算查询耗时
        start_time = time.time()
        logger.info(f"开始处理查询: '{query}', 学科过滤: {source_filter}")

        # 1.验证并处理对话历史,确保格式正确
        if history is not None and not isinstance(history, list):
            logger.warning(f"无效的历史格式: {type(history)}，忽略历史")
            history = []
        elif history:
            history = history[-5:]  # 限制最多5轮
            for h in history:
                if not (isinstance(h, dict) and "question" in h and "answer" in h):
                    logger.warning(f"无效的历史条目: {h}，忽略历史")
                    history = []
                    break

        # 2.构造历史上下文,格式化历史记录为字符串
        history_context = ""
        if history:
            history_context = "\n".join(
                [f"Q: {h['question']}\nA: {h['answer']}" for h in history]
            )
            logger.info(f"使用对话历史: {history_context[:100]}...")

        #   3.判断查询类型 -->通过分类器区分'专业咨询'和'通用知识 '
        query_category = self.query_classifier.predict_category(query)
        logger.info(f"查询分类结果：{query_category} (查询: '{query}')")

        #  4. 如果查询属于“通用知识”类别，则直接使用 LLM 回答,查询为'专业咨询'则进行RAG查询
        if query_category == "通用知识":
            logger.info("查询为通用知识，直接调用 LLM")
            prompt_input = self.rag_prompt.format(
                context="", history=history_context, question=query, phone=conf.CUSTOMER_SERVICE_PHONE
            )  # 不使用上下文
            try:
                answer = self.llm(prompt_input)
            except Exception as e:
                logger.error(f"直接调用 LLM 失败: {e}")
                answer = f"抱歉，处理您的通用知识问题时出错。请联系人工客服：{conf.CUSTOMER_SERVICE_PHONE}"
            processing_time = time.time() - start_time
            logger.info(
                f"通用知识查询处理完成 (耗时: {processing_time:.2f}s, 查询: '{query}')"
            )
            return answer

        #   否则，进行 RAG 检索并生成答案
        logger.info("查询为专业咨询，执行 RAG 流程")
        #  5.选择检索策略
        strategy = self.strategy_selector.select_strategy(query)

        #6.检索相关文档
        context_docs = self.retrieve_and_merge(
            query, source_filter=source_filter, strategy=strategy
        )  # 传递 strategy

        #  7. 准备上下文
        if context_docs:
            context = "\n\n".join([doc.page_content for doc in context_docs])  # 使用换行符分隔文档
            logger.info(f"构建上下文完成，包含 {len(context_docs)} 个文档块")
            # logger.debug(f"上下文内容:\n{context[:500]}...") # Debug 日志可以打印部分上下文
        else:
            context = ""
            logger.info("未检索到相关文档，上下文为空")

        #   构造 Prompt，调用大语言模型生成答案

        # 构造提示
        # TODO generate阶段，放到了提示词里面，让大模型进行整合
        prompt_input = self.rag_prompt.format(
            context=context,
            history=history_context,
            question=query,
            phone=conf.CUSTOMER_SERVICE_PHONE
        )
        # logger.debug(f"最终生成的 Prompt:\n{prompt_input}") # Debug 日志

        try:
            answer = self.llm(prompt_input)
        except Exception as e:
            logger.error(f"调用 LLM 生成最终答案失败: {e}")
            answer = f"抱歉，处理您的专业咨询问题时出错。请联系人工客服：{conf.CUSTOMER_SERVICE_PHONE}"

        #   记录查询处理完成的日志
        processing_time = time.time() - start_time
        logger.info(f"查询处理完成 (耗时: {processing_time:.2f}s, 查询: '{query}')")
        return answer
# todo 4.测试代码
if __name__=="__main__":
    # 1.实例化向量数据库
    vector_store=VectorStore()

    # 2.创建大模型调用参数
    llm=StrategySelector().call_dashscope

    # 3.创建RAGSystem核心类的实例
    rag_system=RAGSystem(vector_store,llm)

    # 4. 测试生成答案:查询'AI学科的课程大纲内容有什么',过滤条件'ai'-->只检索ai相关文档
    # answer=rag_system.generate_answer('AI学科的课程大纲内容有什么',source_filter='ai')
    answer=rag_system.generate_answer('赞美吴吴大王的诗歌')

    # 5.打印模型生成的答案,实际部署时可改为:返回给前端或存储
    print(answer)
