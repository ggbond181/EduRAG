
# todo 0ww.导包
import warnings
warnings.filterwarnings('ignore')
import os,sys
# todo 0.1.配置项目路径 -->确保程序能正确导入其他目录的模块
# 1.获取当前根目录所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 3.将根目录添加到Python的模块搜索路径
sys.path.insert(0,current_dir)



# 导入 MySQL 系统组件，用于数据库操作和搜索
from mysql_qa.cache.redis_client import RedisClient
from mysql_qa.db.mysql_client import MYSQLClient
from mysql_qa.retrieval.bm25_search import BM25Search
# 导入 RAG 系统组件，用于知识库检索和答案生成
from rag_qa.core.vector_store import VectorStore
from rag_qa.core.rag_system import RAGSystem
# 导入配置和日志工具，用于系统配置和日志记录
from base.config import Config
from base.logger import logger
# 导入 OpenAI 客户端，用于调用 DashScope API
from openai import OpenAI
# 导入时间库，用于记录处理时间
import time

# todo 1.创建类
#该类的作用是:集成问答系统的核心功能(主类),把各种工具拼起来干活
#先查Mysql中的现成答案->靠谱就用-->不靠谱就在RAG中重新生成答案-->啥都没有就说:没找到
class IntegratedQASystem:
    #todo 1.1初始化方法-->创建系统需要的各种工具
    def __init__(self):
        # 1.初始化日志工具，用于记录系统运行信息
        self.logger = logger
        # 2.初始化配置对象，加载系统参数
        self.config = Config()
        #3.初始化 MySQL 客户端，用于数据库操作
        self.mysql_client = MYSQLClient()
        # 4.初始化 Redis 客户端，用于缓存管理
        self.redis_client = RedisClient()
        # 5.初始化 BM25 搜索模块，结合 MySQL 和 Redis
        self.bm25_search = BM25Search(self.redis_client, self.mysql_client)
        try:
            # 6.初始化 OpenAI 客户端，连接 DashScope API
            self.client = OpenAI(api_key=self.config.DASHSCOPE_API_KEY, base_url=self.config.DASHSCOPE_BASE_URL)
        except Exception as e:
            # 7.记录 OpenAI 初始化失败的错误日志
            self.logger.error(f"OpenAI 客户端初始化失败: {e}")
            # 8.抛出异常，终止初始化
            raise
        # 9.初始化向量存储，用于 RAG 系统的知识库管理
        self.vector_store = VectorStore()
        # 10.初始化 RAG 系统，传入向量存储和 DashScope API 调用函数
        self.rag_system = RAGSystem(self.vector_store, self.call_dashscope)

    # todo 1.2调用大语言模型的方法:给RAG系统用
    def call_dashscope(self,prompt):
        try:
            completion=self.client.chat.completions.create(
                model=self.config.LLM_MODEL,  # 使用配置中的语言模型
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},  # 系统提示
                    {"role": "user", "content": prompt},  # 用户输入的提示
                ]
            )
            return completion.choices[0].message.content if completion.choices else "错误：无效的 LLM 响应"
        except Exception as e:
            # 记录 API 调用失败的错误日志
            self.logger.error(f"LLM 调用失败: {e}")
            # 返回错误信息，便于调试
            return f"错误：LLM 调用失败 - {e}"

    # todo 1.3处理查询的核心方法-->用户问的问题从这开始
    def query(self,query,source_filter=None):
        '''
        处理用户的问题,按步骤来,先查Mysql+BM25,不行的话再RAG
        :param query:         用户问的问题
        :param source_filter: 来源过滤条件
        :return:              最终的答案
        '''
        # 1.定义查询方法,处理用户输入的查询
        start_time=time.time()      #记录开始时间
        #  # 记录查询信息到日志
        self.logger.info(f"处理查询: '{query}',来源过滤条件{source_filter or '不限'}")

        # 2.调用BM25查Mysql里的答案,返回两个内容:答案本身 和 是否需要RAG的标识.
        answer,need_rag=self.bm25_search.search(query,threshold=0.85)

        # 3.根据BM25处理结果判断
        if answer:
            #走这里,说明拿到了靠谱的答案
            self.logger.info(f'BM25找到了靠谱的答案:{answer[:50]}')     #输出答案太长,我们只显示前五十个字符
            # 计算处理时间
            processing_time = time.time() - start_time
            # 记录处理时间到日志
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 返回 MySQL 答案
            return answer
        elif need_rag:
            # 走这里,说明需要 RAG，记录回退信息到日志
            self.logger.info("无可靠 MySQL 答案，回退到 RAG")
            # 调用 RAG 系统生成答案，支持学科过滤
            answer=self.rag_system.generate_answer(query,source_filter=source_filter)
            # 记录 RAG 答案到日志
            self.logger.info(f"RAG 答案: {answer}")
            # 计算处理时间
            processing_time = time.time() - start_time
            # 记录处理时间到日志
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 返回 RAG 答案
            return answer
        else:
            # 如果无答案，记录信息到日志
            self.logger.info("未找到答案")
            # 计算处理时间
            processing_time = time.time() - start_time
            # 记录处理时间到日志
            self.logger.info(f"查询处理耗时 {processing_time:.2f}秒")
            # 返回默认答案
            return "未找到答案"

 # todo 2.主函数-->给用户用的交互式页面
def main():
    '''
    系统的入口,用户可以在这里输入问题:选:来源过滤,然后看答案
    :return: 无
    '''
    # 1.初始化集成QA系统
    qa_system = IntegratedQASystem()  # 初始化问答系统
    logger.info('系统初始化完毕')
    try:
        # 打印欢迎信息
        print("\n欢迎使用集成问答系统！")
        # 打印支持的学科类别
        print(f"支持的来源: {qa_system.config.VALID_SOURCES}")
        # 提示用户输入查询或退出
        print("输入查询进行问答，输入 'exit' 退出。")
        while True:
            # 获取用户输入的查询
            query = input("\n输入查询: ").strip()
            if query.lower() == "exit":
                # 如果用户输入 exit，记录退出日志
                logger.info("退出系统")
                # 打印退出信息
                print("再见！")
                # 退出循环
                break
            # 获取用户输入的学科过滤
            source_filter = input(
                f"输入来源过滤 ({'/'.join(qa_system.config.VALID_SOURCES)}) (按 Enter 跳过): ").strip()
            if source_filter and source_filter not in qa_system.config.VALID_SOURCES:
                # 如果学科过滤无效，记录警告日志
                logger.warning(f"无效来源 '{source_filter}'，忽略过滤")
                # 打印无效信息，忽略过滤
                print(f"无效来源 '{source_filter}'，继续无过滤。")
                source_filter = None
            # 执行查询，获取答案
            answer = qa_system.query(query, source_filter)
            # 打印答案
            print(f"\n答案: {answer}")
    except Exception as e:
        # 记录系统错误日志
        logger.error(f"系统错误: {e}")
        # 打印错误信息
        print(f"发生错误: {e}请联系管理员")
    finally:
        # 无论是否发生错误，关闭 MySQL 连接
        qa_system.mysql_client.close()
        logger.info('Mysql连接关闭,系统退出')

if __name__ == "__main__":
    # 如果脚本作为主程序运行，调用 main 函数
    main()