#加了历史对话和流式输出,融合了Mysql的RAG系统,再old_main基础上加入了历史对话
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

from mysql_qa import RedisClient,MYSQLClient,BM25Search
# 导入 RAG 系统组件，用于知识库检索和答案生成

from rag_qa import VectorStore,RAGSystem
# 导入配置和日志工具，用于系统配置和日志记录
from base.config import Config
from base.logger import logger
# 导入 OpenAI 客户端，用于调用 DashScope API
from openai import OpenAI
# 导入时间库，用于记录处理时间
import time
import pymysql      #这个库是Python操作MySQL的库,用于数据库操作的异常捕获,增删改查
import uuid         #用于生成会话唯一ID,表示:用户ID

# todo 2.创建类
#该类的作用是:集成问答系统的核心功能(主类),把各种工具拼起来干活
#先查Mysql中的现成答案->靠谱就用-->不靠谱就在RAG中重新生成答案-->啥都没有就说:没找到
class IntegratedQASystem:
    # todo 2.1初始化方法-->创建系统需要的各种工具
    def __init__(self):
        # 1.初始化日志工具，用于记录系统运行信息
        self.logger = logger
        # 2.初始化配置对象，加载系统参数
        self.config = Config()
        # 3.初始化 MySQL 客户端，用于数据库操作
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
        # 优化1
        # 11初始化会话历史表:在Mysql中创建存储记录的表
        self.init_conversation_table()

    # todo 2.2(优化2)初始化对话历史表的方法:在Mysql中创建存储记录的表
    def init_conversation_table(self):
        """
        初始化Mysql中的conversation表,用于存储对话历史
        :return:
        """
        try:
            # 创建 conversations 表，包含会话 ID、问题、答案和时间戳
            self.mysql_client.cursor.execute("""
               CREATE TABLE IF NOT EXISTS conversations (
                   id INT AUTO_INCREMENT PRIMARY KEY,   #主键ID
                   session_id VARCHAR(36) NOT NULL,     #会话ID
                   question TEXT NOT NULL,              #问题
                   answer TEXT NOT NULL,                #答案
                   timestamp DATETIME NOT NULL,         #时间戳
                   INDEX idx_session_id (session_id)    #创建索引列,目的:提高查询效率
               )
           """)
            # 提交数据库事务
            self.mysql_client.connection.commit()
            # 记录表初始化成功的日志
            self.logger.info("对话历史表初始化成功")
        except pymysql.MySQLError as e:
            # 记录表初始化失败的错误日志
            self.logger.error(f"初始化对话历史表失败: {e}")
            # 抛出异常，终止初始化
            raise


    # todo 2.3(优化3)调用大语言模型的方法:给RAG系统用-->启用流式输出
    def call_dashscope(self, prompt):
        '''
        调用 DashScope API生成答案 -->流式输出
        :param prompt:      提示词,包含用户问题和上下文
        :return:            流式输出大模型答案
        '''
        try:
            # 1.发送聊天请求,开启流式输出,设置超时时间
            completion = self.client.chat.completions.create(
                model=self.config.LLM_MODEL,  # 使用配置中的语言模型
                messages=[
                    {"role": "system", "content": "你是一个有用的助手。"},  # 系统提示
                    {"role": "user", "content": prompt},  # 用户输入的提示
                ],
                timeout=30,     #设置30秒超市
                stream=True     #启用流式输出
            )
            # 2.流式遍历每个chunk
            for chunk in completion:
                if chunk.choices and chunk.choices[0].delta.content:
                    #获取当前的chunk的文本内容
                    content=completion.choices[0].delta.content
                    yield content
        except Exception as e:
            # 记录 API 调用失败的错误日志
            self.logger.error(f"LLM 调用失败: {e}")
            # 返回错误信息，便于调试
            return f"错误：LLM 调用失败 - {e}"

    # todo 2.4(优化4) 获取最近对话历史的内部方法:从Mysql中查询指定会话(ID)的最近5论对话
    def _fetch_recent_history(self, session_id: str) -> list:
        '''
        获取最近5轮对话历史
        :param session_id:  会话唯一标识
        :return:    列表,包含字典形式的对话记录
        '''
        try:
            # 1.执行 SQL 查询，获取最近 5 轮对话
            self.mysql_client.cursor.execute("""
              SELECT question, answer
              FROM conversations
              WHERE session_id = %s
              ORDER BY timestamp DESC
              LIMIT %s
              """, (session_id, 5))
            # 2.将查询结果转换为字典列表
            history = [{"question": row[0], "answer": row[1]} for row in self.mysql_client.cursor.fetchall()]
            # 3.反转结果，按时间正序返回
            return history[::-1]
        except pymysql.MySQLError as e:
            # 4.记录查询失败的错误日志
            self.logger.error(f"获取对话历史失败: {e}")
            # 5.返回空列表
            return []

    # todo 2.5(优化5)获取会话历史的方法:对外提供获取指定会话历史的接口
    def get_session_history(self, session_id):
        """从MySQL获取会话历史"""
        # 调用内部方法 _fetch_recent_history 获取对话历史
        return self._fetch_recent_history(session_id)

    # todo 2.6(优化6)更新会话历史的方法:将新对话记录存进Mysql,并保存最近五轮
    def update_session_history(self, session_id, question, answer):
        '''
        更新会话历史到MySQL，保留最近5轮对话
        :param session_id:  会话唯一ID
        :param question:    问题
        :param answer:      答案
        :return:            
        '''
        try:
            # 1.插入新的对话记录,将问题,答案,时间存入数据库
            self.mysql_client.cursor.execute("""
                  INSERT INTO conversations (session_id, question, answer, timestamp)
                  VALUES (%s, %s, %s, NOW())
              """, (session_id, question, answer))
            # 2.获取更新后的对话历史
            history = self._fetch_recent_history(session_id)
            # 3.删除超出 5 轮的旧记录
            self.mysql_client.cursor.execute("""
                  DELETE FROM conversations
                  WHERE session_id = %s AND id NOT IN (
                      SELECT id FROM (
                          SELECT id
                          FROM conversations
                          WHERE session_id = %s
                          ORDER BY timestamp DESC
                          LIMIT %s
                      ) AS sub
                  )
              """, (session_id, session_id, 5))
            # 4.提交事务
            self.mysql_client.connection.commit()
            # 5.记录更新成功的日志
            self.logger.info(f"会话 {session_id} 历史更新成功")
            # 6.返回更新后的历史
            return history
        except pymysql.MySQLError as e:
            # 7.记录数据库操作失败的错误日志
            self.logger.error(f"更新会话历史失败: {e}")
            # 8.回滚事务
            self.mysql_client.connection.rollback()
            # 9.抛出异常
            raise
        except Exception as e:
            # 10.记录意外错误的日志
            self.logger.error(f"更新会话历史意外错误: {e}")
            # 11.回滚事务
            self.mysql_client.connection.rollback()
            # 12.抛出异常
            raise

    # todo 2.7(优化7)清除会话历史:删除指定会话的所有记录
    def clear_session_history(self, session_id):
        '''
        删除指定历史会话记录
        :param session_id:      会话唯一表示
        :return:                True-清除成功, False-清除失败
        '''

        try:
            # 删除指定 session_id 的所有对话记录
            self.mysql_client.cursor.execute("""
                   DELETE FROM conversations
                   WHERE session_id = %s
               """, (session_id,))
            # 提交事务
            self.mysql_client.connection.commit()
            # 记录清除成功的日志
            self.logger.info(f"会话 {session_id} 历史已清除")
            # 返回 True 表示成功
            return True
        except pymysql.MySQLError as e:
            # 记录清除失败的错误日志
            self.logger.error(f"清除会话历史失败: {e}")
            # 回滚事务
            self.mysql_client.connection.rollback()
            # 返回 False 表示失败
            return False

    # todo 2.8(优化8)处理查询的核心方法-->用户问的问题从这开始
    def query(self,quety,source_filter,session_id=None):
        pass


