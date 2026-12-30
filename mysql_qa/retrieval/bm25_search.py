#用于BM25搜索，阈值>=0.85才会走Mysql系统

# retrieval/bm25_search.py
# 导入 BM25 算法
from rank_bm25 import BM25Okapi
# 导入数值计算库
import numpy as np

import os,sys
# # todo 0.路径相关
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
module_dir=os.path.dirname(current_dir)
sys.path.insert(0,module_dir)
# 3.获取项目根目录
project_root=os.path.dirname(module_dir)

# 4.将项目根目录加入到系统路径
sys.path.insert(0,project_root)

# 导入文本预处理
from utils.preprocess import preprocess_text
#导入Mysql数据库操作
from db.mysql_client import MYSQLClient
#导入 Redies缓存操作
from cache.redis_client import RedisClient
# 导入日志
from base import logger

# todo 1.定义BM25搜索类--》封装数据，模型初始化，相似度计算
class BM25Search:
    # todo 1.1初始化函数-->客户端实例,模型参数,加载数据
    def __init__(self,redis_client,mysql_client):
        # 1.日志实例
        self.logger=logger
        # 2.保存传入的Redis实例
        self.redis_client=redis_client
        # 3.保存传入的Mysql实例
        self.mysql_client=mysql_client
        # 4.初始化bm25模型
        self.bm25=None
        # 5初始化分词后的列表
        self.questions = None
        # 6.初始化原始问题列表
        self.original_questions = None
        # 7.加载问题数据并初始化模型
        self._load_data()       #小细节加_的函数为内置函数.__init__也是内置函数
                                #__abc为私有函数

    # todo 1.2数据加载方法->优先从Reids中加载,缓存未命中,就从Mysql中加载
    def _load_data(self):
        # 1定义Redis缓存键->区分原始问题 和 分词后问题的缓存
        original_key = "qa_original_questions"
        tokenized_key = "qa_tokenized_questions"

        # 2.从 Redis 获取原始问题-->缓存速度快.减少数据库访问
        self.original_questions = self.redis_client.get_data(original_key)

        # 3.从 Redis 获取分词问题
        tokenized_questions = self.redis_client.get_data(tokenized_key)

        # 4.判断原始问题是否在Redis缓存中,没有就在Mysql中加载并更新缓存
        if not self.original_questions or not tokenized_questions:
            # 4.1.从 MySQL 获取原始问题,格式为元组套件:((问题一),(问题二))
            self.original_questions = self.mysql_client.fetch_questions()
            # 4.2如果Mysql也没有问题数据,记录警告日志并返回
            if not self.original_questions:
                # 记录无问题警告
                self.logger.warning("未从Mysql加载到问题")
                return
            # 4.3读到数据,就对原始问题数据进行分词处理,转换为词语列表
            tokenized_questions=[preprocess_text(q[0]) for q in self.original_questions]
            # 4.4将原始问题转换为字符串(即去除元组嵌套)加载到Redis缓存中
            self.redis_client.set_data(original_key, [(q[0]) for q in self.original_questions])
            # 4.5存储分词问题到 Redis
            self.redis_client.set_data(tokenized_key, tokenized_questions)
        # 5.保存分词后的问题列表-->用于BM25模型初始化
        self.questions = tokenized_questions
        # 6.初始化 BM25 模型
        self.bm25 = BM25Okapi(self.questions)
        # 7.记录 INFO日志
        self.logger.info("BM25 模型初始化完成")
     # todo 1.3 softmax分数归一化方法-->将BM25分数转换为概率分布,便于阈值判断
    def _softmax(self, scores):
        # 对输入分数进行softmax归一化，输出综合为1的概率分布
        # 1.减去最大的分数，防止数值过大导致溢出
        exp_scores = np.exp(scores - np.max(scores))
        # 返回归一化分数
        return exp_scores / exp_scores.sum()

    # todo 1.4核心搜索方法:处理查询,计算相似度,返回匹配答案 或 提示无结果
    def search(self,query,threshold=0.85):
        '''
        根据输入查询 检索最相似的问题 并返回问题的答案
        :param query:   #问题
        :param threshold:   #相似度阈值，超过阈值即为匹配成功
        :return:    匹配成功(答案,False)  ,未匹配(None,True)     True:新查询,False:非新查询(命中缓存)
        '''
        # 1.检查查询有效性，非字符串类型就认为无效
        #instance(a,b)判断a是否为b类型
        if not query or not isinstance(query,str):
            self.logger.error("无效查询,查询为空或者不为字符串类型")
            return None,True
        # 2.走这里肯定是非空字符串,先检查Redis缓存-->命中问题就直接返回
        cached_answer=self.redis_client.get_answer(query)

        #3.如果Redis缓存有答案
        if cached_answer:
            # 返回缓存答案
            return cached_answer, False
        # 4.走这里即时Redis缓存没有答案,需要从Mysql中查询
        try:
            #对文本进行预处理       ->和问题库的文本预处理方式要一致即Redis缓存键
            query_tokens = preprocess_text(query)
            # 计算 查询 与 所有问题(数据库中)的BM25相似度
            scores = self.bm25.get_scores(query_tokens)
            # 计算 Softmax 分数
            softmax_scores = self._softmax(scores)
            # 获取最高分索引
            best_idx = softmax_scores.argmax()
            # 获取最高分
            best_score = softmax_scores[best_idx]
            # 检查是否超过阈值
            if best_score >= threshold:
                # 获取原始问题
                original_question = self.original_questions[best_idx]
                # 获取答案
                redis_result = self.redis_client.get_answer(original_question)
                # 获取答案
                if redis_result:
                    answer = redis_result
                    self.logger.info(f'从redis中获取到了问题的答案:{answer}')
                else:
                    answer = self.mysql_client.fetch_answer(original_question)
                    self.logger.info(f'从mysql中获取到了问题的答案:{answer}')
                if answer:
                    # 缓存到Redis中
                    self.redis_client.set_data(f"answer:{query}", answer)
                    # 记录搜索成功以及相似度
                    self.logger.info(f"搜索成功，Softmax 相似度: {best_score:.3f}")
                    # 返回答案和 False   False为非查询-->因为这个问题已经加载到Redis缓存中了
                    return answer, False
            # 记录无可靠答案,并返回最高相似度
            self.logger.info(f"未找到可靠答案，最高 Softmax 相似度: {best_score:.3f}")
            # 返回 None 和 True
            return None, True
        except Exception as e:
            # 记录搜索失败
            self.logger.error(f"搜索失败: {e}")
            # 返回 None 和 True
            return None, True

# todo 2.程序主入口
if __name__=="__main__":
    # 1.实例化Redis和Mysql客户端
    redis_client=RedisClient()
    mysql_client=MYSQLClient()
    # 2.创建BM25实例化对象
    bm25_search=BM25Search(redis_client,mysql_client)

    # 3.测试搜索功能
    result=bm25_search.search(query="你是谁")
    print(result)