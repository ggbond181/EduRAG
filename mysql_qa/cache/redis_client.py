#脚本用于Redis缓存技术，提升查询速度

# cache/redis_client.py
# 导入 Redis 客户端
import redis
# 导入 JSON 处理
import json
import os,sys


# # todo 0.路径相关
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
module_dir=os.path.dirname(current_dir)

# 3.获取项目根目录
project_root=os.path.dirname(module_dir)

# 4.将项目根目录加入到系统路径
sys.path.insert(0,project_root)

# 导入配置和日志
from base import Config, logger
# todo 1.定义RedisClient类，封装Redis连接，
class RedisClient:
    # todo 1.1 初始化方法，获取Redis连接
    def __init__(self):
        # 获取日志记录器
        self.logger = logger
        try:
            # 连接 Redis
            self.client = redis.StrictRedis(
                host=Config().REDIS_HOST,
                port=Config().REDIS_PORT,
                password=Config().REDIS_PASSWORD,
                db=Config().REDIS_DB,
                decode_responses=True       #自动将返回的字节数据转换为字符串
            )
            # 记录连接成功，获取
            self.logger.info("Redis 连接成功")
        except redis.RedisError as e:
            # 日志记录error
            self.logger.error(f"Redis 连接失败: {e}")
            raise   #声明，抛出异常

    # todo 1.2存储数据到Redis
    def set_data(self,key,value):
        try:
            #存储数据
            self.client.set(key,json.dumps(value,ensure_ascii=False))
            # 记录info日志
            self.logger.info("Redis数据存储成功")
        except redis.RedisError as e:
            # 记录存储失败
            self.logger.error(f"Redis 存储失败: {e}")

    #todo 1.3从Redis获取数据
    def get_data(self, key):
        # 从 Redis 获取数据
        try:
            # 获取数据
            data = self.client.get(key)
            # 返回解析后的 JSON 数据或 None
            return json.loads(data) if data else None
        except redis.RedisError as e:
            # 记录获取失败
            self.logger.error(f"Redis 获取失败: {e}")
            # 返回 None
            return None

    #todo 1.4查询答案：键格式固定为‘answer:{query}’
    def get_answer(self, query):
        # 获取查询的缓存答案
        try:
            # 从 Redis 获取答案
            answer = self.client.get(f"answer:{query}")
            if answer:
                # 记录获取成功
                self.logger.info(f"从 Redis 获取答案: {query}")
                # 返回答案
                return answer
            # 返回 None
            return None
        except redis.RedisError as e:
            # 记录查询失败
            self.logger.error(f"Redis 查询失败: {e}")
            # 返回 None
            return None

# todo 3测试代码
if __name__=="__main__":
    redcli = RedisClient()

    # print(redcli.client.keys('*'))
    key = "user:1"
    value = {"name": "Alice", "age": 25}
    redcli.set_data(key,value)
    print(redcli.client.keys('*'))
    result=redcli.get_answer('黑马程序员')
    print(result)