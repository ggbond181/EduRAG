

# todo 0ww.导包
import warnings
warnings.filterwarnings('ignore')
import os,sys
# todo 0.1.配置项目路径 -->确保程序能正确导入其他目录的模块
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
mysql_qa_path=os.path.dirname(current_dir)

# 3.将rag_qa目录添加到Python的模块搜索路径
sys.path.insert(0,mysql_qa_path)

from mysql_qa.db.mysql_client import MYSQLClient         #MySQL客户端
from mysql_qa.cache.redis_client import RedisClient      #Redis客户端
from mysql_qa.retrieval.bm25_search import BM25Search    #BM25 -->相似度检索
