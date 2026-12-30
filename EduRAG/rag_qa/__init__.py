

# todo 0ww.导包
import warnings
warnings.filterwarnings('ignore')
import os,sys
# todo 0.1.配置项目路径 -->确保程序能正确导入其他目录的模块
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
rag_qa_path=os.path.dirname(current_dir)

# 3.将rag_qa目录添加到Python的模块搜索路径
sys.path.insert(0,rag_qa_path)

# 4.具体的导包操作
from rag_qa.core.prompts import RAGPrompts         #RAG系统的提示语
from rag_qa.core.vector_store import VectorStore   #向量存储和检索
from rag_qa.core.rag_system import RAGSystem       #RAG系统的核心代码-->没有 历史记录 和 流式输出
# from rag_qa.core.new_rag_system import RAGSystem   #RAG系统的核心代码-->有 历史记录 和 流式输出

