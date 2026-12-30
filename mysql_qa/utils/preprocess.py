#用于文本预处理
# utils/preprocess.py
# 导入分词库
import jieba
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

# 导入日志
from base import logger


# todo 1.定义文本预处理函数
def preprocess_text(text):
    # 预处理文本
    logger.info("开始预处理文本")
    try:
        # 分词并转换为小写 lower是转成小写
        return jieba.lcut(text.lower())
    except AttributeError as e:
        # 记录预处理失败
        logger.error(f"文本预处理失败: {e}")
        # 返回空列表
        return []

# todo 2.程序主入口
if __name__=="__main__":
    result=preprocess_text('Python好学吗')
    print(result)