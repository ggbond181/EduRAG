#自定义的 日志工具类

#导包
import logging
import os
from config import Config


# todo 1.计算日志文件的最终保存路径
# 1.获取当前脚本的文件的绝对路径
module_path=os.path.abspath(__file__)

# 2.获取当前脚本所在目录的路径
base_path=os.path.dirname(module_path)

# 3.获取当前脚本所在目录的父目录路径
current_path=os.path.dirname(base_path)

# 4.拼接日志文件的完整路径 :上级目录+logs+app.log文件
log_file=os.path.join(current_path,Config().LOG_FILE)


# todo 2.封装日志配置函数 -->可重复使用的双输出日志
def set_logger(log_file=log_file):
    """
    创建并返回一个日志记录器,支持同时输出到控制台和文件中
    :param name:    日志记录器的名称
    :param log_file:    #日志文件的保存路径
    :return:    日志记录器
    """
    # 1.确保日志路径存在
    #参数1:获取日志的所在目录
    #参数2:如果目录存在,不报错,目录不存在.就创建
    os.makedirs(os.path.dirname(log_file),exist_ok=True)
    # 2.创建日志记录器对象
    logger = logging.getLogger('EduRAG')
    logger.setLevel(level=logging.INFO)  # 记录器收INFO,处理器筛选

    # 判断核心:要判断处理器是否存在,避免多次调用函数导致重复添加
    if not logger.handlers:

        # 3.创建控制台处理器
        console_handle=logging.StreamHandler()
        console_handle.setLevel(level=logging.INFO)

        # 4.创建文件处理器
        file_handle=logging.FileHandler(log_file,encoding='utf-8')
        file_handle.setLevel(level=logging.INFO)

        # 5.创建日志输出格式            #时间戳    日志器名称       日志等级名称  日志内容
        format=logging.Formatter('%(asctime)s -%(name)s -  %(levelname)s -%(message)s')

        # 6.给两个处理器绑定输出格式
        console_handle.setFormatter(format)
        file_handle.setFormatter(format)
    # 7.添加处理器到日志记录器中,
        logger.addHandler(console_handle)
        logger.addHandler(file_handle)

    # 8.返回日志记录器
    return logger


logger=set_logger()
