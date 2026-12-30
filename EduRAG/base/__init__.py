#导包
import os       #用于处理文件路径
import sys      #管理Python解释器的系统路径，确保自定义模块能够正确导入

# 1.获取当前文件所在目录的绝对路径。即当前脚本所在的文件夹
model_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取项目根目录
#将项目根目录加入系统路径中，确保跨目录导入自定义模块
project_root=os.path.dirname(model_dir)


# 3.将模块目录加入系统路径
#如果模块目录不在sys.path中，插入到列表首位，确保优先加载当前模块目录下的文件，避免重名模块冲突
if model_dir not in sys.path:
    sys.path.insert(0,model_dir)

# 4.将根目录加入系统路径
#如果项目根目录目录不在sys.path中，插入到列表首位，确保优先加载当前模块目录下的文件，避免重名模块冲突
if project_root not in sys.path:
    sys.path.insert(0,project_root)
# print(sys.path)
# 6.导入自定义模块
from config import Config
from logger import logger