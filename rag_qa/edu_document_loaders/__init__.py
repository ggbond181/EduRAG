import sys
import os
sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
# # todo 0.路径相关
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
module_dir=os.path.dirname(current_dir)

# 3.获取项目根目录
project_root=os.path.dirname(module_dir)

# 4.将项目根目录加入到系统路径
sys.path.insert(0,project_root)
# 导入配置
from base.config import Config

# 添加配置中的路径到 sys.path
sys.path.append(Config().EDU_DOCUMENT_LOADERS_DIR)

# 条件导入各个文档加载器，允许在缺少依赖时继续运行
try:
    from .edu_docloader import *
except ImportError:
    pass

try:
    from .edu_pptloader import *
except ImportError:
    pass

try:
    from .edu_imgloader import *
except ImportError:
    pass

try:
    from .edu_pdfloader import *
except ImportError:
    pass
