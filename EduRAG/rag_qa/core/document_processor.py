#处理输入文档，分块并准备向量存储
import warnings
warnings.filterwarnings('ignore')

# core/document_processor.py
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

from langchain_community.document_loaders import TextLoader     #加载纯文本文件（.txt）用的工具
from langchain_community.document_loaders.markdown import UnstructuredMarkdownLoader    #加载(.md)文件的工具,保留标题
from langchain_text_splitters import MarkdownTextSplitter       #针对(.md)文档的文本分割器
from datetime import datetime       #用于记录文档加载/处理时间
from rag_qa.edu_text_spliter import ChineseRecursiveTextSplitter        #适配中文教育文本层级结构
from rag_qa.edu_text_spliter import AliTextSplitter                     #阿里中文优化(教育场景专用的文本分割器)
from rag_qa.edu_document_loaders import OCRPDFLoader, OCRDOCLoader, OCRPPTLoader, OCRIMGLoader  #教育场景专用的文档加载器(支持OCR)
from base.config import Config
from base.logger import logger

conf = Config()
# 定义支持的文件类型及其对应的加载器字典
document_loaders = {
    # 文本文件使用 TextLoader
    ".txt": TextLoader,

    # PDF 文件使用 OCRPDFLoader
    ".pdf": OCRPDFLoader,

    # Word 文件使用 OCRDOCLoader
    ".docx": OCRDOCLoader,

    # PPT 文件使用 OCRPPTLoader
    ".ppt": OCRPPTLoader,

    # PPTX 文件使用 OCRPPTLoader
    ".pptx": OCRPPTLoader,

    # JPG 文件使用 OCRIMGLoader
    ".jpg": OCRIMGLoader,

    # PNG 文件使用 OCRIMGLoader
    ".png": OCRIMGLoader,

    # Markdown 文件使用 UnstructuredMarkdownLoader
    ".md": UnstructuredMarkdownLoader
}
# todo 1.从指定目录加载所支持类型文件,并添加原数据并返回列表
def load_documents_from_directory(directory_path):
    '''
    从指定目录加载所支持类型的文件,为每个文件加载原数据
    :param directory_path:  #目标文件夹的绝对路径
    :return:        加载完成的文档列表,每个元素为LangChain Document元素,包含page_content 和  metadata
    '''
    # 1.初始化空列表,存储所有加载成功的文档
    documents=[]

    # 2.获取支持的文件扩展名集合
    supporten_documents=document_loaders.keys()

    # 3.从目录名提取学科类别 例如 'ai_data' -->提取 'ai'作为source字段
    source=os.path.basename(directory_path).replace('_data', '')

    # 4.递归遍历目标目录(os.walk()返回当前目录路径和子目录列表,文件列表)
    for root,_,files in os.walk(directory_path):
        # 5.遍历当前目录下的所有文件,逐一处理
        for file in files:
            #5.1构造文件的绝对路径 root+文件名
            file_path=os.path.join(root,file)
            # print(file_path)

            # 5.2获取文件扩展名并转换为小写
            file_extension=os.path.splitext(file)[1].lower()

            # 5.3若文件类型在支持列表中
            if file_extension in supporten_documents:
                try:
                    # 5.3.1根据文件扩展名获取加载器
                    loader_class=document_loaders[file_extension]

                    # 5.3.2实例化加载器
                    if file_extension == ".txt":
                        #只有 txt文件强制使用utf-8编码
                        loader = loader_class(file_path, encoding="utf-8")
                    else:
                        loader = loader_class(file_path)
                    # 5.3.3调用加载器的load方法,加载文件内容-->返回文件列表,单个文件可能拆分成多个document
                    loaded_docs=loader.load()
                    # 5.3.4 给每个加载的文档添加元数据，便于后续RAG检索时过滤/溯源
                    for doc in loaded_docs:
                        # 为文档添加学科类别元数据
                        doc.metadata["source"] = source
                        # 为文档添加文件路径元数据
                        doc.metadata["file_path"] = file_path
                        # 为文档添加当前时间戳元数据
                        doc.metadata["timestamp"] = datetime.now().isoformat()
                    # 将加载的文档添加到总列表中
                    documents.extend(loaded_docs)
                    # 记录成功加载文件的日志
                    logger.info(f"成功加载文件: {file_path}")
                    # 捕获加载过程中可能出现的异常
                except Exception as e:
                    # 记录加载失败的日志，包含错误信息
                    logger.error(f"加载文件 {file_path} 失败: {str(e)}")
            # 如果文件类型不在支持列表中
            else:
                # 记录警告日志，提示不支持的文件类型
                logger.warning(f"不支持的文件类型: {file_path}")

    return documents

# todo 3.文档处理核心函数--》加载文档后进行分层切分（父块+子块）
def process_documents(directory_path, parent_chunk_size=conf.PARENT_CHUNK_SIZE,
                     child_chunk_size=conf.CHILD_CHUNK_SIZE,
                     chunk_overlap=conf.CHUNK_OVERLAP):
    '''
        加载文档进行分层切分,先切成大粒度父块,在切成小粒度子块,子块关联父块元数据
    :param directory_path:  文档目录路径
    :param parent_chunk_size:   父块切分长度
    :param child_chunk_size:    子块切分长度
    :param chunk_overlap:       子块重叠度,确保上下文关联
    :return:    child_chunks,:切分后的子块列表
    '''
    # 1.调用加载函数,从指定目录加载所有文档
    documents = load_documents_from_directory(directory_path)
    # 记录加载的文档总数日志
    logger.info(f"加载的文档数量: {len(documents)}")

    # 2.初始化父块和子块分词器（通用）
    parent_splitter = ChineseRecursiveTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    child_splitter = ChineseRecursiveTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)
    # 初始化 Markdown 专用分词器
    markdown_parent_splitter = MarkdownTextSplitter(chunk_size=parent_chunk_size, chunk_overlap=chunk_overlap)
    markdown_child_splitter = MarkdownTextSplitter(chunk_size=child_chunk_size, chunk_overlap=chunk_overlap)

    # 3.初始化子块列表,用于存储最终的切块效果
    child_chunks = []
    # 4.遍历每个原始文档，带上索引 i,用于生成唯一的id
    for i, doc in enumerate(documents):
        # print(doc)
        # 4.1获取文件扩展名,用于判断是否为md文件选择不同的切分器
        file_extension=os.path.splitext(doc.metadata.get('file_path',''))[1].lower()        #按照.切割

        #判断是否为md文件
        is_markdown = (file_extension == ".md")
        # 4.2根据文件类型选择切分器
        #父类切分器
        parent_splitter_to_use = markdown_parent_splitter if is_markdown else parent_splitter
        #子类切分器
        child_splitter_to_use = markdown_child_splitter if is_markdown else child_splitter
        logger.info(f"处理文档: {doc.metadata['file_path']}, 使用切分器: {'Markdown' if is_markdown else 'ChineseRecursive'}")

        # 4.3使用父块分词器将文档切分为父块 ->大粒度
        parent_docs = parent_splitter_to_use.split_documents([doc])     #传入列表格式,split_documents()函数要的是可迭代对象
        # 5遍历每个父块，带上索引 j
        for j, parent_doc in enumerate(parent_docs):
            # 5.1为父块生成唯一 ID，格式为 "doc_i_parent_j"
            parent_id = f"doc_{i}_parent_{j}"
            # 5.2将父块 ID 添加到元数据
            parent_doc.metadata["parent_id"] = parent_id
            # 5.3将父块内容存储到元数据
            parent_doc.metadata["parent_content"] = parent_doc.page_content

            # 5.4使用子块分词器将父块切分为子块
            sub_chunks = child_splitter_to_use.split_documents([parent_doc])
            # 6.遍历每个子块，带上索引 k
            for k, sub_chunk in enumerate(sub_chunks):
                # 为子块添加父块 ID 到元数据
                sub_chunk.metadata["parent_id"] = parent_id

                # 为子块添加父块内容到元数据
                sub_chunk.metadata["parent_content"] = parent_doc.page_content
                # 为子块生成唯一 ID，格式为 "parent_id_child_k"
                sub_chunk.metadata["id"] = f"{parent_id}_child_{k}"
                # 将子块添加到子块列表中
                child_chunks.append(sub_chunk)

    # 记录子块总数日志
    logger.info(f"子块数量: {len(child_chunks)}")
    # 返回所有子块列表
    return child_chunks

# todo n测试代码
if __name__=="__main__":
    # 1.定义测试目标目录
    directory_path='../data/ai_data'

    # 2.调用核心加载函数
    # documents=load_documents_from_directory(directory_path)
    #
    # print(len(documents))

    result=process_documents(directory_path)
    print(result)