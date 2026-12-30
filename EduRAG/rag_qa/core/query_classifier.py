#查询分类器
#该脚本用于:基于Bert模型实现查询分类器,将用户查询分为'通用知识'和'专业查询'两大类
#核心流程:加载预训练Bert模型-->数据预处理-->模型训练-->模型评估-->预测查询分类
#应用场景:再RAG系统中,可根据分类结果决定是否需要检索专业文档(例如:专业知识可检索文档,通用知识由模型回复即可)
import warnings
warnings.filterwarnings('ignore')


# todo 1.导包
import os,sys
current_dir=os.path.dirname(os.path.abspath(__file__))

rag_qa_path=os.path.dirname(current_dir)

project_root=os.path.dirname(rag_qa_path)

sys.path.insert(0,project_root)
#导包# 导入标准库
import json

# 导入 PyTorch
import torch
# 导入日志

from base.logger import logger
# 导入numpy
import numpy as np
# 导入 Transformers 库
from transformers import BertTokenizer, BertForSequenceClassification   #Bert分词器和序列分类模型

# Trainer:负责实际执行训练过程(用模型,数据和TrainingArguments的配置跑训练)-->相当于 训练任务的执行者,按照TrainingArguments(说明书)具体配置干活
from transformers import Trainer, TrainingArguments
# 导入train_test_split
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

# todo 2.定义一个QueryClassifier类:封装Ber分类查询的完整流程-->模型加载,训练,评估,预测
class QueryClassifier:
    # todo 2.1初始化方法:配置模型路径,加载分词器,选择设备,定义标签映射
    def __init__(self, model_path='../models/bert-query-classifier'):
        # 1.加载bert
        self.bert_path =os.path.join(rag_qa_path,'models','bert-base-chinese')
        # 2.模型训练以后保存的位置,即模型存储路径
        self.model_path = model_path
        # 3.加载 BERT 分词器
        self.tokenizer = BertTokenizer.from_pretrained(self.bert_path)
        # 4.初始化模型变量,通过load_model()加载或创建模型
        self.model = None
        # 5.确定设备（GPU 或 CPU）
        self.device = torch.device(
            "cuda" if torch.cuda.is_available() else "mps" if torch.mps.is_available() else "cpu")
        # 5.1 记录设备信息
        logger.info(f"使用设备: {self.device}")
        # 6.定义标签映射,将标签映射为模型输出的索引
        self.label_map = {"通用知识": 0, "专业咨询": 1}
        # 7.加载模型,初始化时自动调用,确保模型可用
        self.load_model()

    # todo 2.2加载模型方法-->从指定路径加载已训练模型,若模型不存在则初始化新模型
    def load_model(self):
        '''
        加载模型,优先从self.model_path中加载模型,不存在则初始化bert_base_chinese的新模型
        :return:
        '''
        # 1.检查模型路径是否存在
        if os.path.exists(self.model_path):
            # 1.1存在模型就加载预训练模型,后面的是模型存在的路径
            self.model = BertForSequenceClassification.from_pretrained(self.model_path)
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录加载成功的日志
            logger.info(f"加载模型: {self.model_path}")
        else:
            # 2.若模型不存在就初始化新模型
            self.model = BertForSequenceClassification.from_pretrained("../models/bert-base-chinese", num_labels=2)
            # 将模型移到指定设备
            self.model.to(self.device)
            # 记录初始化模型的日志
            logger.info("初始化新 BERT 模型")

    # todo 2.3保存模型-->将训练好的模型和分词器保存到本地
    def save_model(self):
        self.model.save_pretrained(self.model_path)
        self.tokenizer.save_pretrained(self.model_path)
        logger.info(f"模型保存至: {self.model_path}")

    # todo 2.4数据预处理方法-->将文本和标签转换成Bert模型所需要的输入格式
    def preprocess_data(self, texts, labels):
        '''
        对文本进行分词,截断,填充,将标签转换成:数字
        :param texts:   待处理的文本列表
        :param labels:  文本对应的标签列表
        :return:    #处理后的编码
        '''
        encodings=self.tokenizer(
            texts,
            padding=True,       #不足最大长度时填充
            truncation=True,    #超过最大长度时截断
            max_length=128,     #最大长度
            return_tensors='pt'  #返回的张量   #**让 Tokenizer 返回 PyTorch 张量，而不是普通 Python 列表。**
        )
        return encodings,[self.label_map[label] for label in labels]


    #即preprocess_data输出的(inputs_id,attention_mask)要和我们的数据集一样的格式，即封装成
    #我们的数据集一样的数据集格式也就是一个数据集对象，后面的dataloader要用到这个数据集对象
    # todo 2.5创建数据集方法:自定义Dataset类,封装 编码 和 标签
    def create_dataset(self, encodings, labels):
        # 1.定义内部的Dataset类.继承自torch.utils.data.Dataset
        class Dataset(torch.utils.data.Dataset):
            def __init__(self, encodings, labels):
                super().__init__()
                self.encodings = encodings  #文本编码,格式(inputs_id,attention_mask)
                self.labels = labels        #数字标签,格式[0,1,1,0...]

            # 2.根据索引返回单条数据（编码+标签 ）
            def __getitem__(self, idx):
                item = {key: val[idx] for key, val in self.encodings.items()}
                item["labels"] = torch.tensor(self.labels[idx])
                return item

            #3.返回数据集的数量
            def __len__(self):
                return len(self.labels)
        #4.返回实例化的dataset对象
        return Dataset(encodings, labels)

    # todo 2.6训练模型的方法-->加载数据集,预处理,配置训练参数并训练模型
    def train_model(self, data_file="../classfy_dataset_hybrid_5000.json"):
        '''
        训练Bert分类模型,区分查询分类为'通用知识'和'专业查询'
        :param data_file:   数据集文件路径
        :return:
        '''
        # 1 检查数据集文件是否存在
        if not os.path.exists(data_file):
            logger.error(f"数据集文件 {data_file} 不存在")
            raise FileNotFoundError(f"数据集文件 {data_file} 不存在")
        #2.加载数据集,从json文件中读取查询文本和对应标签
        with open(data_file, "r", encoding="utf-8") as f:
            data = [json.loads(value) for value in f.readlines()]

        # 3.提取文本和标签,分离查询文本和对应的分类标签
        texts = [item["query"] for item in data]
        labels = [item["label"] for item in data]

        # 4.数据划分,划分训练集和测试集,80%是训练,20%用于验证,固定随机种子
        train_texts, val_texts, train_labels, val_labels = train_test_split(
            texts, labels, test_size=0.2, random_state=42
        )

        # 5.预处理:将文本和标签转换成BERT模型所需要的输入格式-->调用自定义的preprocess_data()预处理数据的方法
        train_encodings, train_labels = self.preprocess_data(train_texts, train_labels)
        val_encodings, val_labels = self.preprocess_data(val_texts, val_labels)

        # 6.创建数据集对象,将编码 和 标签 封装成 PyTorch可识别的Dataset对象
        train_dataset = self.create_dataset(train_encodings, train_labels)
        print(f'train_dataset--》{train_dataset[0]}')
        val_dataset = self.create_dataset(val_encodings, val_labels)
        # 7.设置训练参数
        training_args = TrainingArguments(
            # 设置模型和检查点保存的目录路径
            output_dir="./bert_results",
            # 设置训练的总轮数为3轮
            num_train_epochs=3,
            # 设置每个设备（GPU/CPU）上的训练批次大小为8
            per_device_train_batch_size=8,
            # 设置每个设备（GPU/CPU）上的评估批次大小为8
            per_device_eval_batch_size=8,
            # 设置学习率预热步数为500步，训练初期学习率从0逐渐增加到设定值
            warmup_steps=500,
            # 设置权重衰减系数为0.01，用于防止过拟合
            weight_decay=0.01,
            # 设置日志文件保存的目录路径
            logging_dir="./bert_logs",
            # 设置每10个训练步骤记录一次日志
            logging_steps=10,
            # 设置评估策略为每个epoch结束后进行评估
            evaluation_strategy="epoch",
            # 设置模型保存策略为每个epoch结束后保存
            save_strategy="epoch",
            # 设置训练结束后加载最佳模型而非最后一个模型
            load_best_model_at_end=True,
            # 设置最多保存1个检查点文件，超出时自动删除旧的
            save_total_limit=1,
            # 设置用于判断最佳模型的指标为评估损失
            metric_for_best_model="eval_loss",
            # 禁用FP16混合精度训练，使用FP32精度
            fp16=False,
        )
        # 8.初始化 Trainer
        trainer = Trainer(
            # 传入要训练的模型实例
            model=self.model,
            # 传入上面定义的训练参数配置
            args=training_args,
            # 传入训练数据集
            train_dataset=train_dataset,
            # 传入验证数据集，用于训练过程中评估模型性能
            eval_dataset=val_dataset,
            # 传入计算评估指标的函数，用于在验证集上计算准确率等指标
            compute_metrics=self.compute_metrics        #自定义的评估指标,准确率
        )
        # 9.训练模型
        logger.info("开始训练 BERT 模型...")
        trainer.train()
        # 保存模型
        self.save_model()

        # 10.评估模型
        self.evaluate_model(val_texts, val_labels)



    #todo 2.7 计算评估指标方法
    def compute_metrics(self, eval_pred):
        '''
        计算分类任务的评估指标（准确率）
        :param eval_pred:   包含模型输出logits 和 真实标签的元素
        :return:    准确率字典
        '''
        # 1.模型输出的logits和 真实标签
        logits, labels = eval_pred
        # 2.取logits最大值对应的索引作为预测结果
        predictions = np.argmax(logits, axis=-1)
        # 3.计算准确率
        accuracy = (predictions == labels).mean()
        # 4.返回结果
        return {"accuracy": accuracy}
    # todo 2.8评估模型方法
    def evaluate_model(self, texts, labels):
        '''
        再给定文本 和 标签上 评估模型,输出分类报告 和 混淆矩阵
        :param texts:
        :param labels:
        :return:
        '''
        # 1.对文本进行编码,仅处理文本,因为标签已经转换为数字了
        encodings = self.tokenizer(
            texts,
            truncation=True,
            padding=True,
            max_length=128,
            return_tensors="pt"
        )
        # 2.创建评估数据集
        dataset = self.create_dataset(encodings, labels)

        # 3.使用Trainer进行预测
        trainer = Trainer(model=self.model)
        predictions = trainer.predict(dataset)

        # 4.解析预测结果,取logits最大值
        pred_labels = np.argmax(predictions.predictions, axis=-1)
        true_labels = labels  # 直接使用数字标签

        # 5.记录评估到日志
        logger.info("分类报告:")
        logger.info(classification_report(
            true_labels,
            pred_labels,
            target_names=["通用知识", "专业咨询"]
        ))

        # 6.展示预测标签和真实标签
        logger.info("混淆矩阵:")
        logger.info(confusion_matrix(true_labels, pred_labels))

    # todo 2.9预测类别方法 ->对单个查询文件进行分类预测
    def predict_category(self, query):
        '''
        对单个查询文件进行类别预测--通用知识 或者 专业咨询
        :param query:   待分类的文本
        :return:
        '''
        # 检查模型是否加载
        if self.model is None:
            # 模型未加载，记录错误
            logger.error("模型未训练或加载")
            # 默认返回通用知识
            return "通用知识"
        # 2.对查询进行编码
        encoding = self.tokenizer(
            query,
            padding=True,  # 不足最大长度时填充
            truncation=True,  # 超过最大长度时截断
            max_length=128,  # 最大长度
            return_tensors='pt'  # 返回的张量   #**让 Tokenizer 返回 PyTorch 张量，而不是普通 Python 列表。**
        )
        # 3.将编码移到指定设备
        encoding = {k: v.to(self.device) for k, v in encoding.items()}
        # 4.模型推理-->不计算梯度，进行预测
        with torch.no_grad():
            # 4.1 获取模型输出 -->包含(logits)
            outputs = self.model(**encoding)
            # 4.2获取预测结果 -->获取 logits最大值对应的索引作为预测结果
            prediction = torch.argmax(outputs.logits, dim=1).item()
        # 5.根据预测结果返回类别
        return "专业咨询" if prediction == 1 else "通用知识"


# todo 3.测试代码
if __name__=='__main__':
    # 1.实例化查询分类器
    query_classfy=QueryClassifier()

    # # 2.训练模型
    # data_file='../classify_data/model_generic_5000.json'
    # query_classfy.train_model(data_file)

    test_queries = [
        "AI学科的课程大纲是什么",
        "JAVA课程费用多少？",
        "5*9等于多少？",
        "AI培训有哪些老师？"
   ]
    for query in test_queries:
        category = query_classfy.predict_category(query)
        print(f"查询: {query} -> 分类: {category}")