#用于Mysql的基本操作

#导入Mysql操作和数据处理依赖库
import pymysql              #用于构建Mysql的数据连接
import pandas as pd         #用于数据处理
import sys,os               #sys用于识别系统路径，os用于识别文件路径

# todo 1.路径配置
# 1.获取当前脚本所在的文件夹路径
current_dir=os.path.dirname(os.path.abspath(__file__))

# 2.获取当前目录的上一次目录
module_dir=os.path.dirname(current_dir)

# 3.获取项目根目录
project_root=os.path.dirname(module_dir)

# 4.将项目根目录加入到系统路径
sys.path.insert(0,project_root)

# 5.导入自定义模块
from base import Config,logger


# todo 2.定义Mysql客户端类，封装Mysql的操作逻辑
class MYSQLClient:
    # todo 2.1初始化方法--》定义数据库连接，创建游标，处理连接异常
    def __init__(self):
        # 1.将全局logger复制为类属性
        self.logger=logger
        try:
            # 2.建立数据库的连接
            self.connection=pymysql.connect(
                host=Config().MYSQL_HOST,       #Mysql主机地址
                user=Config().MYSQL_USER,       #用户名
                password=Config().MYSQL_PASSWORD,   #密码
                database=Config().MYSQL_DATABASE    #要操作的数据库名称
            )
            # 3.创建游标对象：用户执行sql语句
            self.cursor=self.connection.cursor()

            # 4.记录info日志-》确认mysql连接成功
            self.logger.info("Mysql连接成功")

        except pymysql.MySQLError as e:
            # 5.记录error日志，收集错误信息
            self.logger.error(f"MYSQL数据库连接失败：{e}")
            raise   #抛出异常，不屏蔽错误

    # todo 2.2创建数据表，若表不存在，就创建
    def create_table(self):
        # 1.定义创建表的sql语句
        create_table_query = '''
           CREATE TABLE IF NOT EXISTS jpkb (
               id INT AUTO_INCREMENT PRIMARY KEY,   #自增主键
               subject_name VARCHAR(20),            #学科名称
               question VARCHAR(1000),              #问题
               answer VARCHAR(1000))                #答案
           '''
        try:
            # 2.执行建表语句
            self.cursor.execute(create_table_query)
            # 3.提交事务--》确认表创建成功，Mysql默认事务需要手动提交，
            self.connection.commit()
            # 4.记录日志info信息
            self.logger.info("表创建成功")
        except pymysql.MySQLError as e:
            # 5.记录日志的error信息
            self.logger.error(f"Mysql数据库建表失败：{e}")
            raise

    # todo 2.3从csv文件中批量插入数据到jpkb表中
    def insert_data(self,csv_path):
        try:
            # 1.读取csv文件
            data = pd.read_csv(csv_path)
            for _, row in data.iterrows():
                #使用%s占位，避免SQL注入攻击
                insert_query = "INSERT INTO jpkb (subject_name, question, answer) VALUES (%s, %s, %s)"
                self.cursor.execute(insert_query, (row['学科名称'], row['问题'], row['答案']))
            # 提交Mysql事务
            self.connection.commit()
            #记录日志
            self.logger.info("数据插入成功")
        except Exception as e:
            #提示日志错误信息
            self.logger.error(f"数据插入失败: {e}")
            #事务回滚：把数据库连接恢复到事务开始前的状态 类似于检查点
            self.connection.rollback()
            raise
    # todo 2.4获取问题列表
    def fetch_questions(self):
        # 获取所有问题
        try:
            self.cursor.execute("SELECT question FROM jpkb ")
            #查询结果，fetchall是返回所有匹配数据
            result=self.cursor.fetchall()
            #记录日志
            self.logger.info("答案返回成功")
            return result
        except pymysql.MySQLError as e:
            # 记录答案获取失败
            self.logger.error(f"答案获取失败: {e}")
            # 返回 None
            return None

    # todo 2.5根据指定问题，获取答案
    def fetch_answer(self,question):
        try:
            #执行sql查询
            self.cursor.execute("select answer from jpkb where question=%s ",(question,))    #占位符方式
            # 2.获取查询信息
            result=self.cursor.fetchone()   #fetchone 获取单行数据
            # 2.3返回答案：有匹配的数据返回答案（取元组的第一个数据）
            return result[0] if result else None
        except pymysql.MySQLError as e:
            # 记录答案获取失败
            self.logger.error(f"答案获取失败: {e}")
            # 返回 None
            return None
    # todo 2.6 关闭数据库
    def close(self):
        # 关闭数据库连接
        try:
            # 关闭连接
            self.connection.close()
            # 记录关闭成功
            self.logger.info("MySQL 连接已关闭")
        except pymysql.MySQLError as e:
            # 记录关闭失败
            self.logger.error(f"关闭连接失败: {e}")
# todo 3测试代码
if __name__=="__main__":
    mysql_client=MYSQLClient()
    # 2.各种功能测试
    # mysql_client.create_table()

    # 3.插入数据
    # mysql_client.insert_data('../data/JP学科知识问答.csv')

    # 4.获取所有问题，返回问题列表
    # questions=mysql_client.fetch_questions()
    # print(questions)

    # 5.获取指定问题的答案

    result=mysql_client.fetch_answer('关联子查询的执行顺序是什么')
    print(result)

    #6.关闭数据库连接
    mysql_client.close()