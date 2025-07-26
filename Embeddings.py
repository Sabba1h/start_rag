import os
from copy import copy
from typing import Dict, List, Optional, Tuple, Union
import numpy as np
from openai import OpenAI

from dotenv import load_dotenv, find_dotenv
_ = load_dotenv(find_dotenv())


#实现一个embedding的基类
class BaseEmbeddings:
    """
    基类，定义了embedding的接口
    两个主要方法就是get_embeddings和cosine_similarity
    """
    def __init__(self, path: str, is_api: bool = False)->None:
        self.path = path
        self.is_api = is_api
    
    #获取文本的向量表示
    def get_embeddings(self, text: str, model: str)->List[float]:
        """
        获取文本的embedding
        """
        #如果子类没有实现该方法，则抛出NotImplementedError
        raise NotImplementedError

    #计算两个向量的余弦相似度
    @classmethod
    def cosine_similarity(cls, vector1: List[float], vector2: List[float])->float:
        """
        计算两个向量的余弦相似度
        """
        #计算两个向量的点积
        dot_product = np.dot(vector1, vector2)
        #计算两个向量的模
        magnitude = np.linalg.norm(vector1) * np.linalg.norm(vector2)

        #若两个向量的模为0，则返回0
        if not magnitude :
            return 0
        #返回两个向量的余弦相似度
        return dot_product / magnitude

#编写一个OpenAI的embedding类，继承自BaseEmbeddings
class OpenAIEmbedding(BaseEmbeddings):
    """
    使用OpenAI的embedding模型
    """
    def __init__(self, path: str = '', is_api: bool = True)->None:
        super().__init__(path, is_api)
        if self.is_api:
            from openai import OpenAI
            #使用OpenAI的embedding模型
            self.client = OpenAI()
            #设置API_KEY
            self.client.api_key = os.getenv('OPENAI_API_KEY')
            #设置API_BASE_URL
            self.client.base_url = os.getenv('OPENAI_BASE_URL')

    #获取文本的embedding
    def get_embedding(self, text: str, model: str = 'text-embedding-3-large') -> List[float]:
        #如果使用API，则调用OpenAI的embedding模型
        if self.is_api:
            #将文本中的换行符替换为空格
            text = text.replace('\n', " ")
            #返回embedding
            return self.client.embeddings.create(input=[text], model=model).data[0].embedding
        else:
            #如果未使用API，则抛出NotImplementedError
            raise NotImplementedError
