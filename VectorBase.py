import os
from typing import Dict, List, Optional, Tuple, Union
import json
from Embeddings import BaseEmbeddings, OpenAIEmbedding
import numpy as np
from tqdm import tqdm

"""
我们要在这里实现一个向量数据库
"""

#向量数据库的功能主要有：
#1. persist: 将向量数据持久化保存到本地
#2. load_vector: 从本地加载向量数据库
#3. get_vector: 获取文档的向量表示
#4. query:根据问题去检索相关的文档片段
class VectorStore:
    def __init__(self, document: List[str] = [''])->None:
        self.document = document
    
    def get_similarity(self, vector1: List[float], vector2: List[float]) -> float:
        #计算两个向量之间的余弦相似度
        return BaseEmbeddings.cosine_similarity(vector1, vector2)
    
    def get_vector(self, EmbeddingModel: BaseEmbeddings) -> List[List[float]]:
        # 获取文档的对应向量表示
        self.vectors = []  # 初始化一个空列表，用于存储所有文档的向量
        for doc in tqdm(self.document, desc="Calculating embeddings"):  # 遍历self.document中的每个文档，tqdm用于显示进度条
            self.vectors.append(EmbeddingModel.get_embedding(doc))  # 调用EmbeddingModel的get_embedding方法获取当前文档的向量，并添加到self.vectors列表中
        return self.vectors  # 返回所有文档的向量列表
    
    
    def load_vector(self, path: str = 'storage') -> None:
        # 从本地加载向量数据和文档数据
        with open(f"{path}/vectors.json", 'r', encoding='utf-8') as f:  # 打开指定路径下的vectors.json文件，读取向量数据
            self.vectors = json.load(f)  # 使用json.load将文件内容反序列化为Python对象，并赋值给self.vectors
        with open(f"{path}/document.json", 'r', encoding='utf-8') as f:  # 打开指定路径下的document.json文件，读取文档数据
            self.document = json.load(f)  # 使用json.load将文件内容反序列化为Python对象，并赋值给self.document

    def query(self, query: str, EmbeddingModel: BaseEmbeddings, k: int = 1)->List[str]:
        #先将用户提出的问题向量化
        #然后在数据库中检索相关文档片段并返回结果
        #k代表返回的文档片段数量（最相关的前k个）
        query_vector = EmbeddingModel.get_embedding(query)#问题向量化  
        #计算问题向量与数据库中所有向量的相似度，并将相似度结果进行排序，存储在数组中
        #np.array将列表转换为numpy数组，方便后续取用
        result = np.array([self.get_similarity(query_vector, vector) for vector in self.vectors])
        #即返回相似度最高的k个数据库向量
        #[-k:]代表取后k个元素，即返回相似度最高的k个数据库向量
        #[::-1]表示倒序，即确保余弦相似度从大到小排序
        #np.array(self.document)[...]：用这些索引从文档列表中取出对应的向量文档片段。
        #tolist()将numpy数组转换为列表,方便后续处理
        return np.array(self.document)[result.argsort()[-k:]][::-1].tolist()
    
    def persist(self, path: str = 'storage'):
        #实现数据库的持久化保存，这样下次可以直接从本地加载
        #无需多次重复计算向量
        #如果路径不存在，则创建路径
        if not os.path.exists(path):
            os.makedirs(path)
        #将文档数据和向量数据保存到本地
        with open(f"{path}/document.json", 'w', encoding='utf-8') as f:
            json.dump(self.document, f, ensure_ascii=False)
        if self.vectors:#如果向量数据不为空，则保存到本地
            with open(f"{path}/vectors.json", 'w', encoding='utf-8') as f:
                json.dump(self.vectors, f)