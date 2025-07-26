from VectorBase import VectorStore
from utils import ReadFiles
from LLM import OpenAIChat
from Embeddings import OpenAIEmbedding

#由于当前是新建的demo，所以要先创建一个数据库
#获得data目录下的所有文件名并分割好向量
docs = ReadFiles('./data').get_content(max_token_len=600, cover_content=150)
vector = VectorStore(docs)
embedding = OpenAIEmbedding()#创建embedding对象模型
vector.get_vector(EmbeddingModel=embedding)
vector.persist(path='storage')#将向量和文档内容保存到storage目录下，这样下次使用就不需要重复建立了

#若当前已有数据库，则可以使用本方法进行直接加载
# vector.load_vector(path='./storage')

question = "RAG的原理是什么？"

content = vector.query(question, EmbeddingModel=embedding, k=1)[0]#即检索到的上下文信息
chat = OpenAIChat(model='gpt-3.5-turbo')
print(chat.chat(question, [], content))