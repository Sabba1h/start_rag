import os
from typing import Dict, List, Optional, Tuple, Union

import PyPDF2
import markdown
import json
from tqdm import tqdm
import tiktoken
from bs4 import BeautifulSoup
import re

#使用tiktoken分词器进行分词
enc = tiktoken.get_encoding("cl100k_base")

#读取文件的工具类
class ReadFiles:
    def __init__(self, file_path: str)->None:
        self._path = file_path
        self.file_list= self.get_files()

    def get_files(self):
        file_list = []
        for file_path, dirnames, filenames in os.walk(self._path):
            #os.walk会遍历目录下的所有文件和子目录
            #file_path是当前遍历的文件或目录的绝对路径
            #dirnames是当前遍历的文件或目录的子目录列表
            #filenames是当前遍历的文件或目录的文件列表
            for filename in filenames:
               #通过后缀名判断文件类型是不是可处理范围
                if filename.endswith('.md'):
                   #若可处理范围内，则将文件路径添加到file_list中
                   file_list.append(os.path.join(file_path, filename))
                elif filename.endswith('.txt'):
                    file_list.append(os.path.join(file_path, filename))
                elif filename.endswith('.pdf'):
                    file_list.append(os.path.join(file_path, filename))
        return file_list#返回所有可处理文件的列表

    def get_content(self, max_token_len: int = 600, cover_content: int = 150):
        #遍历所有文件，并读取文件内容
        content_list = []
        for file in self.file_list:
            #读取文件内容
            content = self.read_file_content(file)
            #将文件内容分块
            chunk_content = self.get_chunk(
                content, max_token_len = max_token_len, cover_content = cover_content
            )
            content_list.extend(chunk_content)
        #返回所有文件内容分块后的列表
        return content_list


    #根据文件扩展名，读取文件内容
    @classmethod
    def read_file_content(cls,file_path: str):
        #根据文件扩展名，读取文件内容
        if file_path.endswith('.pdf'):
            return cls._read_pdf(file_path)
        elif file_path.endswith('.md'):
            return cls._read_md(file_path)
        elif file_path.endswith('.txt'):
            return cls._read_txt(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path}")

    #文档读取好后，要进行分词
    @classmethod
    #max_token_len: 每个chunk的最大token数
    #cover_content: 相邻chunk的重合长度
    def get_chunk(cls,text: str, max_token_len: int = 600, cover_content: int = 150):
        #chunk_text: 存储分好的一个个chunk块
        chunk_text = []

        #curr_len: 当前chunk块内的token数量（使用tiktoken分词器计算），确保不超过max_token_len
        #curr_chunk: 当前chunk块内的文本内容
        #curr_chunk_len: 当前chunk块内的行数
        curr_len = 0
        curr_chunk = ''
        curr_chunk_len = 0

        #将文本按行分割，当然也可以按AST标准分割，
        # 也就是说这里是选择切分方式的地方
        lines = text.split('\n')

        #遍历切割后的每一行
        for line in lines:
            #去掉空格
            line = line.replace(' ','')
            #使用tiktoken分词器，计算当前行长度
            line_len = len(enc.encode(line))

            #即单单一行就超过了max_token_len（块内最大token数），则发出警告
            if line_len > max_token_len:
                print('Warning line_len = ', line_len)
            #如果当前行放入chunk内不会导致超出块大小，则将当前行加入chunk
            if curr_len + line_len <= max_token_len:
                curr_chunk += line + '\n'
                curr_len += line_len
                curr_chunk_len += 1
            else:
                #若本块已经不能再塞入新的行，则将本块添加到chunk_text中
                chunk_text.append(curr_chunk)
                #取当前块内的最后cover_content个字符，与当前行拼接，形成新的chunk
                #因为当前已经塞不下了，所以得把cover_content个字符和line组合在一起放入新的块
                curr_chunk = curr_chunk[-cover_content:] + line
                #因此新的块内长度为cover_content + 当前行长度
                curr_len = line_len + cover_content
        
        #如果最后的这块内还有内容，则将当前块添加到chunk_text中
        if curr_chunk:
            chunk_text.append(curr_chunk)
        return chunk_text

    @classmethod
    def _read_pdf(cls, file_path: str):
        #读取pdf文件
        with open(file_path, 'rb') as file:
            reader = PyPDF2.PdfReader(file)
            text = ""#存储pdf文件内容
            for page_num in range(len(reader.pages)):#遍历pdf文件的每一页
                text += reader.pages[page_num].extract_text()#提取每页的文本内容
                text += "\n"#在每页文本之间添加换行符，以区分不同的页
            return text
    
    @classmethod
    def _read_md(cls, file_path: str):
        #读取md文件
        with open(file_path, 'r', encoding='utf-8') as file:
            md_text = file.read()
            html_text = markdown.markdown(md_text)
            #使用BeautifulSoup解析html文本
            soup = BeautifulSoup(html_text, 'html.parser')#使用BeautifulSoup解析html文本
            plain_text = soup.get_text()#提取纯文本内容
            #使用正则表达式去除网址
            text = re.sub(r'http\S+', '', plain_text)
            return text
        
    @classmethod
    def _read_txt(cls, file_path: str):
        #读取txt文件
        with open(file_path, 'r', encoding='utf-8') as file:
            return file.read()