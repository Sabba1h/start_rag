# RAG (Retrieval-Augmented Generation) Demo

这是一个使用 RAG 技术的演示项目，展示了如何将检索系统与大型语言模型结合，提高 AI 系统回答问题的准确性和可靠性。

## 项目结构

```
rag/
├── data/                      # 知识库文档目录
│   └── rag_introduction.md    # RAG 技术介绍文档
│
├── storage/                   # 向量数据存储目录
│   ├── document.json         # 文档内容映射
│   └── vectors.json         # 向量数据存储
│
├── demo.py                    # 主程序：使用 RAG 技术回答问题
├── demo2.py                   # 对照程序：直接使用 LLM 回答
├── Embeddings.py             # 文本向量化模块
├── LLM.py                    # 大语言模型接口
├── utils.py                  # 文件读取和分块工具
├── VectorBase.py             # 向量数据库实现
└── requirements.txt          # 项目依赖文件
```

## 功能特点

- 支持多种文档格式（.md、.txt、.pdf）
- 智能文本分块
- 向量化存储和检索
- 与 OpenAI API 集成
- 包含对照试验功能

## 安装和使用

1. 克隆项目：
```bash
git clone https://github.com/你的用户名/rag.git
cd rag
```

2. 安装依赖：
```bash
pip install -r requirements.txt
```

3. 配置环境变量：
创建 `.env` 文件并设置：
```
OPENAI_API_KEY=你的OpenAI API密钥
OPENAI_BASE_URL=https://api.openai.com/v1
```

4. 运行演示：
```bash
# 使用 RAG 技术回答问题
python demo.py

# 运行对照试验（直接使用 LLM）
python demo2.py
```

## 使用说明

1. 将知识库文档放入 `data/` 目录
2. 首次运行会自动创建向量数据库
3. 后续运行会直接使用已创建的向量数据库

## 注意事项

- 请确保 OpenAI API 密钥配置正确
- 建议使用虚拟环境运行项目
- 向量数据库文件会保存在 storage/ 目录 