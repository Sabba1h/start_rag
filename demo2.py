from LLM import OpenAIChat

# 使用相同的问题进行对照试验
question = "RAG的原理是什么？"

# 直接使用 LLM 回答问题，不进行知识检索
chat = OpenAIChat(model='gpt-3.5-turbo')
print("直接使用 LLM 的回答（无 RAG）：")
print(chat.chat(question, [], ""))  # 不提供任何上下文

# 为了对比，你可以运行 demo.py 来看使用 RAG 技术的回答
print("\n提示：运行 demo.py 可以看到使用 RAG 技术的回答效果") 