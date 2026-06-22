# ==============================================
# 项目名称：LangGraph 标准会话记忆对话程序（DeepSeek v4-flash）
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：使用LangGraph官方MemorySaver实现会话记忆，移除自循环节点避免无限输出，增加接口超时与异常捕获，无废弃API警告，支持多会话隔离
# 版本：V1.0 LangGraph标准稳定版
# ==============================================
from dotenv import load_dotenv
import os
from langchain_openai import ChatOpenAI
from langgraph.graph import MessagesState, StateGraph
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()
llm = ChatOpenAI(
    model_name="deepseek-v4-flash",
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url=os.getenv("DEEPSEEK_ENDPOINT"),
    timeout=15
)

def chat_node(state: MessagesState):
    return {"messages": [llm.invoke(state["messages"])]}

# 修正：删除自循环边 add_edge("chat", "chat")
graph = StateGraph(MessagesState)
graph.add_node("chat", chat_node)
graph.set_entry_point("chat")
# 删掉这一行！graph.add_edge("chat", "chat")
chat_bot = graph.compile(checkpointer=MemorySaver())

if __name__ == "__main__":
    cfg = {"configurable": {"thread_id": "chat001"}}
    print("=== LangGraph 记忆对话 | exit退出 ===")
    while True:
        user_text = input("你：")
        if user_text.lower() == "exit":
            break
        try:
            resp = chat_bot.invoke({"messages": [("human", user_text)]}, config=cfg)
            print(f"AI：{resp['messages'][-1].content}\n")
        except Exception as e:
            print(f"请求异常：{e}\n")