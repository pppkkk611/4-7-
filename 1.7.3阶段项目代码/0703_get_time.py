# ==============================================
# 项目名称：原生OpenAI工具调用Agent（获取当前时间）
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：不使用LangChain，原生实现自定义工具，两种工具定义方式：装饰器工具、结构化工具
# 版本：V1.0 无LangChain纯净版
# ==============================================
import os
import json
from datetime import datetime
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url=os.getenv("DEEPSEEK_ENDPOINT")
)

def tool(func):
    """模拟langchain @tool装饰器，自动生成工具描述与schema"""
    func.tool_name = func.__name__
    func.tool_desc = func.__doc__.strip()
    return func

@tool
def get_current_time() -> str:
    """
    获取当前本地系统日期与时间
    适用场景：用户询问现在几点、当前日期、此刻时间时调用
    返回格式：年-月-日 时:分:秒
    """
    print("✅ 装饰器工具 get_current_time 已执行")
    now = datetime.now()
    return now.strftime("%Y-%m-%d %H:%M:%S")

class StructuredTimeTool:
    name = "get_current_time_struct"
    description = "获取当前系统时间，返回标准格式化时间字符串"

    @staticmethod
    def run() -> str:
        now = datetime.now()
        return now.strftime("%Y-%m-%d %H:%M:%S")

tool_map = {
    get_current_time.tool_name: get_current_time,
    StructuredTimeTool.name: StructuredTimeTool.run
}

tools_schema = [
    {
        "type": "function",
        "function": {
            "name": get_current_time.tool_name,
            "description": get_current_time.tool_desc,
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    },
    {
        "type": "function",
        "function": {
            "name": StructuredTimeTool.name,
            "description": StructuredTimeTool.description,
            "parameters": {"type": "object", "properties": {}, "required": []}
        }
    }
]

def agent_run(user_query: str):
    messages = [
        {"role": "system", "content": "你是时间助手，需要查询时间时调用提供的时间工具，禁止编造时间"},
        {"role": "user", "content": user_query}
    ]

    resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=messages,
        tools=tools_schema,
        tool_choice="auto"
    )
    msg = resp.choices[0].message


    if not msg.tool_calls:
        return msg.content

    for call in msg.tool_calls:
        tool_name = call.function.name
        tool_func = tool_map[tool_name]
        tool_result = tool_func()

        messages.append(msg)
        messages.append({
            "role": "tool",
            "tool_call_id": call.id,
            "name": tool_name,
            "content": tool_result
        })

    final_resp = client.chat.completions.create(
        model="deepseek-v4-flash",
        messages=messages
    )
    return final_resp.choices[0].message.content


if __name__ == "__main__":
    print("===== 原生工具调用时间Agent启动 =====")
    print("提问示例：现在几点、今天日期，输入exit退出\n")
    while True:
        user_input = input("请输入问题：")
        if user_input.strip().lower() == "exit":
            print("程序结束")
            break
        ans = agent_run(user_input)
        print(f"\nAI回答：{ans}\n")