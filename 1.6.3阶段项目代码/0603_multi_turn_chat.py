# ==============================================
# 项目名称：多轮连续对话程序
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：完整多轮对话，保存历史上下文，流式输出
# 版本：V1.0
# ==============================================
import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url=os.getenv("DEEPSEEK_ENDPOINT")
)
messages = [
    {"role": "system", "content": "你是简洁易懂的科普助手，回答条理清晰"}
]

def multi_turn_chat():
    while True:
        user_input = input("请输入问题（输入exit退出）：")
        if user_input.strip().lower() == "exit":
            print("对话结束")
            break
        
        messages.append({"role": "user", "content": user_input})

        stream = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=messages,
            temperature=0.7,
            stream=True
        )
        print("【AI】", end="", flush=True)
        full_answer = ""
        for chunk in stream:
            delta_text = chunk.choices[0].delta.content or ""
            full_answer += delta_text
            print(delta_text, end="", flush=True)
        print()

        messages.append({"role": "assistant", "content": full_answer})

if __name__ == "__main__":
    multi_turn_chat()