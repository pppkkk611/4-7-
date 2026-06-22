# ==============================================
# 项目名称：流式打字效果多轮对话
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：流式输出模拟打字，支持多轮上下文记忆
# 版本：V1.0
# ==============================================
import os
from dotenv import load_dotenv
from openai import OpenAI

# 加载密钥
load_dotenv()
client = OpenAI(
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url=os.getenv("DEEPSEEK_ENDPOINT")
)

messages = [
    {"role": "system", "content": "你是简洁易懂的科普助手，回答条理清晰"}
]

def chat():
    while True:
        user_input = input("请输入你的问题（输入exit退出程序）：")
        if user_input.strip().lower() == "exit":
            print("对话结束")
            break
        
        # print(f"\n【你】{user_input}")
        print("【AI】", end="", flush=True)

        messages.append({"role": "user", "content": user_input})
        stream = client.chat.completions.create(
            # model="deepseek-v4-pro",
            model="deepseek-v4-flash",
            messages=messages,
            temperature=0.7,
            stream=True
        )

        full_ans = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_ans += delta
            print(delta, end="", flush=True)
        print()
        messages.append({"role": "assistant", "content": full_ans})

if __name__ == "__main__":
    chat()