# ==============================================
# 项目名称：健康医疗咨询助手
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：限定医疗科普角色，禁止诊断开药，多轮流式对话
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
    {"role": "system", "content": "你是专业医疗健康助手，仅提供健康科普、饮食调理、日常养护建议，不给出诊断、开药、治疗方案，若用户描述严重不适，提醒及时线下就医。回答分点清晰，语言通俗易懂。"}
]

def medical_agent():
    while True:
        user_input = input("请输入健康相关问题（输入exit退出）：")
        if user_input.strip().lower() == "exit":
            print("健康咨询结束，祝您身体健康")
            break
        messages.append({"role": "user", "content": user_input})
        stream = client.chat.completions.create(
            model="deepseek-v4-flash",
            messages=messages,
            temperature=0.6,
            stream=True
        )
        print("健康助手：", end="", flush=True)
        full_ans = ""
        for chunk in stream:
            delta = chunk.choices[0].delta.content or ""
            full_ans += delta
            print(delta, end="", flush=True)
        print()
        messages.append({"role": "assistant", "content": full_ans})

if __name__ == "__main__":
    medical_agent()