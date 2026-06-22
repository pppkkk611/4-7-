# ==============================================
# 项目名称：基础单轮对话程序
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：调用DeepSeek实现单次问答，后续以实现上下文记忆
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

user_input = input("请输入你的问题：")
# print(f"【用户提问】{user_input}")

response = client.chat.completions.create(
    model="deepseek-v4-flash",
    messages=[
        {"role": "user", "content": user_input}
    ],
    temperature=0.7,
    max_tokens=1024
)

print("=== 模型返回回答 ===")
print(response.choices[0].message.content)
#print("\n=== Token消耗统计 ===")
#print(f"输入Token(prompt): {response.usage.prompt_tokens}")
#print(f"输出Token(completion): {response.usage.completion_tokens}")
#print(f"总Token: {response.usage.total_tokens}")