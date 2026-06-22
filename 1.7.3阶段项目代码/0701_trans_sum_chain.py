# ==============================================
# 项目名称：翻译+总结LCEL链路程序
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：基于LangChain LCEL实现翻译→总结串联任务链
# 版本：V1.0
# ==============================================
import os
from dotenv import load_dotenv
from langchain_core.prompts import PromptTemplate # type: ignore
from langchain_openai import ChatOpenAI # type: ignore

load_dotenv()

llm = ChatOpenAI(
    api_key=os.getenv("DEEPSEEK_KEY"),
    base_url=os.getenv("DEEPSEEK_ENDPOINT"),
    model="deepseek-v4-flash",
    temperature=0
)

translate_prompt = PromptTemplate(
    input_variables=["text"],
    template="将下面文本完整翻译成中文：{text}"
)
translate_chain = translate_prompt | llm

summary_prompt = PromptTemplate(
    input_variables=["trans_text"],
    template="对这段中文内容进行简短总结，100字以内：{trans_text}"
)
summary_chain = summary_prompt | llm

full_chain = translate_chain | (lambda x: {"trans_text": x.content}) | summary_chain

user_text = input("请输入待处理外文文本：")
result = full_chain.invoke({"text": user_text})
trans_res = translate_chain.invoke({"text": user_text})

print("==== 翻译结果 ====")
print(trans_res.content)
print("\n==== 内容总结 ====")
print(result.content)