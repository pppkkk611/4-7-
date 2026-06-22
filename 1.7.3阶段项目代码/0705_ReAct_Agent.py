# ==============================================
# 项目名称：ReAct双工具智能体（DeepSeek+博查搜索+计算器）
# 开发人员：庞宇恒
# 开发日期：2026-06-21
# 功能说明：无LangChain原生手写ReAct循环，搭载博查联网搜索、数学计算双工具，识别Final Answer自动终止推理，输入exit退出对话
# 版本：V1.0 
# ==============================================
import os
import re
import math
import requests
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

DS_API_KEY = os.getenv("DEEPSEEK_KEY")
DS_BASE_URL = os.getenv("DEEPSEEK_ENDPOINT")
DS_MODEL = os.getenv("DEEPSEEK_MODEL", "deepseek-v4-flash")
SAFE_MAX_LOOP = 15
BOCHA_KEY = os.getenv("BOCHA_API_KEY")
BOCHA_API_ENDPOINT = os.getenv("BOCHA_ENDPOINT")

client = OpenAI(
    api_key=DS_API_KEY,
    base_url=DS_BASE_URL
)

class BaseTool:
    name: str
    description: str
    def run(self, params: str) -> str:
        raise NotImplementedError

class CalculatorTool(BaseTool):
    name = "calculator"
    description = "数学计算工具，参数传入纯数学表达式，支持加减乘除、括号、sqrt开平方"
    def run(self, params: str) -> str:
        try:
            safe_str = re.sub(r"[^\d+\-*/.()sqrt ]", "", params.strip())
            safe_str = safe_str.replace("sqrt", "math.sqrt")
            result = eval(safe_str, {"math": math}, {})
            return f"计算结果：{result}"
        except Exception as e:
            return f"计算失败，错误信息：{str(e)}"

class SearchTool(BaseTool):
    name = "search"
    description = "国内实时全网搜索工具，查询最新数据、新闻、常识，参数为中文查询问句"
    def run(self, params: str) -> str:
        if not BOCHA_KEY:
            return "错误：未配置BOCHA_API_KEY，请检查.env文件"
        if not BOCHA_API_ENDPOINT:
            return "错误：未配置BOCHA_ENDPOINT，请检查.env文件"

        headers = {
            "Authorization": f"Bearer {BOCHA_KEY}",
            "Content-Type": "application/json"
        }
        payload = {
            "query": params.strip(),
            "summary": True,
            "count": 3,
            "freshness": "noLimit"
        }
        try:
            resp = requests.post(BOCHA_API_ENDPOINT, headers=headers, json=payload, timeout=12)
            data = resp.json()
            if data.get("code") != 200:
                return f"博查接口调用失败：{data.get('msg', '未知错误')}"
            
            web_pages = data.get("data", {}).get("webPages", {}).get("value", [])
            if not web_pages:
                return f"未检索到【{params}】相关网络信息"
            
            res_text = "搜索结果汇总：\n"
            for idx, page in enumerate(web_pages):
                title = page.get("name", "无标题")
                summary = page.get("summary", page.get("snippet", "无摘要内容"))
                res_text += f"{idx+1}. {title}：{summary}\n"
            return res_text
        except Exception as e:
            return f"搜索网络请求异常：{str(e)}"

TOOL_MAP = {
    "calculator": CalculatorTool(),
    "search": SearchTool()
}

REACT_PROMPT = """
可用工具：
1. calculator：数学计算，示例 Action: calculator|12910000 * 60
2. search：博查实时联网搜索，示例 Action: search|2026年全国高考报名人数

强制执行规则：
1. 信息不足时输出两行：
Thought: 分析缺失信息与工具选择
Action: 工具名|参数文本
2. 一旦拥有全部所需信息，仅输出一行Final Answer，代表任务彻底结束，禁止再输出任何Thought/Action，禁止重复生成答案
3. 出现Final Answer即代表本轮对话完成，不能重复输出答案
4. 禁止自行输出Observation
终止输出格式：
Final Answer: 完整通顺回答用户原始问题
"""

class ReActAgent:
    def __init__(self):
        self.tools = TOOL_MAP
        self.safe_max_loop = SAFE_MAX_LOOP

    def llm_call(self, prompt_text: str) -> str:
        response = client.chat.completions.create(
            model=DS_MODEL,
            messages=[{"role": "user", "content": prompt_text}],
            temperature=0,
            extra_body={"thinking": {"type": "disabled"}}
        )
        return response.choices[0].message.content.strip()

    def parse_action(self, text: str):
        match_res = re.search(r"Action:\s*(\w+)\|(.+)", text)
        if match_res:
            return match_res.group(1).strip(), match_res.group(2).strip()
        return None, None

    def solve_question(self, user_question: str):
        history_record = []
        loop_count = 0
        print(f"\n==== 用户提问：{user_question} ====")

        while True:
            loop_count += 1
            if loop_count > self.safe_max_loop:
                print(f"\n⚠️ 达到安全循环上限{self.safe_max_loop}，强制终止推理")
                return "推理超时，未能得到完整答案"

            context = f"{REACT_PROMPT}\n用户原始问题：{user_question}\n历史推理记录：{history_record}"
            llm_output = self.llm_call(context)
            
            if llm_output.startswith("Final Answer:"):
                final_ans = llm_output.replace("Final Answer:", "").strip()
                print(f"\n【第{loop_count}轮LLM输出】\n{llm_output}")
                print(f"\n✅ 最终答案：{final_ans}")
                return final_ans
            
            print(f"\n【第{loop_count}轮LLM输出】\n{llm_output}")
            tool_name, tool_args = self.parse_action(llm_output)
            if not tool_name or tool_name not in self.tools:
                history_record.append(f"格式错误：{llm_output}，请严格使用Thought+Action格式")
                continue

            observation = self.tools[tool_name].run(tool_args)
            print(f"Observation: {observation}")
            history_record.append({"llm输出": llm_output, "工具返回": observation})

if __name__ == "__main__":
    agent = ReActAgent()
    print("==== DeepSeek-V4-Flash ReAct智能体（博查搜索+计算器双工具）====")
    print("输入 exit 即可退出程序\n")
    while True:
        user_input = input("请输入你的问题：")
        if user_input.strip().lower() == "exit":
            print("程序已退出")
            break
        if not user_input.strip():
            continue
        agent.solve_question(user_input)