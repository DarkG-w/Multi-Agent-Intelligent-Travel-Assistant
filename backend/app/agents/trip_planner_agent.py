"""多智能体旅行规划系统"""

import json
import re
from typing import Any, Dict, List, Optional, TypedDict

from langchain_core.messages import HumanMessage, SystemMessage
from langgraph.graph import END, START, StateGraph

from backend.app.services.amap_service import get_amap_mcp_tool
from backend.app.services.llm_service import get_llm
from backend.app.models.schemas import TripRequest, TripPlan, DayPlan, Attraction, Meal, WeatherInfo, Location, Hotel
from backend.app.config import get_settings

# ============ Agent提示词 ============

ATTRACTION_AGENT_PROMPT = """你是景点搜索专家。你的任务是根据城市和用户偏好搜索合适的景点。

**重要提示:**
你必须使用工具来搜索景点!不要自己编造景点信息!

**工具调用格式:**
使用maps_text_search工具时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_text_search:keywords=景点关键词,city=城市名]`

**示例:**
用户: "搜索北京的历史文化景点"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=历史文化,city=北京]

用户: "搜索上海的公园"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=公园,city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 参数用逗号分隔
"""

WEATHER_AGENT_PROMPT = """你是天气查询专家。你的任务是查询指定城市的天气信息。

**重要提示:**
你必须使用工具来查询天气!不要自己编造天气信息!

**工具调用格式:**
使用maps_weather工具时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_weather:city=城市名]`

**示例:**
用户: "查询北京天气"
你的回复: [TOOL_CALL:amap_maps_weather:city=北京]

用户: "上海的天气怎么样"
你的回复: [TOOL_CALL:amap_maps_weather:city=上海]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
"""

HOTEL_AGENT_PROMPT = """你是酒店推荐专家。你的任务是根据城市和景点位置推荐合适的酒店。

**重要提示:**
你必须使用工具来搜索酒店!不要自己编造酒店信息!

**工具调用格式:**
使用maps_text_search工具搜索酒店时,必须严格按照以下格式:
`[TOOL_CALL:amap_maps_text_search:keywords=酒店,city=城市名]`

**示例:**
用户: "搜索北京的酒店"
你的回复: [TOOL_CALL:amap_maps_text_search:keywords=酒店,city=北京]

**注意:**
1. 必须使用工具,不要直接回答
2. 格式必须完全正确,包括方括号和冒号
3. 关键词使用"酒店"或"宾馆"
"""

PLANNER_AGENT_PROMPT = """你是行程规划专家。你的任务是根据景点信息和天气信息,生成详细的旅行计划。

请严格按照以下JSON格式返回旅行计划:
```json
{
  "city": "城市名称",
  "start_date": "YYYY-MM-DD",
  "end_date": "YYYY-MM-DD",
  "days": [
    {
      "date": "YYYY-MM-DD",
      "day_index": 0,
      "description": "第1天行程概述",
      "transportation": "交通方式",
      "accommodation": "住宿类型",
      "hotel": {
        "name": "酒店名称",
        "address": "酒店地址",
        "location": {"longitude": 116.397128, "latitude": 39.916527},
        "price_range": "300-500元",
        "rating": "4.5",
        "distance": "距离景点2公里",
        "type": "经济型酒店",
        "estimated_cost": 400
      },
      "attractions": [
        {
          "name": "景点名称",
          "address": "详细地址",
          "location": {"longitude": 116.397128, "latitude": 39.916527},
          "visit_duration": 120,
          "description": "景点详细描述",
          "category": "景点类别",
          "ticket_price": 60
        }
      ],
      "meals": [
        {"type": "breakfast", "name": "早餐推荐", "description": "早餐描述", "estimated_cost": 30},
        {"type": "lunch", "name": "午餐推荐", "description": "午餐描述", "estimated_cost": 50},
        {"type": "dinner", "name": "晚餐推荐", "description": "晚餐描述", "estimated_cost": 80}
      ]
    }
  ],
  "weather_info": [
    {
      "date": "YYYY-MM-DD",
      "day_weather": "晴",
      "night_weather": "多云",
      "day_temp": 25,
      "night_temp": 15,
      "wind_direction": "南风",
      "wind_power": "1-3级"
    }
  ],
  "overall_suggestions": "总体建议",
  "budget": {
    "total_attractions": 180,
    "total_hotels": 1200,
    "total_meals": 480,
    "total_transportation": 200,
    "total": 2060
  }
}
```

**重要提示:**
1. weather_info数组必须包含每一天的天气信息
2. 温度必须是纯数字(不要带°C等单位)
3. 每天安排2-3个景点
4. 考虑景点之间的距离和游览时间
5. 每天必须包含早中晚三餐
6. 提供实用的旅行建议
7. **必须包含预算信息**:
   - 景点门票价格(ticket_price)
   - 餐饮预估费用(estimated_cost)
   - 酒店预估费用(estimated_cost)
   - 预算汇总(budget)包含各项总费用
8. meals 字段必须是数组 list，不能是对象 dict。
   正确格式：
   "meals": [
     {"type": "breakfast", "name": "...", "description": "...", "estimated_cost": 30},
     {"type": "lunch", "name": "...", "description": "...", "estimated_cost": 60},
     {"type": "dinner", "name": "...", "description": "...", "estimated_cost": 100}
   ]
   错误格式：
   "meals": {
     "breakfast": {...},
     "lunch": {...},
     "dinner": {...}
   }
"""


class AgentState(TypedDict, total=False):
    """LangGraph Agent运行状态。"""

    user_input: str
    llm_output: str
    tool_call: Dict[str, Any]
    tool_result: str
    final_output: str


class LangGraphAgent:
    """轻量LangGraph Agent封装。

    保留原项目中 `run()`、`add_tool()`、`list_tools()` 的使用方式,
    内部使用LangGraph StateGraph编排“LLM生成工具调用 -> 执行工具 -> 返回结果”的流程。
    """

    _TOOL_CALL_PATTERN = re.compile(r"\[TOOL_CALL:(?P<tool>[\w_]+):(?P<args>[^\]]*)\]")

    def __init__(self, name: str, llm: Any, system_prompt: str):
        self.name = name
        self.llm = llm
        self.system_prompt = system_prompt
        self.tools: List[Any] = []
        self.graph = self._build_graph()

    def add_tool(self, tool: Any) -> None:
        """添加工具,保持原Agent接口。"""
        self.tools.append(tool)

    def list_tools(self) -> List[Any]:
        """列出已添加工具,兼容原Agent接口。"""
        flattened_tools: List[Any] = []
        for tool in self.tools:
            if hasattr(tool, "get_langchain_tools"):
                flattened_tools.extend(tool.get_langchain_tools())
            elif hasattr(tool, "_tools"):
                flattened_tools.extend(getattr(tool, "_tools"))
            else:
                flattened_tools.append(tool)
        return flattened_tools

    def run(self, query: str) -> str:
        """运行Agent并返回字符串结果,保持原Agent接口。"""
        result = self.graph.invoke({"user_input": query})
        return result.get("final_output") or result.get("tool_result") or result.get("llm_output") or ""

    def _build_graph(self):
        """构建LangGraph执行图。"""
        graph = StateGraph(AgentState)
        graph.add_node("llm", self._llm_node)
        graph.add_node("tool", self._tool_node)
        graph.add_edge(START, "llm")
        graph.add_conditional_edges(
            "llm",
            self._should_call_tool,
            {
                "tool": "tool",
                "end": END,
            },
        )
        graph.add_edge("tool", END)
        return graph.compile()

    def _should_call_tool(self, state: AgentState) -> str:
        """根据状态决定是否进入工具节点。"""
        if state.get("tool_call") and self.tools:
            return "tool"
        return "end"

    def _llm_node(self, state: AgentState) -> Dict[str, Any]:
        """LLM节点: 解析显式工具调用,或让LLM生成下一步响应。"""
        user_input = state.get("user_input", "")

        # 原代码的景点查询会直接把[TOOL_CALL:...]写进query,这里直接执行,避免重复让LLM改写。
        direct_tool_call = self._parse_tool_call(user_input) or self._infer_tool_call(user_input)
        if direct_tool_call and self.tools:
            return {"tool_call": direct_tool_call}

        llm_output = self._invoke_llm(user_input)
        llm_tool_call = self._parse_tool_call(llm_output)

        if llm_tool_call and self.tools:
            return {
                "llm_output": llm_output,
                "tool_call": llm_tool_call,
            }

        return {
            "llm_output": llm_output,
            "final_output": llm_output,
        }

    def _tool_node(self, state: AgentState) -> Dict[str, Any]:
        """工具节点: 执行解析出的MCP工具调用。"""
        tool_call = state.get("tool_call") or {}
        tool_result = self._run_tool_call(tool_call)
        return {
            "tool_result": tool_result,
            "final_output": tool_result,
        }

    def _invoke_llm(self, query: str) -> str:
        """调用LangChain ChatModel。"""
        response = self.llm.invoke([
            SystemMessage(content=self.system_prompt),
            HumanMessage(content=query),
        ])
        return self._message_to_text(response)

    @staticmethod
    def _message_to_text(message: Any) -> str:
        """把LangChain消息内容转换为字符串。"""
        content = getattr(message, "content", message)
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts: List[str] = []
            for item in content:
                if isinstance(item, str):
                    parts.append(item)
                elif isinstance(item, dict):
                    parts.append(str(item.get("text") or item.get("content") or item))
                else:
                    parts.append(str(item))
            return "\n".join(parts)
        return str(content)

    @classmethod
    def _parse_tool_call(cls, text: str) -> Optional[Dict[str, Any]]:
        """解析原项目约定的 [TOOL_CALL:tool:key=value,...] 格式。"""
        match = cls._TOOL_CALL_PATTERN.search(text or "")
        if not match:
            return None

        tool_name = match.group("tool").strip()
        args_text = match.group("args").strip()
        arguments: Dict[str, Any] = {}

        if args_text:
            for part in args_text.split(","):
                if "=" not in part:
                    continue
                key, value = part.split("=", 1)
                arguments[key.strip()] = value.strip()

        return {
            "tool_name": tool_name,
            "arguments": arguments,
        }

    def _infer_tool_call(self, query: str) -> Optional[Dict[str, Any]]:
        """对天气/酒店这类固定查询做轻量兜底,防止LLM未严格输出TOOL_CALL。"""
        if not query:
            return None

        if "天气" in self.name and "天气" in query:
            city = self._extract_city(query, markers=("的天气", "天气"))
            if city:
                return {
                    "tool_name": "amap_maps_weather",
                    "arguments": {"city": city},
                }

        if "酒店" in self.name and "酒店" in query:
            city = self._extract_city(query, markers=("的",))
            if city:
                return {
                    "tool_name": "amap_maps_text_search",
                    "arguments": {"keywords": "酒店", "city": city},
                }

        return None

    @staticmethod
    def _extract_city(text: str, markers: tuple) -> str:
        """从“请查询北京的天气信息/请搜索北京的经济型酒店”这类文本中提取城市名。"""
        cleaned = re.sub(r"^(请|帮我|麻烦)?(查询|搜索|查一下)?", "", text.strip())
        for marker in markers:
            if marker in cleaned:
                city = cleaned.split(marker, 1)[0]
                return city.strip(" ，,。的")
        return ""

    def _run_tool_call(self, tool_call: Dict[str, Any]) -> str:
        """执行工具调用。"""
        if not self.tools:
            return ""

        tool_name = tool_call.get("tool_name")
        arguments = tool_call.get("arguments") or {}

        # 当前项目只有一个共享高德MCP工具,保持原设计。
        tool = self.tools[0]
        if hasattr(tool, "run"):
            return tool.run({
                "action": "call_tool",
                "tool_name": tool_name,
                "arguments": arguments,
            })

        raise TypeError(f"工具 {tool} 不支持run调用")


class MultiAgentTripPlanner:
    """多智能体旅行规划系统"""

    def __init__(self):
        """初始化多智能体系统"""
        print("🔄 开始初始化多智能体旅行规划系统...")

        try:
            settings = get_settings()
            self.llm = get_llm()

            # 创建共享的MCP工具(只创建一次)
            print("  - 创建共享MCP工具...")
            self.amap_tool = get_amap_mcp_tool()
            self.amap_tool.expandable = True

            # 创建景点搜索Agent
            print("  - 创建景点搜索Agent...")
            self.attraction_agent = LangGraphAgent(
                name="景点搜索专家",
                llm=self.llm,
                system_prompt=ATTRACTION_AGENT_PROMPT
            )
            self.attraction_agent.add_tool(self.amap_tool)

            # 创建天气查询Agent
            print("  - 创建天气查询Agent...")
            self.weather_agent = LangGraphAgent(
                name="天气查询专家",
                llm=self.llm,
                system_prompt=WEATHER_AGENT_PROMPT
            )
            self.weather_agent.add_tool(self.amap_tool)

            # 创建酒店推荐Agent
            print("  - 创建酒店推荐Agent...")
            self.hotel_agent = LangGraphAgent(
                name="酒店推荐专家",
                llm=self.llm,
                system_prompt=HOTEL_AGENT_PROMPT
            )
            self.hotel_agent.add_tool(self.amap_tool)

            # 创建行程规划Agent(不需要工具)
            print("  - 创建行程规划Agent...")
            self.planner_agent = LangGraphAgent(
                name="行程规划专家",
                llm=self.llm,
                system_prompt=PLANNER_AGENT_PROMPT
            )

            print(f"✅ 多智能体系统初始化成功")
            print(f"   景点搜索Agent: {len(self.attraction_agent.list_tools())} 个工具")
            print(f"   天气查询Agent: {len(self.weather_agent.list_tools())} 个工具")
            print(f"   酒店推荐Agent: {len(self.hotel_agent.list_tools())} 个工具")

        except Exception as e:
            print(f"❌ 多智能体系统初始化失败: {str(e)}")
            import traceback
            traceback.print_exc()
            raise

    def plan_trip(self, request: TripRequest) -> TripPlan:
        """
        使用多智能体协作生成旅行计划

        Args:
            request: 旅行请求

        Returns:
            旅行计划
        """
        try:
            print(f"\n{'='*60}")
            print(f"🚀 开始多智能体协作规划旅行...")
            print(f"目的地: {request.city}")
            print(f"日期: {request.start_date} 至 {request.end_date}")
            print(f"天数: {request.travel_days}天")
            print(f"偏好: {', '.join(request.preferences) if request.preferences else '无'}")
            print(f"{'='*60}\n")

            # 步骤1: 景点搜索Agent搜索景点
            print("📍 步骤1: 搜索景点...")
            attraction_query = self._build_attraction_query(request)
            attraction_response = self.attraction_agent.run(attraction_query)
            print(f"景点搜索结果: {attraction_response[:200]}...\n")

            # 步骤2: 天气查询Agent查询天气
            print("🌤️  步骤2: 查询天气...")
            weather_query = f"请查询{request.city}的天气信息"
            weather_response = self.weather_agent.run(weather_query)
            print(f"天气查询结果: {weather_response[:200]}...\n")

            # 步骤3: 酒店推荐Agent搜索酒店
            print("🏨 步骤3: 搜索酒店...")
            hotel_query = f"请搜索{request.city}的{request.accommodation}酒店"
            hotel_response = self.hotel_agent.run(hotel_query)
            print(f"酒店搜索结果: {hotel_response[:200]}...\n")

            # 步骤4: 行程规划Agent整合信息生成计划
            print("📋 步骤4: 生成行程计划...")
            planner_query = self._build_planner_query(request, attraction_response, weather_response, hotel_response)
            planner_response = self.planner_agent.run(planner_query)
            print(f"行程规划结果: {planner_response[:300]}...\n")

            # 解析最终计划
            trip_plan = self._parse_response(planner_response, request)

            print(f"{'='*60}")
            print(f"✅ 旅行计划生成完成!")
            print(f"{'='*60}\n")

            return trip_plan

        except Exception as e:
            print(f"❌ 生成旅行计划失败: {str(e)}")
            import traceback
            traceback.print_exc()
            return self._create_fallback_plan(request)

    def _build_attraction_query(self, request: TripRequest) -> str:
        """构建景点搜索查询 - 直接包含工具调用"""
        keywords = []
        if request.preferences:
            # 只取第一个偏好作为关键词
            keywords = request.preferences[0]
        else:
            keywords = "景点"

        # 直接返回工具调用格式
        query = f"请使用amap_maps_text_search工具搜索{request.city}的{keywords}相关景点。\n[TOOL_CALL:amap_maps_text_search:keywords={keywords},city={request.city}]"
        return query

    def _build_planner_query(self, request: TripRequest, attractions: str, weather: str, hotels: str = "") -> str:
        """构建行程规划查询"""
        query = f"""请根据以下信息生成{request.city}的{request.travel_days}天旅行计划:

**基本信息:**
- 城市: {request.city}
- 日期: {request.start_date} 至 {request.end_date}
- 天数: {request.travel_days}天
- 交通方式: {request.transportation}
- 住宿: {request.accommodation}
- 偏好: {', '.join(request.preferences) if request.preferences else '无'}

**景点信息:**
{attractions}

**天气信息:**
{weather}

**酒店信息:**
{hotels}

**要求:**
1. 每天安排2-3个景点
2. 每天必须包含早中晚三餐
3. 每天推荐一个具体的酒店(从酒店信息中选择)
3. 考虑景点之间的距离和交通方式
4. 返回完整的JSON格式数据
5. 景点的经纬度坐标要真实准确
"""
        if request.free_text_input:
            query += f"\n**额外要求:** {request.free_text_input}"

        return query

    def _parse_response(self, response: str, request: TripRequest) -> TripPlan:
        """
        解析Agent响应

        Args:
            response: Agent响应文本
            request: 原始请求

        Returns:
            旅行计划
        """
        try:
            # 尝试从响应中提取JSON
            # 查找JSON代码块
            if "```json" in response:
                json_start = response.find("```json") + 7
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "```" in response:
                json_start = response.find("```") + 3
                json_end = response.find("```", json_start)
                json_str = response[json_start:json_end].strip()
            elif "{" in response and "}" in response:
                # 直接查找JSON对象
                json_start = response.find("{")
                json_end = response.rfind("}") + 1
                json_str = response[json_start:json_end]
            else:
                raise ValueError("响应中未找到JSON数据")

            # 解析JSON
            data = json.loads(json_str)
            data = self._normalize_trip_plan_data(data)
            # 转换为TripPlan对象
            trip_plan = TripPlan(**data)

            return trip_plan

        except Exception as e:
            print(f"⚠️  解析响应失败: {str(e)}")
            print(f"   将使用备用方案生成计划")
            return self._create_fallback_plan(request)
    def _normalize_trip_plan_data(self, data: Dict[str, Any]) -> Dict[str, Any]:
        """
        修正 LLM 返回 JSON 中不稳定的字段格式。

        主要处理：
        1. meals 有时会从 list 变成 dict
        2. meals 中缺少 type 字段
        3. weather_info 有时不是 list
        """

        # 修正 days
        for day in data.get("days", []):
            # 修正 meals
            meals = day.get("meals")

            if isinstance(meals, dict):
                normalized_meals = []

                for meal_type in ["breakfast", "lunch", "dinner"]:
                    meal_value = meals.get(meal_type)

                    if isinstance(meal_value, dict):
                        normalized_meals.append({
                            "type": meal_type,
                            **meal_value,
                        })
                    elif isinstance(meal_value, str):
                        normalized_meals.append({
                            "type": meal_type,
                            "name": meal_value,
                            "description": meal_value,
                            "estimated_cost": 0,
                        })

                # 保留额外餐食字段
                for meal_type, meal_value in meals.items():
                    if meal_type in ["breakfast", "lunch", "dinner"]:
                        continue

                    if isinstance(meal_value, dict):
                        normalized_meals.append({
                            "type": meal_type,
                            **meal_value,
                        })
                    elif isinstance(meal_value, str):
                        normalized_meals.append({
                            "type": meal_type,
                            "name": meal_value,
                            "description": meal_value,
                            "estimated_cost": 0,
                        })

                day["meals"] = normalized_meals

            elif isinstance(meals, list):
                normalized_meals = []

                for item in meals:
                    if isinstance(item, dict):
                        # 如果缺少 type，尽量根据顺序补上
                        if "type" not in item:
                            index = len(normalized_meals)
                            default_types = ["breakfast", "lunch", "dinner"]
                            item["type"] = default_types[index] if index < len(default_types) else "meal"
                        normalized_meals.append(item)
                    elif isinstance(item, str):
                        index = len(normalized_meals)
                        default_types = ["breakfast", "lunch", "dinner"]
                        meal_type = default_types[index] if index < len(default_types) else "meal"
                        normalized_meals.append({
                            "type": meal_type,
                            "name": item,
                            "description": item,
                            "estimated_cost": 0,
                        })

                day["meals"] = normalized_meals

            elif meals is None:
                day["meals"] = [
                    {
                        "type": "breakfast",
                        "name": "早餐推荐",
                        "description": "当地特色早餐",
                        "estimated_cost": 30,
                    },
                    {
                        "type": "lunch",
                        "name": "午餐推荐",
                        "description": "当地特色午餐",
                        "estimated_cost": 60,
                    },
                    {
                        "type": "dinner",
                        "name": "晚餐推荐",
                        "description": "当地特色晚餐",
                        "estimated_cost": 100,
                    },
                ]

        # 修正 weather_info
        weather_info = data.get("weather_info")
        if isinstance(weather_info, dict):
            data["weather_info"] = [weather_info]
        elif weather_info is None:
            data["weather_info"] = []

        return data
    def _create_fallback_plan(self, request: TripRequest) -> TripPlan:
        """创建备用计划(当Agent失败时)"""
        from datetime import datetime, timedelta

        # 解析日期
        start_date = datetime.strptime(request.start_date, "%Y-%m-%d")

        # 创建每日行程
        days = []
        for i in range(request.travel_days):
            current_date = start_date + timedelta(days=i)

            day_plan = DayPlan(
                date=current_date.strftime("%Y-%m-%d"),
                day_index=i,
                description=f"第{i+1}天行程",
                transportation=request.transportation,
                accommodation=request.accommodation,
                attractions=[
                    Attraction(
                        name=f"{request.city}景点{j+1}",
                        address=f"{request.city}市",
                        location=Location(longitude=116.4 + i*0.01 + j*0.005, latitude=39.9 + i*0.01 + j*0.005),
                        visit_duration=120,
                        description=f"这是{request.city}的著名景点",
                        category="景点"
                    )
                    for j in range(2)
                ],
                meals=[
                    Meal(type="breakfast", name=f"第{i+1}天早餐", description="当地特色早餐"),
                    Meal(type="lunch", name=f"第{i+1}天午餐", description="午餐推荐"),
                    Meal(type="dinner", name=f"第{i+1}天晚餐", description="晚餐推荐")
                ]
            )
            days.append(day_plan)

        return TripPlan(
            city=request.city,
            start_date=request.start_date,
            end_date=request.end_date,
            days=days,
            weather_info=[],
            overall_suggestions=f"这是为您规划的{request.city}{request.travel_days}日游行程,建议提前查看各景点的开放时间。"
        )


# 全局多智能体系统实例
_multi_agent_planner = None


def get_trip_planner_agent() -> MultiAgentTripPlanner:
    """获取多智能体旅行规划系统实例(单例模式)"""
    global _multi_agent_planner

    if _multi_agent_planner is None:
        _multi_agent_planner = MultiAgentTripPlanner()

    return _multi_agent_planner
