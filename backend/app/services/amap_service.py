"""高德地图MCP服务封装"""

import asyncio
import json
import threading
from typing import Any, Awaitable, Callable, Dict, List, Optional

from langchain_mcp_adapters.client import MultiServerMCPClient

from backend.app.config import get_settings
from backend.app.models.schemas import Location, POIInfo, WeatherInfo

# 全局MCP工具实例
_amap_mcp_tool = None


def _run_async_sync(coro_factory: Callable[[], Awaitable[Any]]) -> Any:
    """
    在同步业务代码中执行异步LangChain/MCP调用。

    如果当前线程已经存在运行中的事件循环,则在独立线程中运行新的事件循环,
    避免FastAPI/Jupyter等环境下出现asyncio.run()嵌套调用错误。
    """
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        return asyncio.run(coro_factory())

    result_box: Dict[str, Any] = {}

    def _runner() -> None:
        try:
            result_box["result"] = asyncio.run(coro_factory())
        except BaseException as exc:  # noqa: BLE001 - 需要透传线程中的异常
            result_box["exception"] = exc

    thread = threading.Thread(target=_runner, daemon=True)
    thread.start()
    thread.join()

    if "exception" in result_box:
        raise result_box["exception"]
    return result_box.get("result")


def _jsonable(value: Any) -> Any:
    """把LangChain/MCP返回值转换为可JSON序列化的数据。"""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(item) for item in value]
    if hasattr(value, "model_dump"):
        return _jsonable(value.model_dump())
    if hasattr(value, "dict"):
        return _jsonable(value.dict())
    if hasattr(value, "content"):
        return _jsonable(value.content)
    return str(value)


def _stringify_result(result: Any) -> str:
    """统一工具调用返回值为字符串,保持原业务代码的使用方式。"""
    jsonable_result = _jsonable(result)
    if isinstance(jsonable_result, str):
        return jsonable_result
    return json.dumps(jsonable_result, ensure_ascii=False, default=str)


class LangGraphAmapMCPTool:
    """基于LangChain MCP Adapter的高德MCP工具封装。

    该类保留原项目MCP工具的核心用法: `run({"action": "call_tool", ...})`,
    方便项目其他服务在不改业务逻辑的情况下切换到LangGraph/LangChain工具体系。
    """

    def __init__(
        self,
        name: str,
        description: str,
        server_command: List[str],
        env: Optional[Dict[str, str]] = None,
        auto_expand: bool = True,
    ):
        self.name = name
        self.description = description
        self.server_command = server_command
        self.env = env or {}
        self.auto_expand = auto_expand
        self.expandable = auto_expand

        if not server_command:
            raise ValueError("server_command不能为空")

        self._client = MultiServerMCPClient(
            {
                self.name: {
                    "transport": "stdio",
                    "command": server_command[0],
                    "args": server_command[1:],
                    "env": self.env,
                }
            }
        )
        self._tools = _run_async_sync(lambda: self._client.get_tools())
        self._tool_map = {tool.name: tool for tool in self._tools}
        self._available_tools = [
            {
                "name": tool.name,
                "description": getattr(tool, "description", ""),
            }
            for tool in self._tools
        ]

    def get_langchain_tools(self) -> List[Any]:
        """返回LangChain兼容工具列表,供LangGraph Agent绑定或统计。"""
        return list(self._tools)

    def _resolve_tool(self, tool_name: str) -> Any:
        """兼容 amap_maps_xxx 与 maps_xxx 两种工具名。"""
        candidates = [tool_name]
        prefix = f"{self.name}_"

        if tool_name.startswith(prefix):
            candidates.append(tool_name[len(prefix):])
        else:
            candidates.append(f"{prefix}{tool_name}")

        for candidate in candidates:
            if candidate in self._tool_map:
                return self._tool_map[candidate]

        available = ", ".join(sorted(self._tool_map.keys()))
        raise ValueError(f"未找到MCP工具: {tool_name}; 可用工具: {available}")

    def run(self, payload: Dict[str, Any]) -> str:
        """
        调用MCP工具。

        Args:
            payload: 与原项目MCP工具保持一致的调用结构:
                {
                    "action": "call_tool",
                    "tool_name": "maps_text_search",
                    "arguments": {...}
                }

        Returns:
            工具返回内容字符串
        """
        if not isinstance(payload, dict):
            raise TypeError("MCP工具调用参数必须是dict")

        action = payload.get("action", "call_tool")
        if action != "call_tool":
            raise ValueError(f"不支持的MCP action: {action}")

        tool_name = payload.get("tool_name")
        if not tool_name:
            raise ValueError("MCP工具调用缺少tool_name")

        arguments = payload.get("arguments") or {}
        tool = self._resolve_tool(str(tool_name))

        if hasattr(tool, "ainvoke"):
            result = _run_async_sync(lambda: tool.ainvoke(arguments))
        else:
            result = tool.invoke(arguments)

        return _stringify_result(result)


def get_amap_mcp_tool() -> LangGraphAmapMCPTool:
    """
    获取高德地图MCP工具实例(单例模式)

    Returns:
        LangGraphAmapMCPTool实例
    """
    global _amap_mcp_tool

    if _amap_mcp_tool is None:
        settings = get_settings()

        if not settings.amap_api_key:
            raise ValueError("高德地图API Key未配置,请在.env文件中设置AMAP_API_KEY")

        # 创建LangGraph/LangChain兼容MCP工具
        _amap_mcp_tool = LangGraphAmapMCPTool(
            name="amap",
            description="高德地图服务,支持POI搜索、路线规划、天气查询等功能",
            server_command=["uvx", "amap-mcp-server"],
            env={"AMAP_MAPS_API_KEY": settings.amap_api_key},
            auto_expand=True,
        )

        print("✅ 高德地图MCP工具初始化成功")
        print(f"   工具数量: {len(_amap_mcp_tool._available_tools)}")

        # 打印可用工具列表
        if _amap_mcp_tool._available_tools:
            print("   可用工具:")
            for tool in _amap_mcp_tool._available_tools[:5]:  # 只打印前5个
                print(f"     - {tool.get('name', 'unknown')}")
            if len(_amap_mcp_tool._available_tools) > 5:
                print(f"     ... 还有 {len(_amap_mcp_tool._available_tools) - 5} 个工具")

    return _amap_mcp_tool


class AmapService:
    """高德地图服务封装类"""

    def __init__(self):
        """初始化服务"""
        self.mcp_tool = get_amap_mcp_tool()

    def search_poi(self, keywords: str, city: str, citylimit: bool = True) -> List[POIInfo]:
        """
        搜索POI

        Args:
            keywords: 搜索关键词
            city: 城市
            citylimit: 是否限制在城市范围内

        Returns:
            POI信息列表
        """
        try:
            # 调用MCP工具
            result = self.mcp_tool.run({
                "action": "call_tool",
                "tool_name": "maps_text_search",
                "arguments": {
                    "keywords": keywords,
                    "city": city,
                    "citylimit": str(citylimit).lower()
                }
            })

            # 解析结果
            # 注意: MCP工具返回的是字符串,需要解析
            # 这里简化处理,实际应该解析JSON
            print(f"POI搜索结果: {result[:200]}...")  # 打印前200字符

            # TODO: 解析实际的POI数据
            return []

        except Exception as e:
            print(f"❌ POI搜索失败: {str(e)}")
            return []

    def get_weather(self, city: str) -> List[WeatherInfo]:
        """
        查询天气

        Args:
            city: 城市名称

        Returns:
            天气信息列表
        """
        try:
            # 调用MCP工具
            result = self.mcp_tool.run({
                "action": "call_tool",
                "tool_name": "maps_weather",
                "arguments": {
                    "city": city
                }
            })

            print(f"天气查询结果: {result[:200]}...")

            # TODO: 解析实际的天气数据
            return []

        except Exception as e:
            print(f"❌ 天气查询失败: {str(e)}")
            return []

    def plan_route(
        self,
        origin_address: str,
        destination_address: str,
        origin_city: Optional[str] = None,
        destination_city: Optional[str] = None,
        route_type: str = "walking"
    ) -> Dict[str, Any]:
        """
        规划路线

        Args:
            origin_address: 起点地址
            destination_address: 终点地址
            origin_city: 起点城市
            destination_city: 终点城市
            route_type: 路线类型 (walking/driving/transit)

        Returns:
            路线信息
        """
        try:
            # 根据路线类型选择工具
            tool_map = {
                "walking": "maps_direction_walking_by_address",
                "driving": "maps_direction_driving_by_address",
                "transit": "maps_direction_transit_integrated_by_address"
            }

            tool_name = tool_map.get(route_type, "maps_direction_walking_by_address")

            # 构建参数
            arguments = {
                "origin_address": origin_address,
                "destination_address": destination_address
            }

            # 公共交通需要城市参数
            if route_type == "transit":
                if origin_city:
                    arguments["origin_city"] = origin_city
                if destination_city:
                    arguments["destination_city"] = destination_city
            else:
                # 其他路线类型也可以提供城市参数提高准确性
                if origin_city:
                    arguments["origin_city"] = origin_city
                if destination_city:
                    arguments["destination_city"] = destination_city

            # 调用MCP工具
            result = self.mcp_tool.run({
                "action": "call_tool",
                "tool_name": tool_name,
                "arguments": arguments
            })

            print(f"路线规划结果: {result[:200]}...")

            # TODO: 解析实际的路线数据
            return {}

        except Exception as e:
            print(f"❌ 路线规划失败: {str(e)}")
            return {}

    def geocode(self, address: str, city: Optional[str] = None) -> Optional[Location]:
        """
        地理编码(地址转坐标)

        Args:
            address: 地址
            city: 城市

        Returns:
            经纬度坐标
        """
        try:
            arguments = {"address": address}
            if city:
                arguments["city"] = city

            result = self.mcp_tool.run({
                "action": "call_tool",
                "tool_name": "maps_geo",
                "arguments": arguments
            })

            print(f"地理编码结果: {result[:200]}...")

            # TODO: 解析实际的坐标数据
            return None

        except Exception as e:
            print(f"❌ 地理编码失败: {str(e)}")
            return None

    def get_poi_detail(self, poi_id: str) -> Dict[str, Any]:
        """
        获取POI详情

        Args:
            poi_id: POI ID

        Returns:
            POI详情信息
        """
        try:
            result = self.mcp_tool.run({
                "action": "call_tool",
                "tool_name": "maps_search_detail",
                "arguments": {
                    "id": poi_id
                }
            })

            print(f"POI详情结果: {result[:200]}...")

            # 解析结果并提取图片
            import json
            import re

            # 尝试从结果中提取JSON
            json_match = re.search(r'\{.*\}', result, re.DOTALL)
            if json_match:
                data = json.loads(json_match.group())
                return data

            return {"raw": result}

        except Exception as e:
            print(f"❌ 获取POI详情失败: {str(e)}")
            return {}


# 创建全局服务实例
_amap_service = None


def get_amap_service() -> AmapService:
    """获取高德地图服务实例(单例模式)"""
    global _amap_service

    if _amap_service is None:
        _amap_service = AmapService()

    return _amap_service
