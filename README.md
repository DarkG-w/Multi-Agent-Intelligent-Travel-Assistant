# HelloAgents 智能旅行助手

HelloAgents 智能旅行助手是一个基于 **FastAPI + LangGraph + LangChain + Vue 3** 的多智能体旅行规划系统。项目面向城市旅游场景，根据用户输入的目的地、日期、交通方式、住宿偏好和兴趣标签，自动检索景点、天气、酒店等信息，并生成结构化的每日行程计划。

系统集成高德地图服务，用于 POI 检索、天气查询和路线规划；前端使用 Vue 3 + Ant Design Vue 构建交互界面，支持提交旅行需求、查看每日行程、展示景点/酒店/餐饮/预算等信息。

## 核心能力

- **多智能体协作规划**：拆分为景点搜索专家、天气查询专家、酒店推荐专家和行程规划专家。
- **LangGraph 工作流编排**：通过状态图组织 LLM 生成工具调用、执行工具、返回结果的流程。
- **高德地图数据接入**：支持景点 POI 搜索、天气查询、路线规划和 POI 详情获取。
- **个性化行程生成**：根据旅行天数、偏好、交通方式和住宿需求生成每日安排。
- **预算估算**：输出景点门票、酒店、餐饮、交通等费用汇总。
- **结构化 API 响应**：使用 Pydantic 定义请求和响应模型，便于前端消费。
- **前后端分离**：后端提供 REST API，前端通过 Axios 调用服务并展示结果。
- **容错兜底**：当 LLM 输出无法解析时，后端会生成备用行程，保证接口可用性。

## 系统架构

```text
用户
 |
 v
Vue 3 前端
 |
 | HTTP JSON
 v
FastAPI 后端
 |
 v
MultiAgentTripPlanner
 |
 |-- 景点搜索 Agent -> 高德 POI 搜索
 |-- 天气查询 Agent -> 高德天气查询
 |-- 酒店推荐 Agent -> 高德 POI 搜索
 |-- 行程规划 Agent -> LLM 结构化生成
 |
 v
TripPlan JSON 响应
```

## 目录结构

```text
helloagents-trip-planner/
├── backend/
│   ├── run.py                         # 后端启动脚本
│   └── app/
│       ├── api/
│       │   ├── main.py                # FastAPI 应用入口
│       │   └── routes/
│       │       ├── trip.py            # 旅行规划接口
│       │       ├── map.py             # 地图/天气/路线接口
│       │       └── poi.py             # POI 详情和图片接口
│       ├── agents/
│       │   └── trip_planner_agent.py  # 多智能体旅行规划核心逻辑
│       ├── models/
│       │   └── schemas.py             # Pydantic 数据模型
│       ├── services/
│       │   ├── amap_service.py        # 高德地图服务封装
│       │   ├── llm_service.py         # LLM 服务封装
│       │   └── unsplash_service.py    # 图片服务封装
│       └── config.py                  # 环境配置管理
├── frontend/
│   ├── src/
│   │   ├── views/                     # 页面组件
│   │   ├── services/api.ts            # 前端 API 调用
│   │   ├── types/index.ts             # TypeScript 类型定义
│   │   ├── App.vue
│   │   └── main.ts
│   ├── package.json
│   └── vite.config.ts
└── README.md
```

## 技术栈

**后端**

- Python
- FastAPI
- Pydantic / pydantic-settings
- LangChain
- LangGraph
- 高德地图 API / MCP 工具
- Uvicorn

**前端**

- Vue 3
- TypeScript
- Vite
- Ant Design Vue
- Axios
- Vue Router
- AMap JSAPI Loader
- html2canvas / jsPDF

## 环境要求

- Python 3.10+
- Node.js 18+
- npm
- 高德地图 API Key
- OpenAI 兼容 LLM 服务，或项目支持的其他 LLM 网关

## 后端配置

在 `backend/.env` 中配置环境变量。常用配置如下：

```env
# 应用配置
APP_NAME=HelloAgents智能旅行助手
APP_VERSION=1.0.0
DEBUG=false
HOST=0.0.0.0
PORT=8000
LOG_LEVEL=INFO

# CORS
CORS_ORIGINS=http://localhost:5173,http://localhost:3000,http://127.0.0.1:5173,http://127.0.0.1:3000

# 高德地图
AMAP_API_KEY=your_amap_api_key

# LLM 配置
LLM_API_KEY=your_llm_api_key
LLM_BASE_URL=https://your-openai-compatible-endpoint/v1
LLM_MODEL_ID=your_model_name

# 也可使用 OpenAI 风格配置
OPENAI_API_KEY=your_openai_api_key
OPENAI_BASE_URL=https://api.openai.com/v1
OPENAI_MODEL=gpt-4

# Unsplash，可选，用于景点图片
UNSPLASH_ACCESS_KEY=your_unsplash_access_key
UNSPLASH_SECRET_KEY=your_unsplash_secret_key
```

启动时后端会校验 `AMAP_API_KEY`；如果缺失，服务会提示配置错误。

## 安装与启动

### 1. 启动后端

```powershell
cd D:\LangChain\helloagents-trip-planner\backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install fastapi uvicorn pydantic pydantic-settings python-dotenv langchain langgraph langchain-core requests
python run.py
```

后端默认运行在：

```text
http://localhost:8000
```

API 文档地址：

```text
http://localhost:8000/docs
http://localhost:8000/redoc
```

### 2. 启动前端

```powershell
cd D:\LangChain\helloagents-trip-planner\frontend
npm install
npm run dev
```

前端默认开发地址通常为：

```text
http://localhost:5173
```

如需修改后端地址，可在前端环境变量中设置：

```env
VITE_API_BASE_URL=http://localhost:8000
```

## 主要接口

| 方法 | 路径 | 说明 |
|---|---|---|
| `GET` | `/` | 服务基础信息 |
| `GET` | `/health` | 全局健康检查 |
| `POST` | `/api/trip/plan` | 生成旅行计划 |
| `GET` | `/api/trip/health` | 旅行规划服务健康检查 |
| `GET` | `/api/map/poi` | 搜索 POI |
| `GET` | `/api/map/weather` | 查询城市天气 |
| `POST` | `/api/map/route` | 路线规划 |
| `GET` | `/api/map/health` | 地图服务健康检查 |
| `GET` | `/api/poi/search` | 搜索 POI |
| `GET` | `/api/poi/detail/{poi_id}` | 获取 POI 详情 |
| `GET` | `/api/poi/photo` | 获取景点图片 |

## 旅行规划请求示例

请求：

```http
POST /api/trip/plan
Content-Type: application/json
```

```json
{
  "city": "北京",
  "start_date": "2025-06-01",
  "end_date": "2025-06-03",
  "travel_days": 3,
  "transportation": "公共交通",
  "accommodation": "经济型酒店",
  "preferences": ["历史文化", "美食"],
  "free_text_input": "希望多安排一些博物馆，节奏不要太赶"
}
```

响应结构：

```json
{
  "success": true,
  "message": "旅行计划生成成功",
  "data": {
    "city": "北京",
    "start_date": "2025-06-01",
    "end_date": "2025-06-03",
    "days": [],
    "weather_info": [],
    "overall_suggestions": "...",
    "budget": {
      "total_attractions": 180,
      "total_hotels": 1200,
      "total_meals": 480,
      "total_transportation": 200,
      "total": 2060
    }
  }
}
```

## 旅行计划数据结构

生成结果中的 `data` 是一个 `TripPlan` 对象，主要字段包括：

- `city`：目的地城市。
- `start_date` / `end_date`：旅行日期范围。
- `days`：每日行程列表。
- `days[].hotel`：每日推荐酒店。
- `days[].attractions`：每日景点安排，包含名称、地址、经纬度、游览时长和门票。
- `days[].meals`：每日餐饮安排，包含早餐、午餐、晚餐。
- `weather_info`：每日天气信息。
- `overall_suggestions`：整体旅行建议。
- `budget`：费用估算汇总。

## 多智能体工作流

1. **景点搜索 Agent** 根据城市和偏好构造高德 POI 检索请求。
2. **天气查询 Agent** 查询目的地城市天气，辅助行程安排。
3. **酒店推荐 Agent** 根据城市和住宿偏好检索酒店或宾馆信息。
4. **行程规划 Agent** 汇总景点、天气、酒店和用户要求，输出 JSON 格式旅行计划。
5. 后端解析 LLM 输出并用 Pydantic 校验。如果字段格式不稳定，会进行标准化修正；如果解析失败，则生成备用计划。

## 前端功能

- 填写目的地、日期、天数、交通方式、住宿偏好和兴趣标签。
- 调用 `/api/trip/plan` 生成行程。
- 展示每日行程、景点、酒店、餐饮、天气和预算信息。
- 支持地图相关能力扩展，如 POI 定位、路线展示和景点图片展示。
- 项目已引入 `html2canvas` 和 `jspdf`，可扩展为导出 PDF 行程单。

## 常见问题

### 1. 后端启动时报 `AMAP_API_KEY未配置`

检查 `backend/.env` 是否存在，并确认已配置：

```env
AMAP_API_KEY=your_amap_api_key
```

### 2. 前端请求失败或跨域错误

确认后端已启动在 `http://localhost:8000`，并检查 `CORS_ORIGINS` 是否包含前端开发地址，例如 `http://localhost:5173`。

### 3. 行程生成很慢

`/api/trip/plan` 会依次调用景点、天气、酒店和 LLM 规划逻辑，前端 Axios 超时时间设置为 120 秒。若外部 API 或 LLM 响应慢，整体耗时会增加。

### 4. 返回的是备用行程

通常表示 LLM 输出没有被成功解析为合法 JSON，或外部工具调用失败。可查看后端控制台日志，重点检查 Planner Agent 的输出和高德 API 调用结果。

### 5. 图片接口没有返回图片

`/api/poi/photo` 依赖 Unsplash 配置。如果没有配置 `UNSPLASH_ACCESS_KEY`，图片能力可能不可用，但不影响核心行程规划。

## 开发建议

- 后端新增接口时，优先在 `backend/app/models/schemas.py` 中定义请求/响应模型。
- 多智能体提示词集中在 `backend/app/agents/trip_planner_agent.py`，修改输出格式时要同步更新 Pydantic 模型。
- 前端 API 调用集中在 `frontend/src/services/api.ts`，类型定义集中在 `frontend/src/types/index.ts`。
- 生产部署时建议关闭 `reload=True`，并通过环境变量管理 API Key。
